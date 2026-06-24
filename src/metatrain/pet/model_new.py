"""
PET (Positionally Equivariant Transformer) Model - Pure PyTorch

Standalone implementation without metatensor, metatomic, or metatrain framework.
Only uses torch.Tensor and simple Python dicts.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .minimal_utils import DatasetInfo, TargetInfo, sum_over_atoms_tensor
from .documentation import ModelHypers
from .modules.transformer import CartesianTransformer
from .modules.simple_structures import prepare_batch_full

logger = logging.getLogger(__name__)


class PET(nn.Module):
    """
    PET: Graph Neural Network for molecular property prediction.

    Pure PyTorch implementation for DDP training with dict-based I/O.
    Supports energy, forces, and stress predictions.
    """

    def __init__(
        self,
        hypers: Union[Dict[str, Any], ModelHypers],
        dataset_info: Optional[DatasetInfo] = None,
    ):
        """
        Initialize PET model.

        Args:
            hypers: Model hyperparameters (dict or ModelHypers object)
            dataset_info: Dataset metadata (for atomic types)
        """
        super().__init__()

        # Parse hypers
        if isinstance(hypers, dict):
            self.hypers = ModelHypers(**hypers)
        elif isinstance(hypers, ModelHypers):
            self.hypers = hypers
        else:
            raise TypeError(f"hypers must be dict or ModelHypers, got {type(hypers)}")

        # Cache frequently accessed hyperparameters
        self.cutoff = float(self.hypers.cutoff_radius)
        self.cutoff_function = self.hypers.cutoff_function
        self.cutoff_width = float(self.hypers.cutoff_width)
        self.num_neighbors_adaptive = (
            float(self.hypers.num_neighbors_adaptive)
            if self.hypers.num_neighbors_adaptive is not None
            else None
        )
        self.adaptive_cutoff_method = self.hypers.adaptive_cutoff_method
        self.d_pet = self.hypers.d_pet
        self.d_node = self.hypers.d_node
        self.d_head = self.hypers.d_head
        self.d_feedforward = self.hypers.d_feedforward
        self.num_heads = self.hypers.num_heads
        self.num_gnn_layers = self.hypers.num_gnn_layers
        self.num_attention_layers = self.hypers.num_attention_layers
        self.normalization = self.hypers.normalization
        self.activation = self.hypers.activation
        self.attention_temperature = self.hypers.attention_temperature
        self.transformer_type = self.hypers.transformer_type
        self.featurizer_type = self.hypers.featurizer_type

        # Determine atomic types
        if dataset_info is not None and dataset_info.atomic_types is not None:
            self.atomic_types = sorted(dataset_info.atomic_types)
        else:
            # Default: H through Ar (Z=1 to 18)
            self.atomic_types = list(range(1, 19))

        self.num_elements = len(self.atomic_types)
        self.species_to_species_index = {
            species: idx for idx, species in enumerate(self.atomic_types)
        }

        num_atomic_species = self.num_elements

        logger.info(f"Initializing PET with {num_atomic_species} atomic species")
        logger.info(f"Cutoff: {self.cutoff} Å, GNN layers: {self.num_gnn_layers}")

        # Initialize GNN layers (CartesianTransformer)
        self.gnn_layers = nn.ModuleList([
            CartesianTransformer(
                cutoff=self.cutoff,
                cutoff_width=self.cutoff_width,
                d_model=self.d_pet,
                n_head=self.num_heads,
                dim_node_features=self.d_node,
                dim_feedforward=self.d_feedforward,
                n_layers=self.num_attention_layers,
                norm=self.normalization,
                activation=self.activation,
                attention_temperature=self.attention_temperature,
                transformer_type=self.transformer_type,
                n_atomic_species=num_atomic_species,
                is_first=(layer_idx == 0),
            )
            for layer_idx in range(self.num_gnn_layers)
        ])

        # Featurizer configuration
        if self.featurizer_type == "feedforward":
            self.num_readout_layers = 1
            self.combination_norms = nn.ModuleList([
                nn.LayerNorm(2 * self.d_pet)
                for _ in range(self.num_gnn_layers)
            ])
            self.combination_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(2 * self.d_pet, 2 * self.d_pet),
                    nn.SiLU(),
                    nn.Linear(2 * self.d_pet, self.d_pet),
                )
                for _ in range(self.num_gnn_layers)
            ])
        else:  # residual
            self.num_readout_layers = self.num_gnn_layers
            self.combination_norms = nn.ModuleList()
            self.combination_mlps = nn.ModuleList()

        # Node and edge embedders
        self.node_embedders = nn.ModuleList([
            nn.Embedding(num_atomic_species, self.d_node)
            for _ in range(self.num_readout_layers)
        ])
        self.edge_embedder = nn.Embedding(num_atomic_species, self.d_pet)

        # Output heads for per-atom predictions
        self.node_heads = nn.ModuleDict()
        self.edge_heads = nn.ModuleDict()

        # Per-atom output heads (e.g., for atomic energies)
        num_per_atom_outputs = getattr(self.hypers, 'num_per_atom_outputs', {})
        for output_name, num_outputs in num_per_atom_outputs.items():
            self.node_heads[output_name] = nn.Linear(self.d_node, num_outputs)

        logger.info("PET initialization complete")

    def forward_dict(
        self,
        batch: Dict[str, torch.Tensor],
        output_list: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Forward pass returning simple dicts.

        Args:
            batch: Batch dict from prepare_batch_full() with keys:
                - element_indices_nodes: [n_atoms] atom type indices
                - element_indices_neighbors: [n_edges] neighbor type indices
                - edge_vectors: [n_edges, 3] edge vectors
                - edge_distances: [n_edges] distances
                - padding_mask: [n_edges] validity mask (NEF format)
                - system_indices: [n_atoms] system assignment
                - sample_indices: [n_systems] system IDs
                - reverse_neighbor_index: [n_edges] reverse edge indices
                - cutoff_factors: [n_edges] cutoff weights
                - positions: [n_atoms, 3] atomic positions (if forces needed)

            output_list: List of requested outputs (e.g., ["energy", "forces", "stress"])
                        If None, returns energy only

        Returns:
            Dict mapping output names to dicts with "values" and "samples"
            Example:
            {
                "energy": {
                    "values": tensor([[E1], [E2], ...]),  # [n_systems, 1]
                    "samples": tensor([0, 1, ...]),        # [n_systems]
                },
                "forces": {
                    "values": tensor([[fx, fy, fz], ...]), # [n_atoms, 3]
                    "samples": tensor([0, 1, ...]),        # [n_atoms]
                },
            }
        """
        if output_list is None:
            output_list = ["energy"]

        device = batch["edge_vectors"].device

        # Unpack batch
        element_indices_nodes = batch["element_indices_nodes"]
        element_indices_neighbors = batch["element_indices_neighbors"]
        edge_vectors = batch["edge_vectors"]
        edge_distances = batch["edge_distances"]
        padding_mask = batch["padding_mask"]
        system_indices = batch["system_indices"]
        sample_indices = batch.get("sample_indices")
        reverse_neighbor_index = batch.get("reverse_neighbor_index")
        cutoff_factors = batch.get("cutoff_factors")

        n_atoms = element_indices_nodes.shape[0]
        n_systems = len(torch.unique(system_indices))

        if sample_indices is None:
            sample_indices = torch.arange(n_systems, device=device)

        # Check if we need gradients for forces/stress
        compute_forces = "forces" in output_list
        compute_stress = "stress" in output_list
        needs_positions_grad = compute_forces or compute_stress

        # Enable gradient tracking for positions if needed
        if needs_positions_grad and "positions" in batch:
            positions = batch["positions"]
            if not positions.requires_grad:
                positions = positions.detach().requires_grad_(True)
                batch["positions"] = positions

        # Run GNN feature extraction
        node_features_list, edge_features_list = self._calculate_features(
            element_indices_nodes=element_indices_nodes,
            element_indices_neighbors=element_indices_neighbors,
            edge_vectors=edge_vectors,
            edge_distances=edge_distances,
            padding_mask=padding_mask,
            reverse_neighbor_index=reverse_neighbor_index,
            cutoff_factors=cutoff_factors,
        )

        result = {}

        # Compute energy
        if "energy" in output_list:
            energy_dict = self._get_output_energy_dict(
                node_features_list=node_features_list,
                element_indices_nodes=element_indices_nodes,
                system_indices=system_indices,
                sample_indices=sample_indices,
                n_systems=n_systems,
            )
            result["energy"] = energy_dict

        # Compute forces (via autograd of energy w.r.t. positions)
        if "forces" in output_list:
            if "energy" not in result:
                # Need to compute energy first
                energy_dict = self._get_output_energy_dict(
                    node_features_list=node_features_list,
                    element_indices_nodes=element_indices_nodes,
                    system_indices=system_indices,
                    sample_indices=sample_indices,
                    n_systems=n_systems,
                )
            else:
                energy_dict = result["energy"]

            forces_dict = self._get_output_forces_dict(
                energy_dict=energy_dict,
                positions=batch["positions"],
                system_indices=system_indices,
            )
            result["forces"] = forces_dict

        # Compute stress
        if "stress" in output_list:
            # TODO: Implement stress calculation via strain derivatives
            logger.warning("Stress calculation not yet implemented")
            result["stress"] = {
                "values": torch.zeros(n_systems, 3, 3, device=device),
                "samples": sample_indices,
            }

        return result

    def _calculate_features(
        self,
        element_indices_nodes: torch.Tensor,
        element_indices_neighbors: torch.Tensor,
        edge_vectors: torch.Tensor,
        edge_distances: torch.Tensor,
        padding_mask: torch.Tensor,
        reverse_neighbor_index: Optional[torch.Tensor],
        cutoff_factors: Optional[torch.Tensor],
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Run GNN layers to extract node and edge features.

        Returns:
            node_features_list: List of node features [n_atoms, d_node] for each readout layer
            edge_features_list: List of edge features [n_edges, d_pet] for each GNN layer
        """
        n_atoms = element_indices_nodes.shape[0]
        n_edges = edge_vectors.shape[0]

        # Initialize node embeddings for first layer
        input_node_embeddings = self.node_embedders[0](element_indices_nodes)  # [n_atoms, d_node]

        # Initialize edge embeddings (messages)
        input_messages = self.edge_embedder(element_indices_neighbors)  # [n_edges, d_pet]

        # Reshape to [n_atoms, max_neighbors, d_pet] for NEF format
        # This requires knowing the NEF structure from padding_mask
        # For simplicity, we'll use the edge format and let the transformer handle it

        node_features_list = []
        edge_features_list = []

        current_node_features = input_node_embeddings
        current_edge_features = input_messages

        # Run through GNN layers
        for layer_idx, gnn_layer in enumerate(self.gnn_layers):
            # CartesianTransformer expects NEF format
            # Input: [n_atoms, max_neighbors, d_pet]
            # For now, this is a simplified version
            # TODO: Proper NEF formatting

            new_node_features, new_edge_features = gnn_layer(
                input_node_embeddings=current_node_features,
                input_messages=current_edge_features,
                element_indices_neighbors=element_indices_neighbors,
                edge_vectors=edge_vectors,
                padding_mask=padding_mask,
                edge_distances=edge_distances,
                cutoff_factors=cutoff_factors if cutoff_factors is not None else torch.ones_like(edge_distances),
                use_manual_attention=False,
            )

            # Store features for this layer
            if self.featurizer_type == "residual":
                node_features_list.append(new_node_features)
            edge_features_list.append(new_edge_features)

            # Update for next layer
            current_node_features = new_node_features
            current_edge_features = new_edge_features

        # For feedforward featurizer, combine all layers
        if self.featurizer_type == "feedforward":
            # TODO: Implement proper feedforward combination
            node_features_list = [current_node_features]

        return node_features_list, edge_features_list

    def _get_output_energy_dict(
        self,
        node_features_list: List[torch.Tensor],
        element_indices_nodes: torch.Tensor,
        system_indices: torch.Tensor,
        sample_indices: torch.Tensor,
        n_systems: int,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute energy predictions from node features.

        Returns:
            Dict with "values" [n_systems, 1] and "samples" [n_systems]
        """
        # Use node features to predict atomic energies
        # For now, use a simple linear head on the last layer features
        node_features = node_features_list[-1]  # [n_atoms, d_node]

        # Predict atomic energies
        if "energy" in self.node_heads:
            atomic_energies = self.node_heads["energy"](node_features)  # [n_atoms, 1]
        else:
            # Fallback: simple linear layer
            atomic_energies = torch.zeros(node_features.shape[0], 1, device=node_features.device)

        # Sum atomic energies to get system energies
        system_energies = sum_over_atoms_tensor(
            atomic_energies,
            system_indices,
            n_systems,
        )  # [n_systems, 1]

        return {
            "values": system_energies,
            "samples": sample_indices,
        }

    def _get_output_forces_dict(
        self,
        energy_dict: Dict[str, torch.Tensor],
        positions: torch.Tensor,
        system_indices: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute forces as negative gradient of energy w.r.t. positions.

        Returns:
            Dict with "values" [n_atoms, 3] and "samples" [n_atoms]
        """
        system_energies = energy_dict["values"]  # [n_systems, 1]

        # Compute total energy
        total_energy = system_energies.sum()

        # Compute gradient
        forces = -torch.autograd.grad(
            outputs=total_energy,
            inputs=positions,
            create_graph=self.training,  # Keep graph for training
            retain_graph=self.training,
        )[0]  # [n_atoms, 3]

        return {
            "values": forces,
            "samples": torch.arange(forces.shape[0], device=forces.device),
        }

    def requested_neighbor_lists(self):
        """Return list of requested neighbor list options."""
        # Simple neighbor list with full cutoff
        return [{
            "cutoff": self.cutoff,
            "full_list": True,
        }]
