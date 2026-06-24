"""
Minimal Standalone PET Model - Pure PyTorch Implementation

This is a complete rewrite of the PET model removing all dependencies on:
- metatensor
- metatomic
- metatrain framework

Only pure PyTorch tensors and simple dicts.
"""

import logging
import warnings
from math import prod
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .minimal_utils import DatasetInfo, TargetInfo, dtype_to_str, sum_over_atoms_tensor
from .documentation import ModelHypers
from .modules.transformer import CartesianTransformer
from .modules.finetuning import apply_finetuning_strategy

logger = logging.getLogger(__name__)


class PET(nn.Module):
    """
    Pure PyTorch PET (Positionally Equivariant Transformer) Model.

    A Graph Neural Network for molecular property prediction that uses:
    - Cartesian coordinates as input
    - Multi-layer message passing
    - Equivariant transformations

    This version is standalone - no metatensor, no metatomic, no framework dependencies.
    """

    def __init__(
        self,
        hypers: Union[Dict[str, Any], ModelHypers],
        dataset_info: Optional[DatasetInfo] = None,
    ):
        """
        Initialize PET model.

        Args:
            hypers: Model hyperparameters (dict or ModelHypers)
            dataset_info: Dataset metadata (optional)
        """
        super().__init__()

        # Convert hypers to dict if needed
        if isinstance(hypers, ModelHypers):
            self.hypers = hypers
        elif isinstance(hypers, dict):
            from .documentation import ModelHypers
            self.hypers = ModelHypers(**hypers)
        else:
            raise TypeError(f"hypers must be dict or ModelHypers, got {type(hypers)}")

        # Extract commonly used hypers
        self.cutoff_radius = self.hypers.cutoff_radius
        self.num_gnn_layers = self.hypers.num_gnn_layers
        self.num_channels = self.hypers.num_channels
        self.max_radial = self.hypers.max_radial
        self.max_angular = self.hypers.max_angular

        # Determine number of elements
        if dataset_info is not None and dataset_info.atomic_types is not None:
            self.atomic_types = sorted(dataset_info.atomic_types)
        else:
            # Default to common elements (H-Ar)
            self.atomic_types = list(range(1, 19))

        self.num_elements = len(self.atomic_types)

        # Create species to index mapping
        self.species_to_species_index = {
            species: i for i, species in enumerate(self.atomic_types)
        }

        # Initialize transformer (core architecture)
        logger.info("Initializing CartesianTransformer...")
        self.transformer = CartesianTransformer(
            num_elements=self.num_elements,
            num_gnn_layers=self.hypers.num_gnn_layers,
            num_channels=self.hypers.num_channels,
            max_radial=self.hypers.max_radial,
            max_angular=self.hypers.max_angular,
            # Add other transformer params from hypers
            feedforward_multiplier=getattr(self.hypers, 'feedforward_multiplier', 2),
            dropout=getattr(self.hypers, 'dropout', 0.0),
        )

        # Output heads
        self.output_heads = nn.ModuleDict()
        self.num_per_atom_outputs = self.hypers.num_per_atom_outputs or {}

        for output_name, num_outputs in self.num_per_atom_outputs.items():
            self.output_heads[output_name] = nn.Linear(
                self.num_channels,
                num_outputs
            )

        logger.info(f"PET model initialized with {self.num_elements} elements")
        logger.info(f"Outputs: {list(self.num_per_atom_outputs.keys())}")

    def forward_dict(
        self,
        batch: Dict[str, torch.Tensor],
        output_list: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Forward pass returning simple dicts.

        Args:
            batch: Batch dict from prepare_batch_full() containing:
                - element_indices_nodes: [n_atoms] atom types
                - element_indices_neighbors: [n_edges] neighbor types
                - edge_vectors: [n_edges, 3] edge vectors
                - edge_distances: [n_edges] distances
                - padding_mask: [n_edges] mask for valid edges
                - system_indices: [n_atoms] which system each atom belongs to
                - reverse_neighbor_index: [n_edges] reverse edge indices
                - cutoff_factors: [n_edges] cutoff weights
                - sample_indices: [n_systems] system indices

            output_list: List of outputs to compute (e.g., ["energy", "forces"])
                        If None, computes all available outputs

        Returns:
            Dict mapping output names to dicts with "values" and "samples"
        """
        if output_list is None:
            output_list = list(self.num_per_atom_outputs.keys())

        device = batch["edge_vectors"].device

        # Unpack batch
        element_indices_nodes = batch["element_indices_nodes"]
        element_indices_neighbors = batch["element_indices_neighbors"]
        edge_vectors = batch["edge_vectors"]
        edge_distances = batch["edge_distances"]
        padding_mask = batch["padding_mask"]
        system_indices = batch["system_indices"]
        sample_indices = batch["sample_indices"]
        reverse_neighbor_index = batch.get("reverse_neighbor_index")
        cutoff_factors = batch.get("cutoff_factors")

        n_atoms = element_indices_nodes.shape[0]
        n_systems = len(torch.unique(system_indices))

        # Run transformer
        with torch.profiler.record_function("PET::transformer"):
            node_features = self.transformer(
                element_indices_nodes=element_indices_nodes,
                element_indices_neighbors=element_indices_neighbors,
                edge_vectors=edge_vectors,
                edge_distances=edge_distances,
                padding_mask=padding_mask,
                reverse_neighbor_index=reverse_neighbor_index,
                cutoff_factors=cutoff_factors,
            )

        # Generate outputs
        return_dict = {}

        with torch.profiler.record_function("PET::output_heads"):
            # Atomic predictions (per-atom outputs)
            for output_name in output_list:
                if output_name in self.output_heads:
                    # Per-atom prediction
                    atomic_preds = self.output_heads[output_name](node_features)  # [n_atoms, n_out]

                    return_dict[output_name] = {
                        "values": atomic_preds,
                        "samples": torch.arange(n_atoms, device=device),
                    }

            # Derived outputs
            if "energy" in output_list and "energy" not in return_dict:
                # Energy = sum of atomic energies
                if "atomic_energy" in self.output_heads:
                    atomic_energies = self.output_heads["atomic_energy"](node_features)
                    energies = sum_over_atoms_tensor(
                        atomic_energies, system_indices, n_systems
                    )
                    return_dict["energy"] = {
                        "values": energies,
                        "samples": sample_indices,
                    }

            if "forces" in output_list and "positions" in batch:
                # Forces = -grad(energy, positions)
                if "energy" in return_dict:
                    positions = batch["positions"]
                    if not positions.requires_grad:
                        positions.requires_grad_(True)

                    # Recompute energy with gradient
                    energies = return_dict["energy"]["values"]

                    # Compute gradients
                    grad_outputs = torch.ones_like(energies)
                    forces = -torch.autograd.grad(
                        outputs=energies.sum(),
                        inputs=positions,
                        grad_outputs=grad_outputs,
                        create_graph=self.training,
                        retain_graph=True,
                    )[0]

                    return_dict["forces"] = {
                        "values": forces,
                        "samples": torch.arange(n_atoms, device=device),
                    }

            if "stress" in output_list and "cell" in batch:
                # Stress computation (simplified)
                # TODO: Implement proper virial stress
                warnings.warn("Stress computation not yet implemented")

        return return_dict

    def _get_output_energy_dict(
        self,
        node_features: torch.Tensor,
        system_indices: torch.Tensor,
        n_systems: int,
    ) -> Dict[str, torch.Tensor]:
        """Compute system energies from node features."""
        if "energy" not in self.output_heads:
            raise ValueError("Energy output head not configured")

        # Per-atom energies
        atomic_energies = self.output_heads["energy"](node_features)  # [n_atoms, 1]

        # Sum to system energies
        energies = sum_over_atoms_tensor(atomic_energies, system_indices, n_systems)

        return {
            "values": energies,
            "samples": torch.arange(n_systems, device=energies.device),
        }

    def _get_output_forces_dict(
        self,
        energies: torch.Tensor,
        positions: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute forces as negative gradient of energy."""
        # Ensure positions requires grad
        if not positions.requires_grad:
            positions.requires_grad_(True)

        # Compute gradient
        grad_outputs = torch.ones_like(energies)
        forces = -torch.autograd.grad(
            outputs=energies.sum(),
            inputs=positions,
            grad_outputs=grad_outputs,
            create_graph=self.training,
            retain_graph=True,
        )[0]

        n_atoms = forces.shape[0]

        return {
            "values": forces,
            "samples": torch.arange(n_atoms, device=forces.device),
        }

    def save(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "hypers": self.hypers.__dict__ if hasattr(self.hypers, '__dict__') else self.hypers,
            "atomic_types": self.atomic_types,
        }
        torch.save(checkpoint, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load(cls, path: str, device: Optional[str] = None):
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device)

        # Create model
        model = cls(
            hypers=checkpoint["hypers"],
            dataset_info=None,  # Will use atomic_types from checkpoint
        )
        model.atomic_types = checkpoint["atomic_types"]

        # Load weights
        model.load_state_dict(checkpoint["model_state_dict"])

        if device:
            model = model.to(device)

        logger.info(f"Model loaded from {path}")
        return model

    def __repr__(self):
        return (
            f"PET(\n"
            f"  num_elements={self.num_elements},\n"
            f"  num_gnn_layers={self.num_gnn_layers},\n"
            f"  num_channels={self.num_channels},\n"
            f"  cutoff_radius={self.cutoff_radius},\n"
            f"  outputs={list(self.num_per_atom_outputs.keys())}\n"
            f")"
        )
