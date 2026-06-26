"""
PET Model - Pure PyTorch (metatensor/metatomic removed)
"""

import logging
import typing
import warnings
from math import prod
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import torch
import torch.nn as nn

from .modules.transformer import CartesianTransformer
from .hypers import model_hypers
from metatrain.pet.utils import merge_dict, output_shapes

logger = logging.getLogger(__name__)

class PET(nn.Module):
    """
    PET (Positionally Equivariant Transformer) - Pure PyTorch implementation.

    Originally proposed in https://arxiv.org/abs/2305.19302v3

    Args:
        hypers: Model hyperparameters
    """

    NUM_FEATURE_TYPES: int = 2  # node + edge features

    def __init__(
        self,
        hypers: Dict[str, Any],
    ) -> None:
        super().__init__()
            
        self.hypers = model_hypers.copy()
        self.hypers = merge_dict(self.hypers, hypers)
        

        # Cache frequently accessed hyperparameters
        self.cutoff = float(self.hypers['cutoff'])
        self.cutoff_function = self.hypers['cutoff_function']
        self.cutoff_width = float(self.hypers['cutoff_width'])
        self.num_neighbors_adaptive = (
            float(self.hypers['num_neighbors_adaptive'])
            if self.hypers['num_neighbors_adaptive'] is not None
            else None
        )
        self.adaptive_cutoff_method = self.hypers['adaptive_cutoff_method']
        self.d_pet = self.hypers['d_pet']
        self.d_node = self.hypers['d_node']
        self.d_head = self.hypers['d_head']
        self.d_feedforward = self.hypers['d_feedforward']
        self.num_heads = self.hypers['num_heads']
        self.num_gnn_layers = self.hypers['num_gnn_layers']
        self.num_attention_layers = self.hypers['num_attention_layers']
        self.normalization = self.hypers['normalization']
        self.activation = self.hypers['activation']
        self.attention_temperature = self.hypers['attention_temperature']
        self.transformer_type = self.hypers['transformer_type']

        num_atomic_species = 102
        self.gnn_layers = torch.nn.ModuleList(
            [
                CartesianTransformer(
                    self.cutoff,
                    self.cutoff_width,
                    self.d_pet,
                    self.num_heads,
                    self.d_node,
                    self.d_feedforward,
                    self.num_attention_layers,
                    self.normalization,
                    self.activation,
                    self.attention_temperature,
                    self.transformer_type,
                    num_atomic_species,
                    layer_index == 0,  # is first layer
                )
                for layer_index in range(self.num_gnn_layers)
            ]
        )

        
        self.num_readout_layers = 1
        self.combination_norms = torch.nn.ModuleList(
            [torch.nn.LayerNorm(2 * self.d_pet) for _ in range(self.num_gnn_layers)]
        )
        self.combination_mlps = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Linear(2 * self.d_pet, 2 * self.d_pet),
                    torch.nn.SiLU(),
                    torch.nn.Linear(2 * self.d_pet, self.d_pet),
                )
                for _ in range(self.num_gnn_layers)
            ]
        )
        
        self.node_embedders = torch.nn.ModuleList(
            [
                torch.nn.Embedding(num_atomic_species, self.d_node)
                for _ in range(self.num_readout_layers)
            ]
        )
        self.edge_embedder = torch.nn.Embedding(num_atomic_species, self.d_pet)

        self.node_heads = torch.nn.ModuleDict()
        self.edge_heads = torch.nn.ModuleDict()
        self.node_last_layers = torch.nn.ModuleDict()
        self.edge_last_layers = torch.nn.ModuleDict()
        self.last_layer_feature_size = (
            self.num_readout_layers * self.d_head * self.NUM_FEATURE_TYPES
        )  # for LLPR

        # Simplified outputs
        # Conservative mode: energy (per-system), forces (per-atom), stress (per-system)
        # Non-conservative mode: non_conservative_forces (per-atom), non_conservative_stress (per-system)
        self.outputs = ["energy", "forces", "stress", "non_conservative_forces", "non_conservative_stress"]

        # Simplified target initialization for dict-based training
        # Only energy, non_conservative_forces, and non_conservative_stress need heads
        # forces and stress are derived from energy via autograd
        self.target_names: List[str] = []
        
        for target_name in ['energy', 'non_conservative_forces', 'non_conservative_stress']:
            self.target_names.append(target_name)

            out_size = output_shapes[target_name]

            # Create node and edge last layers
            self.node_last_layers[target_name] = nn.ModuleList([
                nn.ModuleDict({
                    "default": nn.Linear(self.d_head, out_size, bias=True)
                })
                for _ in range(self.num_readout_layers)
            ])

            self.edge_last_layers[target_name] = nn.ModuleList([
                nn.ModuleDict({
                    "default": nn.Linear(self.d_head, out_size, bias=True)
                })
                for _ in range(self.num_readout_layers)
            ])

        # Additive models disabled (removed ZBL, CompositionModel dependencies)
        # These were handled by the old trainer - dict_trainer doesn't use them
        self.additive_models = nn.ModuleList()

        # Scaler disabled (dict_trainer has its own Scaler)
        # self.scaler = None  # Removed

        logger.info("PET model initialized successfully")
        logger.info(f"  GNN layers: {self.num_gnn_layers}")
        logger.info(f"  Targets: {self.target_names}")

    def forward(
        self,
        batch_dict: Dict[str, torch.Tensor],
        outputs: List[str],
        
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Forward pass that returns simple dicts instead of TensorMaps.

        This is the simplified version that uses pure PyTorch throughout.

        :param systems: Pre-batched dict from prepare_batch_full
        :param outputs: Dict of requested outputs

        :return: Dict mapping output names to prediction dicts
        """
        # Unpack batch dict
        element_indices_nodes = batch_dict["element_indices_nodes"]
        element_indices_neighbors = batch_dict["element_indices_neighbors"]
        edge_vectors = batch_dict["edge_vectors"]
        edge_distances = batch_dict["edge_distances"]
        padding_mask = batch_dict["nef_mask"]
        reverse_neighbor_index = batch_dict["reverse_neighbor_index"]
        cutoff_factors = batch_dict["cutoff_factors"]
        system_indices = batch_dict["system_indices"]
        sample_indices = batch_dict["sample_indices"]

        return_dict: Dict[str, Dict[str, torch.Tensor]] = {}

        # Check if we need manual attention for double backward
        use_manual_attention = edge_vectors.requires_grad and self.training

        # **Stage 1: Calculate Features**
        with torch.profiler.record_function("PET::_calculate_features"):
            featurizer_inputs: Dict[str, torch.Tensor] = dict(
                element_indices_nodes=element_indices_nodes,
                element_indices_neighbors=element_indices_neighbors,
                edge_vectors=edge_vectors,
                edge_distances=edge_distances,
                reverse_neighbor_index=reverse_neighbor_index,
                padding_mask=padding_mask,
                cutoff_factors=cutoff_factors,
            )
            node_features_list, edge_features_list = self._feedforward_featurization_impl(
                featurizer_inputs,
                use_manual_attention=use_manual_attention,
            )


        # **Stage 3: Last Layer Features**
        with torch.profiler.record_function("PET::_calculate_last_layer_features"):
            node_last_layer_features_dict, edge_last_layer_features_dict = (
                self._calculate_last_layer_features(
                    node_features_list,
                    edge_features_list,
                )
            )

        # **Stage 4: Atomic Predictions**
        with torch.profiler.record_function("PET::_calculate_atomic_predictions"):
            node_atomic_predictions_dict, edge_atomic_predictions_dict = (
                self._calculate_atomic_predictions(
                    node_last_layer_features_dict,
                    edge_last_layer_features_dict,
                    padding_mask,
                    cutoff_factors,
                    outputs,
                )
            )
            atomic_predictions_dict = self._get_output_atomic_predictions_dict(
                node_atomic_predictions_dict,
                edge_atomic_predictions_dict,
                edge_vectors,
                system_indices,
                sample_indices,
                outputs,
            )

            for k, v in atomic_predictions_dict.items():
                return_dict[k] = v

        # **Post-processing (Evaluation Only)**
        # TODO: Implement scaler and additive models for dict format
        # For now, skip post-processing in dict mode
        if not self.training:
            pass  # Will implement scaler/additive for dicts later

        return return_dict

    def _feedforward_featurization_impl(
        self, inputs: Dict[str, torch.Tensor], use_manual_attention: bool
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Feedforward featurization: iterates features through all GNN layers,
        returning only the final layer outputs. Uses combination MLPs to mix
        forward and reversed edge messages at each layer.

        :param inputs: Dictionary containing input tensors required for feature
            computation
        :param use_manual_attention: Whether to use manual attention computation
            (required for double backward when edge vectors require gradients)
        :return: Tuple of two lists:
            - List of node feature tensors from the final GNN layer
            - List of edge feature tensors from the final GNN layer
        """
        node_features_list: List[torch.Tensor] = []
        edge_features_list: List[torch.Tensor] = []

        input_node_embeddings = self.node_embedders[0](inputs["element_indices_nodes"])
        input_edge_embeddings = self.edge_embedder(inputs["element_indices_neighbors"])
        for combination_norm, combination_mlp, gnn_layer in zip(
            self.combination_norms, self.combination_mlps, self.gnn_layers, strict=True
        ):
            output_node_embeddings, output_edge_embeddings = gnn_layer(
                input_node_embeddings,
                input_edge_embeddings,
                inputs["element_indices_neighbors"],
                inputs["edge_vectors"],
                inputs["padding_mask"],
                inputs["edge_distances"],
                inputs["cutoff_factors"],
                use_manual_attention,
            )

            # The GNN contraction happens by reordering the messages,
            # using a reversed neighbor list, so the new input message
            # from atom `j` to atom `i` in on the GNN layer N+1 is a
            # reversed message from atom `i` to atom `j` on the GNN layer N.
            input_node_embeddings = output_node_embeddings
            new_input_edge_embeddings = output_edge_embeddings.reshape(
                output_edge_embeddings.shape[0] * output_edge_embeddings.shape[1],
                output_edge_embeddings.shape[2],
            )[inputs["reverse_neighbor_index"]].reshape(
                output_edge_embeddings.shape[0],
                output_edge_embeddings.shape[1],
                output_edge_embeddings.shape[2],
            )
            # input_messages = 0.5 * (output_edge_embeddings + new_input_messages)
            concatenated = torch.cat(
                [output_edge_embeddings, new_input_edge_embeddings], dim=-1
            )
            input_edge_embeddings = (
                input_edge_embeddings
                + output_edge_embeddings
                + combination_mlp(combination_norm(concatenated))
            )

        node_features_list.append(input_node_embeddings)
        edge_features_list.append(input_edge_embeddings)
        return node_features_list, edge_features_list

    def _calculate_last_layer_features(
        self,
        node_features_list: List[torch.Tensor],
        edge_features_list: List[torch.Tensor],
    ) -> Tuple[Dict[str, List[torch.Tensor]], Dict[str, List[torch.Tensor]]]:
        """
        Apply output-specific heads to node and edge features from each GNN layer.
        Returns dictionaries mapping output names to lists of head-transformed features.

        :param node_features_list: List of node feature tensors from each GNN layer.
        :param edge_features_list: List of edge feature tensors from each GNN layer.
        :return: Tuple of two dictionaries:
            - Dictionary mapping output names to lists of node last layer features
            - Dictionary mapping output names to lists of edge last layer features
        """
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]] = {}
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]] = {}

        # Calculating node last layer features
        for output_name, node_heads in self.node_heads.items():
            if output_name not in node_last_layer_features_dict:
                node_last_layer_features_dict[output_name] = []
            for i, node_head in enumerate(node_heads):
                node_last_layer_features_dict[output_name].append(
                    node_head(node_features_list[i])
                )

        # Calculating edge last layer features
        for output_name, edge_heads in self.edge_heads.items():
            if output_name not in edge_last_layer_features_dict:
                edge_last_layer_features_dict[output_name] = []
            for i, edge_head in enumerate(edge_heads):
                edge_last_layer_features_dict[output_name].append(
                    edge_head(edge_features_list[i])
                )

        return node_last_layer_features_dict, edge_last_layer_features_dict

    def _calculate_atomic_predictions(
        self,
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        padding_mask: torch.Tensor,
        cutoff_factors: torch.Tensor,
        outputs: Dict[str, Dict],
    ) -> Tuple[
        Dict[str, List[List[torch.Tensor]]], Dict[str, List[List[torch.Tensor]]]
    ]:
        """
        Apply final linear layers to last layer features to produce
        per-atom predictions. Handles multiple blocks per output and sums
        edge contributions with cutoff weighting.

        :param node_last_layer_features_dict: Dictionary mapping output names to
            lists of node last layer features.
        :param edge_last_layer_features_dict: Dictionary mapping output names to
            lists of edge last layer features.
        :param padding_mask: Boolean mask indicating real vs padded neighbors
            [n_atoms, max_num_neighbors].
        :param cutoff_factors: Tensor of cutoff factors for edge distances
            [n_atoms, max_num_neighbors].
        :param outputs: Dictionary of requested outputs.
        :return: Tuple of two dictionaries:
            - Dictionary mapping output names to lists of lists of node atomic
              prediction tensors (one list per GNN layer, one tensor per block)
            - Dictionary mapping output names to lists of lists of edge atomic
              prediction tensors (one list per GNN layer, one tensor per block)
        """
        node_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]] = {}
        edge_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]] = {}

        # Computing node atomic predictions. Since we have last layer features
        # for each GNN layer, and each last layer can have multiple blocks,
        # we apply each last layer block to each of the last layer features.

        for output_name, node_last_layers in self.node_last_layers.items():
            if output_name in outputs:
                node_atomic_predictions_dict[output_name] = torch.jit.annotate(
                    List[List[torch.Tensor]], []
                )
                for i, node_last_layer in enumerate(node_last_layers):
                    node_last_layer_features = node_last_layer_features_dict[
                        output_name
                    ][i]
                    node_atomic_predictions_by_block: List[torch.Tensor] = []
                    for node_last_layer_by_block in node_last_layer.values():
                        node_atomic_predictions_by_block.append(
                            node_last_layer_by_block(node_last_layer_features)
                        )
                    node_atomic_predictions_dict[output_name].append(
                        node_atomic_predictions_by_block
                    )

        # Computing edge atomic predictions. Following the same logic as above,
        # we (1) iterate over the last layer features and last layer blocks, and (2)
        # sum the edge features with cutoff factors to get their per-node contribution.

        for output_name, edge_last_layers in self.edge_last_layers.items():
            if output_name in outputs:
                edge_atomic_predictions_dict[output_name] = torch.jit.annotate(
                    List[List[torch.Tensor]], []
                )
                for i, edge_last_layer in enumerate(edge_last_layers):
                    edge_last_layer_features = edge_last_layer_features_dict[
                        output_name
                    ][i]
                    edge_atomic_predictions_by_block: List[torch.Tensor] = []
                    for edge_last_layer_by_block in edge_last_layer.values():
                        edge_atomic_predictions = edge_last_layer_by_block(
                            edge_last_layer_features
                        )
                        expanded_padding_mask = padding_mask[..., None].repeat(
                            1, 1, edge_atomic_predictions.shape[2]
                        )
                        edge_atomic_predictions = torch.where(
                            ~expanded_padding_mask, 0.0, edge_atomic_predictions
                        )
                        edge_atomic_predictions_by_block.append(
                            (edge_atomic_predictions * cutoff_factors[:, :, None]).sum(
                                dim=1
                            )
                        )
                    edge_atomic_predictions_dict[output_name].append(
                        edge_atomic_predictions_by_block
                    )

        return node_atomic_predictions_dict, edge_atomic_predictions_dict

    def _get_output_atomic_predictions_dict(
        self,
        node_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]],
        edge_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]],
        edge_vectors: torch.Tensor,
        system_indices: torch.Tensor,
        sample_indices: torch.Tensor,
        outputs: Dict[str, Dict],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Dict-based version of _get_output_atomic_predictions.

        Returns predictions as simple dicts instead of TensorMaps.

        :return: Dictionary mapping output names to prediction dicts:
            {
                "energy": {
                    "values": torch.Tensor,  # [n_atoms, ...] or [n_systems]
                    "system_indices": torch.Tensor,  # [n_atoms]
                    "atom_indices": torch.Tensor,  # [n_atoms]
                    "per_atom": bool,
                },
                ...
            }
        """
        atomic_predictions_dict_output: Dict[str, Dict[str, torch.Tensor]] = {}

        for output_name in self.target_names:
            if output_name not in outputs:
                continue

            # Accumulate predictions from all layers and blocks
            # For most cases, there's only one block (all atoms treated the same)
            # For atomic_basis targets, there are multiple blocks (one per atom type)

            node_preds_blocks = node_atomic_predictions_dict[output_name]
            edge_preds_blocks = edge_atomic_predictions_dict[output_name]

            # Sum over all layers
            combined_predictions = None
            for layer_idx in range(len(node_preds_blocks)):
                node_layer = node_preds_blocks[layer_idx]
                edge_layer = edge_preds_blocks[layer_idx]

                # For now, assume single block (most common case)
                # TODO: Handle multi-block case for atomic_basis
                if len(node_layer) > 1:
                    raise NotImplementedError(
                        "Multi-block outputs (atomic_basis) not yet supported in dict mode"
                    )

                node_pred = node_layer[0]  # [n_atoms, ...]
                edge_pred = edge_layer[0]  # [n_atoms, ...]

                layer_pred = node_pred + edge_pred

                if combined_predictions is None:
                    combined_predictions = layer_pred
                else:
                    combined_predictions = combined_predictions + layer_pred

            assert combined_predictions is not None

            # Handle special case: non_conservative_stress
            # This requires symmetrization and volume normalization
            if output_name == "non_conservative_stress":
                # combined_predictions shape: [n_atoms, 9] for 9 components of 3x3 matrix
                # We need to determine num_properties from the shape
                # For stress: typically 1 property, so output is [n_atoms, 9, 1]
                if combined_predictions.dim() == 2:
                    num_properties = 1
                else:
                    num_properties = combined_predictions.shape[-1] // 9

                combined_predictions = process_non_conservative_stress(
                    combined_predictions,
                    batch_dict,
                    system_indices,
                    num_properties,
                )
                # Output shape: [n_atoms, 3, 3, num_properties]
                # Flatten back to [n_atoms, 9*num_properties]
                combined_predictions = combined_predictions.reshape(
                    combined_predictions.shape[0], -1
                )
            
            filtered_system_indices = system_indices
            filtered_atom_indices = sample_indices

            # Check if per-atom or per-system output
            # Forces and non-conservative outputs are per-atom
            # Energy and stress are per-system (sum over atoms)
            per_atom = output_name in ("forces", "non_conservative_forces", "non_conservative_stress")

            if per_atom:
                # Return per-atom predictions as-is
                values = combined_predictions
            else:
                # Sum over atoms to get per-system predictions
                # Group by system_indices and sum
                n_systems = system_indices.max().item() + 1
                output_shape = list(combined_predictions.shape[1:])
                summed = torch.zeros(
                    [n_systems] + output_shape,
                    dtype=combined_predictions.dtype,
                    device=combined_predictions.device,
                )

                for i in range(n_systems):
                    mask = filtered_system_indices == i
                    if mask.any():
                        summed[i] = combined_predictions[mask].sum(dim=0)

                values = summed
                # For per-system, indices are just system IDs
                filtered_system_indices = torch.arange(
                    n_systems, device=values.device, dtype=torch.long
                )
                filtered_atom_indices = torch.zeros_like(filtered_system_indices)

            atomic_predictions_dict_output[output_name] = {
                "values": values,
                "system_indices": filtered_system_indices,
                "atom_indices": filtered_atom_indices,
                "per_atom": per_atom,
            }

        return atomic_predictions_dict_output

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint: Dict[str, Any],
        context: Literal["restart", "finetune", "export"],
    ) -> "PET":
        if context in {"restart", "finetune", "export"}:
            logging.info(f"Using latest model from epoch {checkpoint['epoch']}")
            model_state_dict = checkpoint["model_state_dict"]
            model_state_dict = checkpoint.get("best_model_state_dict", model_state_dict) # jiahang: debug! this is to make sure old checkpoints using "best_model_state_dict" can still be loaded.
        else:
            raise ValueError("Unknown context tag for checkpoint loading!")

        # Create the model
        model_data = checkpoint["model_data"]
        model = cls(
            hypers=model_data["model_hypers"],
            dataset_info=model_data["dataset_info"],
        )
        state_dict_iter = iter(model_state_dict.values())
        next(state_dict_iter)
        dtype = next(state_dict_iter).dtype
        model.to(dtype).load_state_dict(model_state_dict)

        return model

    def _add_output(self, target_name: str) -> None:
        """
        Register a new output target by creating corresponding heads and last layers.
        Sets up node/edge heads and linear layers for all readout layers.

        :param target_name: Name of the target to add.
        """

        self.node_heads[target_name] = torch.nn.Sequential(
            torch.nn.Linear(self.d_node, self.d_head),
            torch.nn.SiLU(),
            torch.nn.Linear(self.d_head, self.d_head),
            torch.nn.SiLU(),
        )
                

        self.edge_heads[target_name] = torch.nn.Sequential(
            torch.nn.Linear(self.d_pet, self.d_head),
            torch.nn.SiLU(),
            torch.nn.Linear(self.d_head, self.d_head),
            torch.nn.SiLU(),
        )

        self.node_last_layers[target_name] = torch.nn.Linear(
            self.d_head,
            output_shapes[target_name],
            bias=True,
        )

        self.edge_last_layers[target_name] = torch.nn.Linear(
            self.d_head,
            output_shapes[target_name],
            bias=True,
        )

def process_non_conservative_stress(
    tensor: torch.Tensor,
    batch_dict: Dict[str, torch.Tensor],
    system_indices: torch.Tensor,
    num_properties: int,
) -> torch.Tensor:
    """
    Symmetrizes and normalizes by the volume rank-2 Cartesian tensors that are meant
    to predict the non-conservative stress.

    :param tensor: Tensor of shape [n_atoms, 9 * num_properties].
    :param batch_dict: Batch dict containing 'cell' tensor [n_systems, 3, 3].
    :param system_indices: Tensor mapping each atom to its system index [n_atoms].
    :param num_properties: Number of properties in the tensor (e.g., 6 for stress).
    :return: Symmetrized tensor of shape [n_atoms, 3, 3, num_properties], divided by the
        cell volume.
    """
    # Reshape to 3x3 matrix per atom
    tensor_as_three_by_three = tensor.reshape(-1, 3, 3, num_properties)

    # Normalize by cell volume from batch_dict
    # cell shape: [n_systems, 3, 3]
    cell = batch_dict["cell"]
    volumes = torch.abs(torch.det(cell))  # [n_systems]
    # Zero volume can happen due to convention of zero cell
    # vectors for non-periodic directions. The actual volume is +inf
    volumes[volumes == 0.0] = torch.inf
    volumes_by_atom = volumes[system_indices].unsqueeze(1).unsqueeze(2).unsqueeze(3)
    tensor_as_three_by_three = tensor_as_three_by_three / volumes_by_atom

    # Symmetrize
    tensor_as_three_by_three = (
        tensor_as_three_by_three + tensor_as_three_by_three.transpose(1, 2)
    ) / 2.0

    return tensor_as_three_by_three


