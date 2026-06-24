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

from .minimal_utils import DatasetInfo, TargetInfo, dtype_to_str, sum_over_atoms_tensor
from .documentation import ModelHypers
from .modules.finetuning import apply_finetuning_strategy
from .modules.transformer import CartesianTransformer

logger = logging.getLogger(__name__)

# Stub classes for removed dependencies
class ModelOutput:
    def __init__(self, **kwargs):
        self.per_atom = kwargs.get('per_atom', False)

class NeighborListOptions:
    def __init__(self, cutoff, full_list=True, strict=True):
        self.cutoff = cutoff
        self.full_list = full_list
        self.strict = strict

# Get featurizer types from hypers
AVAILABLE_FEATURIZERS = ("residual", "feedforward")


class PET(nn.Module):
    """
    PET (Positionally Equivariant Transformer) - Pure PyTorch implementation.

    Originally proposed in https://arxiv.org/abs/2305.19302v3

    Args:
        hypers: Model hyperparameters
        dataset_info: Dataset metadata (atomic types, targets)
    """

    NUM_FEATURE_TYPES: int = 2  # node + edge features

    def __init__(
        self,
        hypers: Union[Dict[str, Any], ModelHypers],
        dataset_info: Optional[DatasetInfo] = None
    ) -> None:
        super().__init__()

        # Parse hypers
        if isinstance(hypers, dict):
            self.hypers = ModelHypers(**hypers)
        elif isinstance(hypers, ModelHypers):
            self.hypers = hypers
        else:
            self.hypers = ModelHypers(**dict(hypers))

        # Set default dataset_info if not provided
        if dataset_info is None:
            dataset_info = DatasetInfo(
                atomic_types=list(range(1, 19)),  # H to Ar
                targets={}
            )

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

        self.atomic_types = sorted(dataset_info.atomic_types)
        self.species_to_species_index = {
            species: idx for idx, species in enumerate(self.atomic_types)
        }
        self.requested_nl = NeighborListOptions(
            cutoff=self.cutoff,
            full_list=True,
            strict=True,
        )
        num_atomic_species = len(self.atomic_types)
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
        if self.featurizer_type not in AVAILABLE_FEATURIZERS:
            raise ValueError(
                f"Unknown featurizer type: {self.featurizer_type}. "
                f"Available options are: {AVAILABLE_FEATURIZERS}"
            )
        if self.featurizer_type == "feedforward":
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
        else:
            self.num_readout_layers = self.num_gnn_layers
            self.combination_norms = torch.nn.ModuleList()
            self.combination_mlps = torch.nn.ModuleList()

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

        # Simplified outputs (no TensorMap metadata)
        self.outputs = {
            "energy": ModelOutput(per_atom=False),
            "forces": ModelOutput(per_atom=True),
            "stress": ModelOutput(per_atom=False),
        }

        # Simplified target initialization for dict-based training
        self.target_names: List[str] = []
        if dataset_info and dataset_info.targets:
            for target_name, target_info in dataset_info.targets.items():
                self.target_names.append(target_name)
                # Simple output head for each target
                if target_info.quantity == "energy":
                    self.node_last_layers[target_name] = nn.Linear(
                        self.last_layer_feature_size, 1
                    )
                elif target_info.quantity == "forces":
                    # Forces computed via autograd
                    pass
                elif target_info.quantity == "stress":
                    # Stress computed via autograd
                    pass

        # Create species index mapping as a buffer (for device handling)
        species_index_tensor = torch.full((max(self.atomic_types) + 1,), -1, dtype=torch.long)
        for i, species in enumerate(self.atomic_types):
            species_index_tensor[species] = i
        self.register_buffer("species_index_buffer", species_index_tensor)

        # Long-range interactions disabled (removed LongRangeFeaturizer dependency)
        self.long_range = False

        # Additive models disabled (removed ZBL, CompositionModel dependencies)
        # These were handled by the old trainer - dict_trainer doesn't use them
        self.additive_models = nn.ModuleList()

        # Scaler disabled (dict_trainer has its own ScalerDict)
        # self.scaler = None  # Removed

        # Compatibility module for systems_to_batch conversion
        # Only used if forward_dict receives List[System] instead of dict
        self.compatibility = None  # Will be lazy-initialized if needed

        logger.info("PET model initialized successfully")
        logger.info(f"  Atomic types: {self.atomic_types}")
        logger.info(f"  GNN layers: {self.num_gnn_layers}")
        logger.info(f"  Targets: {self.target_names}")

        # Finetuning configuration
        self.finetune_config: Dict[str, Any] = {}

    def supported_outputs(self) -> Dict[str, ModelOutput]:
        """Return dict of supported model outputs."""
        return self.outputs

    def requested_neighbor_lists(self) -> List[NeighborListOptions]:
        """Return list of requested neighbor list options."""
        return [self.requested_nl]
        # merge old and new dataset info
        merged_info = self.dataset_info.union(dataset_info)
        new_atomic_types = [
            at for at in merged_info.atomic_types if at not in self.atomic_types
        ]
        new_targets = {
            key: value
            for key, value in merged_info.targets.items()
            if key not in self.dataset_info.targets
        }
        self.has_new_targets = len(new_targets) > 0

        if len(new_atomic_types) > 0:
            raise ValueError(
                f"New atomic types found in the dataset: {new_atomic_types}. "
                "The PET model does not support adding new atomic types."
            )

        # Modified dataset_info with the targets as they will be seen by PET
        # during training.
        train_dataset_info = self._train_dataset_info(dataset_info)

        # register new outputs as new last layers
        for target_name in new_targets:
            self.target_names.append(target_name)
            self._add_output(target_name, train_dataset_info.targets[target_name])

        self.dataset_info = merged_info

        # restart the composition and scaler models
        self.additive_models[0] = self.additive_models[0].restart(
            dataset_info=DatasetInfo(
                length_unit=train_dataset_info.length_unit,
                atomic_types=self.atomic_types,
                targets={
                    target_name: target_info
                    for target_name, target_info in train_dataset_info.targets.items()
                    if CompositionModel.is_valid_target(target_name, target_info)
                },
            ),
        )
        self.scaler = self.scaler.restart(train_dataset_info)

        return self

    def requested_neighbor_lists(self) -> List[NeighborListOptions]:
        return [self.requested_nl]

    # === OLD METHODS REMOVED (forward, restart, export, etc.) ===
    # These methods used TensorMap/metatensor and are not needed for dict training

    def forward_dict(
        self,
        systems: Union[List[System], Dict[str, torch.Tensor]],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[torch.Tensor] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Forward pass that returns simple dicts instead of TensorMaps.

        This is the simplified version that uses pure PyTorch throughout.

        :param systems: Either List[System] or pre-batched dict from prepare_batch_full
        :param outputs: Dict of requested outputs
        :param selected_atoms: Optional boolean mask [n_atoms] for atom selection
        :return: Dict mapping output names to prediction dicts
        """
        # If systems is already a dict (from prepare_batch_full), use it
        if isinstance(systems, dict):
            batch_dict = systems
            device = batch_dict["edge_vectors"].device
        else:
            # Convert systems to batch
            device = systems[0].device if hasattr(systems[0], 'device') else systems[0].positions.device

            nl_options = self.requested_neighbor_lists()[0]

            batch_dict = self.compatibility.systems_to_batch_compatible(
                systems,
                nl_options,
                self.atomic_types,
                self.species_to_species_index,
                self.cutoff_function,
                self.cutoff_width,
                self.num_neighbors_adaptive,
                self.adaptive_cutoff_method,
            )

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

        # Move labels to device if needed
        if self.single_label.values.device != device:
            self._move_labels_to_device(device)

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
            node_features_list, edge_features_list = self._calculate_features(
                featurizer_inputs,
                use_manual_attention=use_manual_attention,
            )

            # Long-range features if enabled
            if self.long_range:
                if isinstance(systems, dict):
                    raise NotImplementedError("Long-range with dict input not yet supported")
                long_range_features = self._calculate_long_range_features(
                    systems, node_features_list, edge_distances, padding_mask
                )
                for i in range(self.num_readout_layers):
                    node_features_list[i] = (
                        node_features_list[i] + long_range_features
                    ) * 0.5**0.5

        # **Stage 2: Intermediate Features (if requested)**
        with torch.profiler.record_function("PET::_get_output_features"):
            if "features" in outputs:
                features_dict = self._get_output_features_dict(
                    node_features_list,
                    edge_features_list,
                    cutoff_factors,
                    system_indices,
                    sample_indices,
                    selected_atoms,
                    outputs["features"].per_atom,
                )
                return_dict["features"] = features_dict

        # **Stage 3: Last Layer Features**
        with torch.profiler.record_function("PET::_calculate_last_layer_features"):
            node_last_layer_features_dict, edge_last_layer_features_dict = (
                self._calculate_last_layer_features(
                    node_features_list,
                    edge_features_list,
                )
            )
            last_layer_features_dict = self._get_output_last_layer_features_dict(
                node_last_layer_features_dict,
                edge_last_layer_features_dict,
                cutoff_factors,
                system_indices,
                sample_indices,
                selected_atoms,
                outputs,
            )

            for k, v in last_layer_features_dict.items():
                return_dict[k] = v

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
                selected_atoms,
            )

            for k, v in atomic_predictions_dict.items():
                return_dict[k] = v

        # **Post-processing (Evaluation Only)**
        # TODO: Implement scaler and additive models for dict format
        # For now, skip post-processing in dict mode
        if not self.training:
            pass  # Will implement scaler/additive for dicts later

        return return_dict

    def _calculate_features(
        self, inputs: Dict[str, torch.Tensor], use_manual_attention: bool
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Calculate node and edge features using the selected featurization strategy.
        Returns lists of feature tensors from GNN layers.

        :param inputs: Dictionary containing input tensors required for feature
            computation
        :param use_manual_attention: Whether to use manual attention computation
            (required for double backward when edge vectors require gradients)
        :return: Tuple of two lists:
            - List of node feature tensors
            - List of edge feature tensors
            In the case of feedforward featurization, each list contains a single tensor
            from the final GNN layer. In the case of residual featurization, each list
            contains tensors from all GNN layers.
        """
        if self.featurizer_type == "feedforward":
            return self._feedforward_featurization_impl(inputs, use_manual_attention)
        else:
            return self._residual_featurization_impl(inputs, use_manual_attention)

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

    def _residual_featurization_impl(
        self, inputs: Dict[str, torch.Tensor], use_manual_attention: bool
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Residual featurization: saves intermediate features from each GNN layer
        for use in readout. Averages forward and reversed edge messages between layers.

        :param inputs: Dictionary containing input tensors required for feature
            computation
        :param use_manual_attention: Whether to use manual attention computation
            (required for double backward when edge vectors require gradients)
        :return: Tuple of two lists:
            - List of node feature tensors from all GNN layers
            - List of edge feature tensors from all GNN layers
        """
        node_features_list: List[torch.Tensor] = []
        edge_features_list: List[torch.Tensor] = []
        input_edge_embeddings = self.edge_embedder(inputs["element_indices_neighbors"])
        for node_embedder, gnn_layer in zip(
            self.node_embedders, self.gnn_layers, strict=True
        ):
            input_node_embeddings = node_embedder(inputs["element_indices_nodes"])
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
            node_features_list.append(output_node_embeddings)
            edge_features_list.append(output_edge_embeddings)

            # The GNN contraction happens by reordering the messages,
            # using a reversed neighbor list, so the new input message
            # from atom `j` to atom `i` in on the GNN layer N+1 is a
            # reversed message from atom `i` to atom `j` on the GNN layer N.
            # (Flatten, index, and reshape to the original shape)
            new_input_messages = output_edge_embeddings.reshape(
                output_edge_embeddings.shape[0] * output_edge_embeddings.shape[1],
                output_edge_embeddings.shape[2],
            )[inputs["reverse_neighbor_index"]].reshape(
                output_edge_embeddings.shape[0],
                output_edge_embeddings.shape[1],
                output_edge_embeddings.shape[2],
            )
            input_edge_embeddings = 0.5 * (input_edge_embeddings + new_input_messages)
        return node_features_list, edge_features_list

    def _calculate_long_range_features(
        self,
        systems: List[System],
        node_features_list: List[torch.Tensor],
        edge_distances: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate long-range electrostatic features using Ewald summation.
        Forces use_ewald=True during training for stability.

        :param systems: List of `metatomic.torch.System` objects to process.
        :param node_features_list: List of node feature tensors from each GNN layer.
        :param edge_distances: Tensor of edge distances [n_atoms, max_num_neighbors].
        :param padding_mask: Boolean mask indicating real vs padded neighbors
            [n_atoms, max_num_neighbors].
        :return: Tensor of long-range features [n_atoms, d_pet].
        """
        if self.training:
            # Currently, the long-range implementation show instabilities
            # during training if P3MCalculator is used instead of the
            # EwaldCalculator. We will use the EwaldCalculator for training.
            self.long_range_featurizer.use_ewald = True
        flattened_lengths = edge_distances[padding_mask]
        short_range_features = (
            torch.stack(node_features_list).sum(dim=0)
            * (1 / len(node_features_list)) ** 0.5
        )
        long_range_features = self.long_range_featurizer(
            systems, short_range_features, flattened_lengths
        )
        return long_range_features

    def _get_cutoff_stats(
        self,
        atomic_cutoffs: torch.Tensor,
        padding_mask: torch.Tensor,
        sample_labels: Labels,
        selected_atoms: Optional[Labels],
        per_atom: bool,
    ) -> TensorMap:
        # padding_mask is True for real edges, False for padding, shape
        # (num_nodes, max_edges_per_node).
        num_neighbors = padding_mask.sum(dim=-1).to(atomic_cutoffs.dtype)
        values = torch.stack([atomic_cutoffs, num_neighbors], dim=-1)
        tmap = TensorMap(
            keys=self.single_label,
            blocks=[
                TensorBlock(
                    values=values,
                    samples=sample_labels,
                    components=[],
                    properties=Labels(
                        names=["property"],
                        values=torch.tensor([[0], [1]], device=values.device),
                        assume_unique=True,
                    ),
                )
            ],
        )
        if selected_atoms is not None:
            tmap = mts.slice(tmap, axis="samples", selection=selected_atoms)
        if not per_atom:
            tmap = mts.mean_over_samples(tmap, sample_names=["atom"])
        return tmap

    def _get_cutoff_stats_dict(
        self,
        atomic_cutoffs: torch.Tensor,
        padding_mask: torch.Tensor,
        system_indices: torch.Tensor,
        sample_indices: torch.Tensor,
        selected_atoms_mask: Optional[torch.Tensor],
        per_atom: bool,
    ) -> Dict[str, torch.Tensor]:
        """Dict-based version of _get_cutoff_stats."""
        num_neighbors = padding_mask.sum(dim=-1).to(atomic_cutoffs.dtype)
        values = torch.stack([atomic_cutoffs, num_neighbors], dim=-1)  # [n_atoms, 2]

        if selected_atoms_mask is not None:
            values = values[selected_atoms_mask]
            system_indices = system_indices[selected_atoms_mask]
            sample_indices = sample_indices[selected_atoms_mask]

        if not per_atom:
            # Mean over atoms within each system
            n_systems = system_indices.max().item() + 1
            summed = torch.zeros(n_systems, 2, dtype=values.dtype, device=values.device)
            counts = torch.zeros(n_systems, dtype=torch.long, device=values.device)

            for i in range(n_systems):
                mask = system_indices == i
                if mask.any():
                    summed[i] = values[mask].sum(dim=0)
                    counts[i] = mask.sum()

            values = summed / counts.unsqueeze(1).clamp(min=1).float()
            system_indices = torch.arange(n_systems, device=values.device, dtype=torch.long)
            sample_indices = torch.zeros_like(system_indices)

        return {
            "values": values,
            "system_indices": system_indices,
            "atom_indices": sample_indices,
            "per_atom": per_atom,
        }

    def _get_output_features(
        self,
        node_features_list: List[torch.Tensor],
        edge_features_list: List[torch.Tensor],
        cutoff_factors: torch.Tensor,
        selected_atoms: Optional[Labels],
        sample_labels: Labels,
        requested_outputs: Dict[str, ModelOutput],
    ) -> Dict[str, TensorMap]:
        """
        Concatenate node and edge features from all layers into intermediate
        feature representations. Edge features are summed with cutoff weighting.

        :param node_features_list: List of node feature tensors from each GNN layer.
        :param edge_features_list: List of edge feature tensors from each GNN layer.
        :param cutoff_factors: Tensor of cutoff factors for edge distances
            [n_atoms, max_num_neighbors].
        :param selected_atoms: Optional Labels specifying a subset of atoms to include.
        :param sample_labels: Labels for all atoms in the batch [n_atoms, 2].
        :param requested_outputs: Dictionary of requested outputs.
        :return: Dictionary mapping "features" to a TensorMap of intermediate
            representations, either per-atom or summed over atoms.
        """
        features_dict: Dict[str, TensorMap] = {}
        node_features = torch.cat(node_features_list, dim=1)
        edge_features = torch.cat(edge_features_list, dim=2)
        edge_features = (edge_features * cutoff_factors[:, :, None]).sum(dim=1)
        features = torch.cat([node_features, edge_features], dim=1)

        feature_tmap = TensorMap(
            keys=self.single_label,
            blocks=[
                TensorBlock(
                    values=features,
                    samples=sample_labels,
                    components=[],
                    properties=Labels(
                        names=["feature"],
                        values=torch.arange(
                            features.shape[-1], device=features.device
                        ).reshape(-1, 1),
                        assume_unique=True,
                    ),
                )
            ],
        )
        if selected_atoms is not None:
            feature_tmap = mts.slice(
                feature_tmap,
                axis="samples",
                selection=selected_atoms,
            )
        if requested_outputs["features"].per_atom:
            features_dict["features"] = feature_tmap
        else:
            features_dict["features"] = sum_over_atoms(feature_tmap)
        return features_dict

    def _get_output_features_dict(
        self,
        node_features_list: List[torch.Tensor],
        edge_features_list: List[torch.Tensor],
        cutoff_factors: torch.Tensor,
        system_indices: torch.Tensor,
        sample_indices: torch.Tensor,
        selected_atoms_mask: Optional[torch.Tensor],
        per_atom: bool,
    ) -> Dict[str, torch.Tensor]:
        """Dict-based version of _get_output_features."""
        node_features = torch.cat(node_features_list, dim=1)
        edge_features = torch.cat(edge_features_list, dim=2)
        edge_features = (edge_features * cutoff_factors[:, :, None]).sum(dim=1)
        features = torch.cat([node_features, edge_features], dim=1)

        if selected_atoms_mask is not None:
            features = features[selected_atoms_mask]
            system_indices = system_indices[selected_atoms_mask]
            sample_indices = sample_indices[selected_atoms_mask]

        if not per_atom:
            # Sum over atoms
            n_systems = system_indices.max().item() + 1
            summed = torch.zeros(
                n_systems,
                features.shape[1],
                dtype=features.dtype,
                device=features.device,
            )
            for i in range(n_systems):
                mask = system_indices == i
                if mask.any():
                    summed[i] = features[mask].sum(dim=0)
            features = summed
            system_indices = torch.arange(n_systems, device=features.device, dtype=torch.long)
            sample_indices = torch.zeros_like(system_indices)

        return {
            "values": features,
            "system_indices": system_indices,
            "atom_indices": sample_indices,
            "per_atom": per_atom,
        }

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

    def _get_output_last_layer_features(
        self,
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        cutoff_factors: torch.Tensor,
        selected_atoms: Optional[Labels],
        sample_labels: Labels,
        requested_outputs: Dict[str, ModelOutput],
    ) -> Dict[str, TensorMap]:
        """
        Combine node and edge last layer features for requested last layer
        features output. Edge features are summed with cutoff weighting.

        :param node_last_layer_features_dict: Dictionary mapping output names to
            lists of node last layer features.
        :param edge_last_layer_features_dict: Dictionary mapping output names to
            lists of edge last layer features.
        :param cutoff_factors: Tensor of cutoff factors for edge distances
            [n_atoms, max_num_neighbors].
        :param selected_atoms: Optional Labels specifying a subset of atoms to include.
        :param sample_labels: Labels for all atoms in the batch [n_atoms, 2].
        :param requested_outputs: Dictionary of requested outputs.
        :return: Dictionary mapping requested last layer features output names
            to TensorMaps of last layer features, either per-atom or summed over atoms.
        """
        last_layer_features_dict: Dict[str, List[torch.Tensor]] = {}
        last_layer_features_outputs: Dict[str, TensorMap] = {}
        for output_name in node_last_layer_features_dict.keys():
            if not should_compute_last_layer_features(output_name, requested_outputs):
                continue
            if output_name not in last_layer_features_dict:
                last_layer_features_dict[output_name] = []
            for i in range(len(node_last_layer_features_dict[output_name])):
                node_last_layer_features = node_last_layer_features_dict[output_name][i]
                edge_last_layer_features = edge_last_layer_features_dict[output_name][i]
                edge_last_layer_features = (
                    edge_last_layer_features * cutoff_factors[:, :, None]
                ).sum(dim=1)
                last_layer_features_dict[output_name].append(node_last_layer_features)
                last_layer_features_dict[output_name].append(edge_last_layer_features)

        for output_name in requested_outputs:
            if not (
                output_name.startswith("mtt::aux::")
                and output_name.endswith("_last_layer_features")
            ):
                continue
            base_name = output_name.replace("mtt::aux::", "").replace(
                "_last_layer_features", ""
            )
            # the corresponding output could be base_name or mtt::base_name
            if f"mtt::{base_name}" in last_layer_features_dict:
                base_name = f"mtt::{base_name}"
            last_layer_features_values = torch.cat(
                last_layer_features_dict[base_name], dim=1
            )
            last_layer_feature_tmap = TensorMap(
                keys=self.single_label,
                blocks=[
                    TensorBlock(
                        values=last_layer_features_values,
                        samples=sample_labels,
                        components=[],
                        properties=Labels(
                            names=["feature"],
                            values=torch.arange(
                                last_layer_features_values.shape[-1],
                                device=last_layer_features_values.device,
                            ).reshape(-1, 1),
                            assume_unique=True,
                        ),
                    )
                ],
            )
            if selected_atoms is not None:
                last_layer_feature_tmap = mts.slice(
                    last_layer_feature_tmap,
                    axis="samples",
                    selection=selected_atoms,
                )
            last_layer_features_options = requested_outputs[output_name]
            if last_layer_features_options.per_atom:
                last_layer_features_outputs[output_name] = last_layer_feature_tmap
            else:
                last_layer_features_outputs[output_name] = sum_over_atoms(
                    last_layer_feature_tmap
                )
        return last_layer_features_outputs

    def _get_output_last_layer_features_dict(
        self,
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        cutoff_factors: torch.Tensor,
        system_indices: torch.Tensor,
        sample_indices: torch.Tensor,
        selected_atoms_mask: Optional[torch.Tensor],
        requested_outputs: Dict[str, ModelOutput],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """Dict-based version of _get_output_last_layer_features."""
        last_layer_features_dict: Dict[str, List[torch.Tensor]] = {}

        # Accumulate features
        for output_name in node_last_layer_features_dict.keys():
            if not should_compute_last_layer_features(output_name, requested_outputs):
                continue
            if output_name not in last_layer_features_dict:
                last_layer_features_dict[output_name] = []
            for i in range(len(node_last_layer_features_dict[output_name])):
                node_feats = node_last_layer_features_dict[output_name][i]
                edge_feats = edge_last_layer_features_dict[output_name][i]
                edge_feats = (edge_feats * cutoff_factors[:, :, None]).sum(dim=1)
                last_layer_features_dict[output_name].append(node_feats)
                last_layer_features_dict[output_name].append(edge_feats)

        outputs_dict = {}
        for output_name in requested_outputs:
            if not (
                output_name.startswith("mtt::aux::")
                and output_name.endswith("_last_layer_features")
            ):
                continue

            base_name = output_name.replace("mtt::aux::", "").replace(
                "_last_layer_features", ""
            )
            if f"mtt::{base_name}" in last_layer_features_dict:
                base_name = f"mtt::{base_name}"

            features = torch.cat(last_layer_features_dict[base_name], dim=1)

            if selected_atoms_mask is not None:
                features = features[selected_atoms_mask]
                sys_idx = system_indices[selected_atoms_mask]
                samp_idx = sample_indices[selected_atoms_mask]
            else:
                sys_idx = system_indices
                samp_idx = sample_indices

            per_atom = requested_outputs[output_name].per_atom
            if not per_atom:
                n_systems = sys_idx.max().item() + 1
                summed = torch.zeros(
                    n_systems, features.shape[1],
                    dtype=features.dtype, device=features.device
                )
                for i in range(n_systems):
                    mask = sys_idx == i
                    if mask.any():
                        summed[i] = features[mask].sum(dim=0)
                features = summed
                sys_idx = torch.arange(n_systems, device=features.device, dtype=torch.long)
                samp_idx = torch.zeros_like(sys_idx)

            outputs_dict[output_name] = {
                "values": features,
                "system_indices": sys_idx,
                "atom_indices": samp_idx,
                "per_atom": per_atom,
            }

        return outputs_dict

    def _calculate_atomic_predictions(
        self,
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        padding_mask: torch.Tensor,
        cutoff_factors: torch.Tensor,
        outputs: Dict[str, ModelOutput],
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

    def _get_output_atomic_predictions(
        self,
        systems: List[System],
        node_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]],
        edge_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]],
        edge_vectors: torch.Tensor,
        system_indices: torch.Tensor,
        sample_labels: Labels,
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        """
        Combine node and edge atomic predictions into final TensorMaps.
        Handles rank-2 Cartesian tensors by symmetrizing them.
        Returns per-atom or per-structure predictions based on output configuration.

        :param systems: List of `metatomic.torch.System` objects to process.
        :param node_atomic_predictions_dict: Dictionary mapping output names to
            lists of lists of node atomic prediction tensors (one list per GNN layer,
            one tensor per block).
        :param edge_atomic_predictions_dict: Dictionary mapping output names to
            lists of lists of edge atomic prediction tensors (one list per GNN layer,
            one tensor per block).
        :param edge_vectors: Tensor of edge vectors [n_atoms, max_num_neighbors, 3].
        :param system_indices: Tensor mapping each atom to its system index
            [n_atoms].
        :param sample_labels: Labels for all atoms in the batch [n_atoms, 2].
        :param outputs: Dictionary of requested outputs.
        :param selected_atoms: Optional Labels specifying a subset of atoms to include.
        :return: Dictionary mapping requested output names to TensorMaps of
            predictions, either per-atom or summed over atoms.
        """
        atomic_predictions_tmap_dict: Dict[str, TensorMap] = {}
        for output_name in self.target_names:
            if output_name in outputs:
                atomic_predictions_by_block = {
                    key: torch.zeros(
                        1, dtype=edge_vectors.dtype, device=edge_vectors.device
                    )
                    for key in self.output_shapes[output_name].keys()
                }

                node_atomic_predictions_by_block = node_atomic_predictions_dict[
                    output_name
                ]
                edge_atomic_predictions_by_block = edge_atomic_predictions_dict[
                    output_name
                ]
                for i in range(len(node_atomic_predictions_by_block)):
                    node_atomic_prediction_block = node_atomic_predictions_by_block[i]
                    edge_atomic_prediction_block = edge_atomic_predictions_by_block[i]
                    for j, key in enumerate(atomic_predictions_by_block):
                        node_atomic_predictions = node_atomic_prediction_block[j]
                        edge_atomic_predictions = edge_atomic_prediction_block[j]
                        atomic_predictions_by_block[key] = atomic_predictions_by_block[
                            key
                        ] + (node_atomic_predictions + edge_atomic_predictions)

                if output_name == "non_conservative_stress":  # TODO: variants
                    block_key = list(atomic_predictions_by_block.keys())[0]
                    output_shapes_values = list(
                        self.output_shapes[output_name].values()
                    )
                    num_properties = output_shapes_values[0][-1]
                    symmetrized = process_non_conservative_stress(
                        atomic_predictions_by_block[block_key],
                        systems,
                        system_indices,
                        num_properties,
                    )
                    atomic_predictions_by_block[block_key] = symmetrized

                blocks = [
                    TensorBlock(
                        values=atomic_predictions_by_block[key].reshape([-1] + shape),
                        samples=sample_labels,
                        components=components,
                        properties=properties,
                    )
                    for key, shape, components, properties in zip(
                        self.output_shapes[output_name].keys(),
                        self.output_shapes[output_name].values(),
                        self.component_labels[output_name],
                        self.property_labels[output_name],
                        strict=True,
                    )
                ]
                atomic_predictions_tmap_dict[output_name] = TensorMap(
                    keys=self.key_labels[output_name],
                    blocks=blocks,
                )
        # If selected atoms request is provided, we slice the atomic predictions
        # tensor maps to get the predictions for the selected atoms only.

        if selected_atoms is not None:
            for output_name, tmap in atomic_predictions_tmap_dict.items():
                atomic_predictions_tmap_dict[output_name] = mts.slice(
                    tmap, axis="samples", selection=selected_atoms
                )

        # If per-atom predictions are requested, we return the atomic predictions
        # tensor maps. Otherwise, we sum the atomic predictions over the atoms
        # to get the final per-structure predictions for each requested output.

        for output_name, atomic_property in atomic_predictions_tmap_dict.items():
            if outputs[output_name].per_atom:
                atomic_predictions_tmap_dict[output_name] = atomic_property
            else:
                atomic_predictions_tmap_dict[output_name] = sum_over_atoms(
                    atomic_property
                )

        return atomic_predictions_tmap_dict

    def _get_output_atomic_predictions_dict(
        self,
        node_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]],
        edge_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]],
        edge_vectors: torch.Tensor,
        system_indices: torch.Tensor,
        sample_indices: torch.Tensor,
        outputs: Dict[str, ModelOutput],
        selected_atoms_mask: Optional[torch.Tensor] = None,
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
        from metatrain.utils.sum_over_atoms import sum_over_atoms_tensor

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
            if output_name == "non_conservative_stress":
                # TODO: Implement process_non_conservative_stress for dict format
                pass

            # Apply selected atoms mask if provided
            if selected_atoms_mask is not None:
                combined_predictions = combined_predictions[selected_atoms_mask]
                filtered_system_indices = system_indices[selected_atoms_mask]
                filtered_atom_indices = sample_indices[selected_atoms_mask]
            else:
                filtered_system_indices = system_indices
                filtered_atom_indices = sample_indices

            # Check if per-atom or per-system output
            per_atom = outputs[output_name].per_atom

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

        finetune_config = model_state_dict.pop("finetune_config", {})
        if finetune_config:
            # Apply the finetuning strategy
            model = apply_finetuning_strategy(model, finetune_config)
        state_dict_iter = iter(model_state_dict.values())
        next(state_dict_iter)  # skip the species_to_species_index
        dtype = next(state_dict_iter).dtype
        model.to(dtype).load_state_dict(model_state_dict)
        model.additive_models[0].sync_tensor_maps()
        model.scaler.sync_tensor_maps()

        # Loading the metadata from the checkpoint
        model.metadata = merge_metadata(model.metadata, checkpoint.get("metadata"))

        return model

    def export(self, metadata: Optional[ModelMetadata] = None) -> AtomisticModel:
        dtype = next(self.parameters()).dtype
        if dtype not in self.__supported_dtypes__:
            raise ValueError(f"unsupported dtype {dtype} for PET")

        # Make sure the model is all in the same dtype
        # For example, after training, the additive models could still be in
        # float64
        self.to(dtype)

        # Additionally, the composition model contains some `TensorMap`s that cannot
        # be registered correctly with Pytorch. This function moves them:
        self.additive_models[0].weights_to(torch.device("cpu"), torch.float64)

        interaction_ranges = [self.num_gnn_layers * self.cutoff]
        for additive_model in self.additive_models:
            if hasattr(additive_model, "cutoff_radius"):
                interaction_ranges.append(additive_model.cutoff_radius)
        interaction_range = max(interaction_ranges)

        capabilities = ModelCapabilities(
            outputs=self.outputs,
            atomic_types=self.atomic_types,
            interaction_range=interaction_range,
            length_unit=self.dataset_info.length_unit,
            supported_devices=self.__supported_devices__,
            dtype=dtype_to_str(dtype),
        )

        metadata = merge_metadata(self.metadata, metadata)

        return AtomisticModel(self.eval(), metadata, capabilities)

    def _train_dataset_info(self, dataset_info: DatasetInfo) -> DatasetInfo:
        """Converts the original dataset info to one corresponding to what PET
        will see during training, which depends on transforms applied to the
        targets during data loading.

        :param dataset_info: Original dataset info describing the targets as
            they are in the raw data.
        :return: Modified dataset info describing the targets as they will be
            seen by PET during training.
        """
        return densify_atomic_basis_dataset_info(dataset_info)

    def _add_output(self, target_name: str, target_info: TargetInfo) -> None:
        """
        Register a new output target by creating corresponding heads and last layers.
        Sets up node/edge heads and linear layers for all readout layers.

        :param target_name: Name of the target to add.
        :param target_info: TargetInfo object containing details about the target.
        """
        # one output shape for each tensor block, grouped by target (i.e. tensormap)
        self.output_shapes[target_name] = {}
        for key, block in target_info.layout.items():
            dict_key = target_name
            for n, k in zip(key.names, key.values, strict=True):
                dict_key += f"_{n}_{int(k)}"
            self.output_shapes[target_name][dict_key] = [
                len(comp.values) for comp in block.components
            ] + [len(block.properties.values)]

        self.outputs[target_name] = ModelOutput(
            quantity=target_info.quantity,
            unit=target_info.unit,
            per_atom=True,
            description=target_info.description,
        )

        self.node_heads[target_name] = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Linear(self.d_node, self.d_head),
                    torch.nn.SiLU(),
                    torch.nn.Linear(self.d_head, self.d_head),
                    torch.nn.SiLU(),
                )
                for _ in range(self.num_readout_layers)
            ]
        )

        self.edge_heads[target_name] = torch.nn.ModuleList(
            [
                torch.nn.Sequential(
                    torch.nn.Linear(self.d_pet, self.d_head),
                    torch.nn.SiLU(),
                    torch.nn.Linear(self.d_head, self.d_head),
                    torch.nn.SiLU(),
                )
                for _ in range(self.num_readout_layers)
            ]
        )

        self.node_last_layers[target_name] = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        key: torch.nn.Linear(
                            self.d_head,
                            prod(shape),
                            bias=True,
                        )
                        for key, shape in self.output_shapes[target_name].items()
                    }
                )
                for _ in range(self.num_readout_layers)
            ]
        )

        self.edge_last_layers[target_name] = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict(
                    {
                        key: torch.nn.Linear(
                            self.d_head,
                            prod(shape),
                            bias=True,
                        )
                        for key, shape in self.output_shapes[target_name].items()
                    }
                )
                for _ in range(self.num_readout_layers)
            ]
        )

        # Register last-layer parameters, in the same order as they are returned as
        # last-layer features in the model
        self.last_layer_parameter_names[target_name] = []
        for layer_index in range(self.num_readout_layers):
            for key in self.output_shapes[target_name].keys():
                self.last_layer_parameter_names[target_name].append(
                    f"node_last_layers.{target_name}.{layer_index}.{key}.weight"
                )
                self.last_layer_parameter_names[target_name].append(
                    f"edge_last_layers.{target_name}.{layer_index}.{key}.weight"
                )

        ll_features_name = get_last_layer_features_name(target_name)
        self.outputs[ll_features_name] = ModelOutput(
            per_atom=True, description=f"last layer features for {target_name}"
        )
        self.key_labels[target_name] = target_info.layout.keys
        self.component_labels[target_name] = [
            block.components for block in target_info.layout.blocks()
        ]
        self.property_labels[target_name] = [
            block.properties for block in target_info.layout.blocks()
        ]

    def _move_labels_to_device(self, device: torch.device) -> None:
        self.single_label = self.single_label.to(device)
        self.key_labels = {
            output_name: label.to(device)
            for output_name, label in self.key_labels.items()
        }
        self.component_labels = {
            output_name: [
                [labels.to(device) for labels in components_block]
                for components_block in components_tmap
            ]
            for output_name, components_tmap in self.component_labels.items()
        }
        self.property_labels = {
            output_name: [labels.to(device) for labels in properties_tmap]
            for output_name, properties_tmap in self.property_labels.items()
        }

    @classmethod
    def upgrade_checkpoint(cls, checkpoint: Dict) -> Dict:
        for v in range(1, cls.__checkpoint_version__):
            if checkpoint["model_ckpt_version"] == v:
                update = getattr(checkpoints, f"model_update_v{v}_v{v + 1}")
                update(checkpoint)
                checkpoint["model_ckpt_version"] = v + 1

        if checkpoint["model_ckpt_version"] != cls.__checkpoint_version__:
            raise RuntimeError(
                f"Unable to upgrade the checkpoint: the checkpoint is using model "
                f"version {checkpoint['model_ckpt_version']}, while the current model "
                f"version is {cls.__checkpoint_version__}."
            )

        return checkpoint

    def get_checkpoint(self) -> Dict:
        model_state_dict = self.state_dict()
        model_state_dict["finetune_config"] = self.finetune_config
        checkpoint = {
            "architecture_name": "pet",
            "model_ckpt_version": self.__checkpoint_version__,
            "metadata": self.metadata,
            "model_data": {
                "model_hypers": self.hypers,
                "dataset_info": self.dataset_info,
            },
            "epoch": None,
            "model_state_dict": model_state_dict,
        }
        return checkpoint


def process_non_conservative_stress(
    tensor: torch.Tensor,
    systems: List[System],
    system_indices: torch.Tensor,
    num_properties: int,
) -> torch.Tensor:
    """
    Symmetrizes and normalizes by the volume rank-2 Cartesian tensors that are meant
    to predict the non-conservative stress.

    :param tensor: Tensor of shape [n_atoms, 9 * num_properties].
    :param systems: List of `metatomic.torch.System` objects to process.
    :param system_indices: Tensor mapping each atom to its system index [n_atoms].
    :param num_properties: Number of properties in the tensor (e.g., 6 for stress).
    :return: Symmetrized tensor of shape [n_atoms, 3, 3, num_properties], divided by the
        cell volume.
    """
    # Reshape to 3x3 matrix per atom
    tensor_as_three_by_three = tensor.reshape(-1, 3, 3, num_properties)

    # Normalize by cell volume
    volumes = torch.stack([torch.abs(torch.det(system.cell)) for system in systems])
    # Zero volume can happen due to metatomic's convention of zero cell
    # vectors for non-periodic directions. The actual volume is +inf
    volumes[volumes == 0.0] = torch.inf
    volumes_by_atom = volumes[system_indices].unsqueeze(1).unsqueeze(2).unsqueeze(3)
    tensor_as_three_by_three = tensor_as_three_by_three / volumes_by_atom

    # Symmetrize
    tensor_as_three_by_three = (
        tensor_as_three_by_three + tensor_as_three_by_three.transpose(1, 2)
    ) / 2.0

    return tensor_as_three_by_three


def get_last_layer_features_name(target_name: str) -> str:
    """
    Get the auxiliary output name for last layer features of a target.

    :param target_name: Name of the target.
    :return: Name of the corresponding last layer features output.
    """
    base_name = target_name.replace("mtt::", "")
    return f"mtt::aux::{base_name}_last_layer_features"


def should_compute_last_layer_features(
    output_name: str, requested_outputs: Dict[str, ModelOutput]
) -> bool:
    """
    Check if last layer features should be computed for an output.

    :param output_name: Name of the output to check.
    :param requested_outputs: Dictionary of requested outputs.
    :return: True if last layer features should be computed, False otherwise.
    """
    if output_name in requested_outputs:
        return True
    ll_features_name = get_last_layer_features_name(
        output_name.replace("mtt::aux::", "")
    )
    return ll_features_name in requested_outputs
