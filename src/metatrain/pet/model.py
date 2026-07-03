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
from torch_scatter import scatter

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
            
        self.hypers = hypers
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
        
        self.node_embedder = torch.nn.Embedding(num_atomic_species, self.d_node)
        self.edge_embedder = torch.nn.Embedding(num_atomic_species, self.d_pet)

        self.node_heads = torch.nn.ModuleDict()
        self.edge_heads = torch.nn.ModuleDict()
        self.node_last_layers = torch.nn.ModuleDict()
        self.edge_last_layers = torch.nn.ModuleDict()

        # Simplified outputs
        # Conservative mode: energy (per-system), forces (per-atom), stress (per-system)
        # Non-conservative mode: non_conservative_forces (per-atom), non_conservative_stress (per-system)
        self.target_names = ['energy', 'non_conservative_forces', 'non_conservative_stress']
        for target_name in self.target_names:
            self._add_output(target_name)

        logger.info("PET model initialized successfully")
        logger.info(f"  GNN layers: {self.num_gnn_layers}")
        logger.info(f"  Targets: {self.target_names}")

    def forward(
        self,
        batch_dict: Dict[str, torch.Tensor],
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
        atom_indices = batch_dict["atom_indices"]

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
                )
            )
            atomic_predictions_dict = self._get_output_atomic_predictions_dict(
                node_atomic_predictions_dict,
                edge_atomic_predictions_dict,
                system_indices,
            )

            atomic_predictions_dict['non_conservative_stress'] = process_non_conservative_stress(
                atomic_predictions_dict['non_conservative_stress'],
                batch_dict['cells'],
            )
        return atomic_predictions_dict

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

        input_node_embeddings = self.node_embedder(inputs["element_indices_nodes"])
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
        for output_name in self.target_names:
            node_head = self.node_heads[output_name]
            node_last_layer_features_dict[output_name] = node_head(node_features_list[0])
            edge_head = self.edge_heads[output_name]
            edge_last_layer_features_dict[output_name] = edge_head(edge_features_list[0])

        return node_last_layer_features_dict, edge_last_layer_features_dict

    def _calculate_atomic_predictions(
        self,
        node_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        edge_last_layer_features_dict: Dict[str, List[torch.Tensor]],
        padding_mask: torch.Tensor,
        cutoff_factors: torch.Tensor,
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

        for output_name in self.target_names:
            node_last_layer = self.node_last_layers[output_name]
            node_atomic_predictions_dict[output_name] = torch.jit.annotate(
                List[List[torch.Tensor]], []
            )
            node_last_layer_features = node_last_layer_features_dict[output_name]
            node_atomic_predictions_dict[output_name] = node_last_layer(node_last_layer_features)

            edge_last_layer = self.edge_last_layers[output_name]
            edge_atomic_predictions_dict[output_name] = torch.jit.annotate(
                List[List[torch.Tensor]], []
            )
            edge_last_layer_features = edge_last_layer_features_dict[output_name]
            edge_last_layer_features = edge_last_layer(edge_last_layer_features)
            expanded_padding_mask = padding_mask[..., None].repeat(
                            1, 1, edge_last_layer_features.shape[2]
                        )
            edge_last_layer_features = torch.where(
                ~expanded_padding_mask, 0.0, edge_last_layer_features
            )
            edge_last_layer_features = (edge_last_layer_features * cutoff_factors[:, :, None]).sum(dim=1)
            edge_atomic_predictions_dict[output_name] = edge_last_layer_features

        return node_atomic_predictions_dict, edge_atomic_predictions_dict

    def _get_output_atomic_predictions_dict(
        self,
        node_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]],
        edge_atomic_predictions_dict: Dict[str, List[List[torch.Tensor]]],
        system_indices: torch.Tensor,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        
        atomic_predictions_dict_output: Dict[str, Dict[str, torch.Tensor]] = {}

        for output_name in self.target_names:
            node_pred = node_atomic_predictions_dict[output_name]
            edge_pred = edge_atomic_predictions_dict[output_name]

            # Sum over all layers
            # jiahang (NOTE): compared to original metatrain implemetations, 
            # we don't postprocess non_conservative_stress here, but 
            # leave postprocessing of both non_conservative_forces and ..._stress to 
            # the output boundary
            pred = node_pred + edge_pred
            if "energy" in output_name or "stress" in output_name:
                pred = scatter(pred, system_indices, 0)
            atomic_predictions_dict_output[output_name] = pred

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
    cells: torch.Tensor,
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
    # tensor_as_three_by_three = tensor.reshape(-1, 3, 3)

    # Normalize by cell volume from batch_dict
    # cell shape: [n_systems, 3, 3]
    volumes = torch.abs(torch.det(cells))  # [n_systems]
    # Zero volume can happen due to convention of zero cell
    # vectors for non-periodic directions. The actual volume is +inf
    volumes[volumes == 0.0] = torch.inf
    tensor = tensor / volumes.reshape(-1, 1)

    # Symmetrize
    tensor_as_three_by_three = tensor.reshape(-1, 3, 3)
    tensor_as_three_by_three = (
        tensor_as_three_by_three + tensor_as_three_by_three.transpose(1, 2)
    ) / 2.0

    return tensor_as_three_by_three


