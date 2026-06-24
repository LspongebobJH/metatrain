"""
PET (Positionally Equivariant Transformer) Model - Standalone Pure PyTorch Version

This is a minimal standalone implementation that removes all dependencies on:
- metatensor (no TensorMap, Labels, TensorBlock)
- metatomic (no System, AtomisticModel)
- metatrain framework (no base classes)

Uses only:
- torch.Tensor
- Simple Python dicts
- Pure PyTorch nn.Module
"""

import logging
import warnings
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from .minimal_utils import DatasetInfo, TargetInfo, sum_over_atoms_tensor
from .documentation import ModelHypers

logger = logging.getLogger(__name__)


class PET(nn.Module):
    """
    PET: Positionally Equivariant Transformer for molecular property prediction.

    This is a standalone pure PyTorch implementation for DDP training.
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
            dataset_info: Optional dataset metadata
        """
        super().__init__()

        # Parse hypers
        if isinstance(hypers, dict):
            self.hypers = ModelHypers(**hypers)
        elif isinstance(hypers, ModelHypers):
            self.hypers = hypers
        else:
            raise TypeError(f"hypers must be dict or ModelHypers, got {type(hypers)}")

        # Store commonly used hyperparameters
        self.cutoff_radius = self.hypers.cutoff_radius
        self.num_gnn_layers = self.hypers.num_gnn_layers
        self.num_channels = self.hypers.num_channels
        self.max_radial = self.hypers.max_radial
        self.max_angular = self.hypers.max_angular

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

        logger.info(f"Initializing PET with {self.num_elements} atomic species")
        logger.info(f"Cutoff: {self.cutoff_radius} Å, GNN layers: {self.num_gnn_layers}")

        # TODO: Initialize actual PET architecture here
        # For now, this is a stub that needs to be filled in
        # You'll need to add:
        # 1. Element embeddings
        # 2. CartesianTransformer layers
        # 3. Output heads for energy/forces/stress

        # Placeholder: simple linear layers for testing
        self.element_embedding = nn.Embedding(self.num_elements, self.num_channels)
        self.output_head = nn.Linear(self.num_channels, 1)

        warnings.warn(
            "This is a minimal PET stub. Full architecture initialization "
            "needs to be implemented."
        )

    def forward_dict(
        self,
        batch: Dict[str, torch.Tensor],
        output_list: Optional[List[str]] = None,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Forward pass returning simple dicts.

        Args:
            batch: Batch dict from prepare_batch_full() with keys:
                - element_indices_nodes: [n_atoms] atom types
                - element_indices_neighbors: [n_edges] neighbor types
                - edge_vectors: [n_edges, 3] edge vectors
                - edge_distances: [n_edges] distances
                - padding_mask: [n_edges] validity mask
                - system_indices: [n_atoms] system assignment
                - sample_indices: [n_systems] system IDs
                - reverse_neighbor_index: [n_edges] reverse edges
                - cutoff_factors: [n_edges] cutoff weights

            output_list: List of requested outputs (e.g., ["energy", "forces"])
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

        # Unpack batch
        element_indices_nodes = batch["element_indices_nodes"]
        system_indices = batch["system_indices"]
        sample_indices = batch.get("sample_indices", torch.arange(len(torch.unique(system_indices))))

        n_atoms = element_indices_nodes.shape[0]
        n_systems = len(sample_indices)

        # TODO: Implement actual PET forward pass
        # This is a minimal stub that needs full implementation

        # Placeholder: simple embedding sum
        atom_embeddings = self.element_embedding(element_indices_nodes)  # [n_atoms, channels]
        atom_energies = self.output_head(atom_embeddings)  # [n_atoms, 1]

        result = {}

        # Energy output
        if "energy" in output_list:
            # Sum atom energies to get system energies
            system_energies = sum_over_atoms_tensor(
                atom_energies,
                system_indices,
                n_systems
            )  # [n_systems, 1]

            result["energy"] = {
                "values": system_energies,
                "samples": sample_indices,
            }

        # Forces output
        if "forces" in output_list:
            # Forces = -grad(energy, positions)
            # For now, return zeros as placeholder
            forces = torch.zeros(n_atoms, 3, dtype=atom_energies.dtype, device=atom_energies.device)

            result["forces"] = {
                "values": forces,
                "samples": torch.arange(n_atoms, device=forces.device),
            }

        # Stress output
        if "stress" in output_list:
            # Stress tensor for each system
            # For now, return zeros as placeholder
            stress = torch.zeros(n_systems, 3, 3, dtype=atom_energies.dtype, device=atom_energies.device)

            result["stress"] = {
                "values": stress.view(n_systems, 9),  # Flatten to [n_systems, 9]
                "samples": sample_indices,
            }

        return result

    def requested_neighbor_lists(self):
        """Return requested neighbor list options (for compatibility)."""
        # Return empty list since we handle neighbor lists in prepare_batch_full
        return []


# Alias for backward compatibility
__all__ = ["PET"]
