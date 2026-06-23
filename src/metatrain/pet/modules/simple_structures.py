"""
Simple data structures for PET model.

Replaces metatomic.System with pure PyTorch tensors and simple Python dataclasses.
This simplification removes the metatensor dependency while preserving all
necessary functionality for the PET model.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch


@dataclass
class SimpleSystem:
    """
    A simplified representation of an atomic system using pure PyTorch tensors.

    This replaces metatomic.System with a simpler structure that's easier to
    debug and doesn't require metatensor dependencies.

    Attributes:
        positions: Atomic positions, shape [n_atoms, 3], in Angstroms
        types: Atomic types (atomic numbers), shape [n_atoms], dtype long
        cell: Unit cell vectors, shape [3, 3], in Angstroms
        pbc: Periodic boundary conditions, shape [3], dtype bool
        neighbor_pairs: Neighbor list as pairs, shape [n_pairs, 2], indices (center, neighbor)
        neighbor_shifts: Cell shift vectors for neighbors, shape [n_pairs, 3]
        neighbor_distances: Distances to neighbors, shape [n_pairs], optional
        energy: Total energy (if available), scalar or shape [1]
        forces: Atomic forces (if available), shape [n_atoms, 3]
        stress: Stress tensor (if available), shape [3, 3] or [6] (Voigt)
        metadata: Optional dict for additional properties
    """

    positions: torch.Tensor
    types: torch.Tensor
    cell: torch.Tensor
    pbc: torch.Tensor
    neighbor_pairs: Optional[torch.Tensor] = None
    neighbor_shifts: Optional[torch.Tensor] = None
    neighbor_distances: Optional[torch.Tensor] = None
    energy: Optional[torch.Tensor] = None
    forces: Optional[torch.Tensor] = None
    stress: Optional[torch.Tensor] = None
    metadata: Optional[Dict] = None

    def __post_init__(self):
        """Validate tensor shapes and types."""
        n_atoms = self.positions.shape[0]

        # Validate positions
        assert self.positions.shape == (n_atoms, 3), \
            f"positions must have shape [n_atoms, 3], got {self.positions.shape}"

        # Validate types
        assert self.types.shape == (n_atoms,), \
            f"types must have shape [n_atoms], got {self.types.shape}"
        assert self.types.dtype in [torch.int32, torch.int64, torch.long], \
            f"types must be integer dtype, got {self.types.dtype}"

        # Validate cell
        assert self.cell.shape == (3, 3), \
            f"cell must have shape [3, 3], got {self.cell.shape}"

        # Validate pbc
        assert self.pbc.shape == (3,), \
            f"pbc must have shape [3], got {self.pbc.shape}"

        # Validate neighbor lists if provided
        if self.neighbor_pairs is not None:
            n_pairs = self.neighbor_pairs.shape[0]
            assert self.neighbor_pairs.shape == (n_pairs, 2), \
                f"neighbor_pairs must have shape [n_pairs, 2], got {self.neighbor_pairs.shape}"

            if self.neighbor_shifts is not None:
                assert self.neighbor_shifts.shape == (n_pairs, 3), \
                    f"neighbor_shifts must match neighbor_pairs"

            if self.neighbor_distances is not None:
                assert self.neighbor_distances.shape == (n_pairs,), \
                    f"neighbor_distances must match neighbor_pairs"

    def to(self, device: torch.device) -> "SimpleSystem":
        """Move all tensors to the specified device."""
        return SimpleSystem(
            positions=self.positions.to(device),
            types=self.types.to(device),
            cell=self.cell.to(device),
            pbc=self.pbc.to(device),
            neighbor_pairs=self.neighbor_pairs.to(device) if self.neighbor_pairs is not None else None,
            neighbor_shifts=self.neighbor_shifts.to(device) if self.neighbor_shifts is not None else None,
            neighbor_distances=self.neighbor_distances.to(device) if self.neighbor_distances is not None else None,
            energy=self.energy.to(device) if self.energy is not None else None,
            forces=self.forces.to(device) if self.forces is not None else None,
            stress=self.stress.to(device) if self.stress is not None else None,
            metadata=self.metadata,
        )

    def __len__(self) -> int:
        """Return number of atoms in the system."""
        return self.positions.shape[0]


def prepare_batch(
    systems: List[Union[SimpleSystem, Dict[str, torch.Tensor]]],
    cutoff: float,
    cutoff_width: float,
    cutoff_function: str = "ShiftedCosine",
    species_to_species_index: Optional[torch.Tensor] = None,
    all_species_list: Optional[List[int]] = None,
    num_neighbors_adaptive: Optional[float] = None,
    adaptive_cutoff_method: str = "solver",
) -> Dict[str, torch.Tensor]:
    """
    Prepare a batch of systems for PET model forward pass.

    This function concatenates multiple systems into a single batch with proper
    indexing and neighbor lists. It replaces the complex systems_to_batch() function
    that returned 11 separate values.

    Args:
        systems: List of SimpleSystem objects or dicts containing atomic data
        cutoff: Cutoff distance for neighbor lists
        cutoff_width: Width for cutoff smoothing function
        cutoff_function: Type of cutoff function ("ShiftedCosine" or "Bump")
        species_to_species_index: Mapping from atomic numbers to species indices
        all_species_list: List of all atomic species in the dataset
        num_neighbors_adaptive: If set, use adaptive cutoff to select ~N neighbors
        adaptive_cutoff_method: Method for adaptive cutoff ("solver" or "grid")

    Returns:
        Dictionary containing:
            - positions: [n_total_atoms, 3] - All atomic positions
            - species: [n_total_atoms] - Species indices for each atom
            - cells: [batch_size, 3, 3] - Unit cells for each system
            - centers: [n_total_edges] - Source atom indices for each edge
            - neighbors: [n_total_edges] - Target atom indices for each edge
            - cell_shifts: [n_total_edges, 3] - Cell shift vectors for each edge
            - system_indices: [n_total_atoms] - Which system each atom belongs to
            - edge_mask: [n_total_edges] - Cutoff mask for each edge
            - batch_size: int - Number of systems in batch
            - n_atoms_per_system: [batch_size] - Number of atoms in each system
            - n_edges_per_system: [batch_size] - Number of edges in each system
    """

    if len(systems) == 0:
        raise ValueError("Cannot prepare batch from empty systems list")

    # Convert dicts to SimpleSystem if needed
    simple_systems = []
    for sys in systems:
        if isinstance(sys, dict):
            simple_systems.append(SimpleSystem(**sys))
        else:
            simple_systems.append(sys)

    device = simple_systems[0].positions.device
    batch_size = len(simple_systems)

    # Collect data from all systems
    positions_list: List[torch.Tensor] = []
    types_list: List[torch.Tensor] = []
    cells_list: List[torch.Tensor] = []
    neighbor_pairs_list: List[torch.Tensor] = []
    neighbor_shifts_list: List[torch.Tensor] = []
    n_atoms_per_system: List[int] = []
    n_edges_per_system: List[int] = []

    atom_offset = 0
    for sys in simple_systems:
        n_atoms = len(sys)
        n_atoms_per_system.append(n_atoms)

        positions_list.append(sys.positions)
        types_list.append(sys.types)
        cells_list.append(sys.cell)

        # Neighbor lists
        if sys.neighbor_pairs is not None:
            # Offset indices to account for concatenated systems
            pairs = sys.neighbor_pairs + atom_offset
            neighbor_pairs_list.append(pairs)
            neighbor_shifts_list.append(sys.neighbor_shifts)
            n_edges_per_system.append(pairs.shape[0])
        else:
            # Need to compute neighbor lists if not provided
            # This will be implemented based on the existing neighbor list code
            raise NotImplementedError(
                "Neighbor list computation not yet implemented in simplified version. "
                "Please provide systems with neighbor_pairs already computed."
            )

        atom_offset += n_atoms

    # Concatenate all data
    positions = torch.cat(positions_list, dim=0)
    types = torch.cat(types_list, dim=0)
    cells = torch.stack(cells_list, dim=0)

    if len(neighbor_pairs_list) > 0:
        neighbor_pairs = torch.cat(neighbor_pairs_list, dim=0)
        neighbor_shifts = torch.cat(neighbor_shifts_list, dim=0)
    else:
        neighbor_pairs = torch.empty((0, 2), dtype=torch.long, device=device)
        neighbor_shifts = torch.empty((0, 3), dtype=positions.dtype, device=device)

    centers = neighbor_pairs[:, 0]
    neighbors = neighbor_pairs[:, 1]

    # Create system indices (which system each atom belongs to)
    system_indices = torch.repeat_interleave(
        torch.arange(batch_size, device=device),
        torch.tensor(n_atoms_per_system, device=device),
    )

    # Map atomic numbers to species indices if mapping provided
    if species_to_species_index is not None:
        species = species_to_species_index[types]
    else:
        # Use types directly as species indices
        species = types

    # Compute distances and cutoff masks
    edge_vectors = positions[neighbors] - positions[centers]

    # Apply cell shifts for periodic boundaries
    # Get the cell for each edge's center atom
    center_system_idx = system_indices[centers]
    edge_cells = cells[center_system_idx]

    # Apply shifts: shift_vector = cell_shift @ cell_matrix
    shift_vectors = torch.bmm(
        neighbor_shifts.unsqueeze(1).float(),
        edge_cells
    ).squeeze(1)
    edge_vectors = edge_vectors + shift_vectors

    distances = torch.norm(edge_vectors, dim=1)

    # Compute cutoff mask
    if cutoff_function == "ShiftedCosine":
        # Cosine cutoff: 0.5 * (1 + cos(π * (r - cutoff + cutoff_width) / cutoff_width))
        cutoff_start = cutoff - cutoff_width
        mask_region = (distances >= cutoff_start) & (distances < cutoff)
        edge_mask = torch.ones_like(distances)
        edge_mask[distances >= cutoff] = 0.0
        edge_mask[mask_region] = 0.5 * (
            1.0 + torch.cos(
                torch.pi * (distances[mask_region] - cutoff_start) / cutoff_width
            )
        )
    elif cutoff_function == "Bump":
        # Bump function cutoff
        u = (distances - cutoff) / cutoff_width
        edge_mask = torch.ones_like(distances)
        mask_region = (u > -1) & (u < 0)
        edge_mask[distances >= cutoff] = 0.0
        edge_mask[mask_region] = torch.exp(1.0 - 1.0 / (1.0 - u[mask_region] ** 2))
    else:
        raise ValueError(f"Unknown cutoff function: {cutoff_function}")

    # TODO: Implement adaptive cutoff if num_neighbors_adaptive is set
    if num_neighbors_adaptive is not None:
        raise NotImplementedError(
            "Adaptive cutoff not yet implemented in simplified version"
        )

    return {
        "positions": positions,
        "species": species,
        "cells": cells,
        "centers": centers,
        "neighbors": neighbors,
        "cell_shifts": neighbor_shifts,
        "system_indices": system_indices,
        "edge_mask": edge_mask,
        "edge_vectors": edge_vectors,
        "distances": distances,
        "batch_size": batch_size,
        "n_atoms_per_system": torch.tensor(n_atoms_per_system, device=device),
        "n_edges_per_system": torch.tensor(n_edges_per_system, device=device),
    }
