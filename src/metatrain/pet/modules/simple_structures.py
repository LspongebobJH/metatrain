"""
Simple data structures for PET model.

Replaces metatomic.System with pure PyTorch tensors and simple Python dataclasses.
This simplification removes the metatensor dependency while preserving all
necessary functionality for the PET model.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import torch

# Import the needed functions from other PET modules
from .adaptive_cutoff import get_adaptive_cutoffs_grid, get_adaptive_cutoffs_solver
from .nef import (
    compute_reversed_neighbor_list,
    edge_array_to_nef,
    get_corresponding_edges,
    get_nef_indices,
)
from .utilities import cutoff_func_bump, cutoff_func_cosine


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


def dict_to_simple_system(d: Dict[str, torch.Tensor]) -> SimpleSystem:
    """Convert a dictionary to a SimpleSystem object."""
    return SimpleSystem(
        positions=d["positions"],
        types=d["types"],
        cell=d["cell"],
        pbc=d.get("pbc", torch.tensor([True, True, True])),
        neighbor_pairs=d.get("neighbor_pairs"),
        neighbor_shifts=d.get("neighbor_shifts"),
        neighbor_distances=d.get("neighbor_distances"),
        energy=d.get("energy"),
        forces=d.get("forces"),
        stress=d.get("stress"),
        metadata=d.get("metadata"),
    )


def prepare_batch_full(
    systems: Union[List[SimpleSystem], List[Dict[str, torch.Tensor]]],
    cutoff: float,
    cutoff_width: float,
    cutoff_function: str = "ShiftedCosine",
    num_neighbors_adaptive: Optional[float] = None,
    adaptive_cutoff_width: Optional[float] = None,
    adaptive_cutoff_method: str = "solver",
    all_species: Optional[List[int]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Complete implementation matching systems_to_batch() from structures.py.

    This function replicates ALL the logic from the original systems_to_batch():
    - Concatenates multiple systems into a single batch
    - Computes NEF (Node Edge Feature) layout for efficient message passing
    - Applies adaptive cutoff if requested (with symmetrized pair cutoffs)
    - Filters edges based on adaptive cutoff
    - Computes all necessary indices and masks for PET model

    NEF Format Explanation:
    -----------------------
    NEF (Node Edge Feature) format converts edge arrays from shape [n_edges, ...]
    to shape [n_atoms, max_neighbors, ...]. This allows efficient vectorized
    operations over all neighbors of each atom simultaneously. Atoms with fewer
    neighbors than max_neighbors have their extra slots padded (masked by nef_mask).

    Args:
        systems: List of SimpleSystem objects or dicts with keys:
            - positions: [n_atoms, 3]
            - types: [n_atoms] atomic numbers
            - cell: [3, 3]
            - neighbor_pairs: [n_edges, 2] (center, neighbor indices)
            - neighbor_shifts: [n_edges, 3] (cell shift vectors)
        cutoff: Maximum cutoff distance (Angstroms)
        cutoff_width: Width of the cutoff smoothing region (Angstroms)
        cutoff_function: "cosine" or "bump" (case insensitive)
        num_neighbors_adaptive: If not None, use adaptive cutoff to target this
            average number of neighbors per atom
        adaptive_cutoff_width: Width parameter for adaptive cutoff Gaussian weighting
            (only used with method="grid"; if None, auto-computed from slope)
        adaptive_cutoff_method: "solver" (Newton-bisection) or "grid" (probe grid)
        all_species: List of all atomic numbers in dataset (for species indexing).
            If None, auto-detected from the batch (may cause issues with unseen species).

    Returns:
        Dict[str, torch.Tensor] with keys:

        Core outputs (matching systems_to_batch() tuple order):
        -------------------------------------------------------
        - element_indices_nodes: [n_atoms] Species mapped to consecutive indices 0, 1, 2, ...
        - element_indices_neighbors: [n_atoms, max_neighbors] Neighbor species in NEF format
        - edge_vectors: [n_atoms, max_neighbors, 3] Displacement vectors in NEF format
        - edge_distances: [n_atoms, max_neighbors] Distances in NEF format
        - nef_mask: [n_atoms, max_neighbors] Boolean mask (True = real neighbor, False = padding)
        - reverse_neighbor_index: [n_atoms * max_neighbors] Flat indices for j->i lookup
            given i->j. For message passing: edges_ji = edges_ij.view(-1, ...)[reverse_neighbor_index]
        - cutoff_factors: [n_atoms, max_neighbors] Cutoff function values in NEF format
        - system_indices: [n_atoms] Which system (0, 1, 2, ...) each atom belongs to
        - sample_indices: [n_atoms] Index of atom within its system (0 to n_atoms_in_system-1)
        - species: [n_atoms] Raw atomic types (atomic numbers as in input)
        - atomic_cutoffs_stats: [n_atoms] Per-atom cutoff radius (detached). With adaptive
            cutoff, this is the adapted radius; otherwise all equal to `cutoff`.
        - n_atoms_per_system: [batch_size] Number of atoms in each system
        - n_edges_per_system: [batch_size] Number of edges in each system (after adaptive filtering)

        Additional outputs (not in original systems_to_batch):
        -------------------------------------------------------
        - positions: [n_atoms, 3] Concatenated positions
        - cells: [batch_size, 3, 3] Cell vectors for each system
        - centers: [n_edges_filtered] Center atom indices in edge format
        - neighbors: [n_edges_filtered] Neighbor atom indices in edge format
        - cell_shifts: [n_edges_filtered, 3] Cell shifts in edge format
        - num_neighbors: [n_atoms] Count of neighbors for each atom
        - max_neighbors: int, maximum number of neighbors any atom has
        - nef_indices: [n_atoms, max_neighbors] Indices for edge->NEF conversion
        - nef_to_edges_neighbor: [n_edges_filtered] Within-row position for NEF->edge
        - edge_vectors_edge: [n_edges_filtered, 3] Edge vectors before NEF conversion
        - edge_distances_edge: [n_edges_filtered] Edge distances before NEF conversion
        - element_indices_neighbors_edge: [n_edges_filtered] Element indices before NEF
        - cutoff_factors_edge: [n_edges_filtered] Cutoff factors before NEF conversion

    Note on Adaptive Cutoff:
    ------------------------
    When num_neighbors_adaptive is set, the function:
    1. Computes per-atom adaptive cutoffs targeting the specified neighbor count
    2. Symmetrizes cutoffs: pair_cutoff_ij = (cutoff_i + cutoff_j) / 2
    3. Filters edges where distance > pair_cutoff
    4. This changes the number of edges, affecting all edge-related outputs
    """
    # Convert dicts to SimpleSystem if needed
    if len(systems) == 0:
        raise ValueError("Cannot prepare batch from empty list")

    if isinstance(systems[0], dict):
        systems = [dict_to_simple_system(d) for d in systems]

    device = systems[0].positions.device

    # ========== Step 1: Concatenate all systems ==========
    positions_list = []
    species_list = []
    cells_list = []
    nl_values_list = []  # [center, neighbor, shift_x, shift_y, shift_z]
    sizes = []
    num_edges = []
    node_offsets_list = []

    node_counter = 0
    for system in systems:
        n_atoms = len(system.positions)
        positions_list.append(system.positions)
        species_list.append(system.types)
        cells_list.append(system.cell)

        # Build neighbor list values
        if system.neighbor_pairs is not None and len(system.neighbor_pairs) > 0:
            nl_values = torch.cat([
                system.neighbor_pairs,  # [n_edges, 2]
                system.neighbor_shifts,  # [n_edges, 3]
            ], dim=1)  # [n_edges, 5]
            nl_values_list.append(nl_values)
            n_edges = nl_values.shape[0]
        else:
            nl_values_list.append(torch.empty(0, 5, dtype=torch.long, device=device))
            n_edges = 0

        node_offsets_list.append(node_counter)
        sizes.append(n_atoms)
        num_edges.append(n_edges)
        node_counter += n_atoms

    positions = torch.cat(positions_list, dim=0)
    species = torch.cat(species_list, dim=0)
    cells = torch.stack(cells_list, dim=0)
    nl_values = torch.cat(nl_values_list, dim=0)

    centers = nl_values[:, 0]
    neighbors = nl_values[:, 1]
    cell_shifts = nl_values[:, 2:]

    num_systems = len(systems)
    total_edges = sum(num_edges)
    sizes_tensor = torch.tensor(sizes, device=device, dtype=torch.long)
    num_edges_tensor = torch.tensor(num_edges, device=device, dtype=torch.long)
    node_offsets = torch.tensor(node_offsets_list, device=device, dtype=torch.long)

    # Offset neighbor list indices
    edge_offsets = torch.repeat_interleave(node_offsets, num_edges_tensor)
    centers = centers + edge_offsets
    neighbors = neighbors + edge_offsets

    # ========== Step 2: Create system_indices and sample_indices ==========
    system_indices = torch.repeat_interleave(
        torch.arange(num_systems, device=device, dtype=torch.long),
        sizes_tensor
    )
    sample_indices = torch.cat([
        torch.arange(size, device=device, dtype=torch.long)
        for size in sizes
    ])

    # ========== Step 3: Compute edge vectors and distances ==========
    pos_centers = positions[centers]
    pos_neighbors = positions[neighbors]
    edge_cells = cells[system_indices[centers]]
    shifts_cartesian = torch.einsum("ij,ijk->ik", cell_shifts.float(), edge_cells)
    edge_vectors = pos_neighbors - pos_centers + shifts_cartesian
    edge_distances = torch.linalg.norm(edge_vectors, dim=1)

    # ========== Step 4: Map species to element indices ==========
    if all_species is None:
        # Auto-detect from batch
        all_species = sorted(species.unique().tolist())

    species_to_index = {s: i for i, s in enumerate(all_species)}
    element_indices_nodes = torch.tensor(
        [species_to_index[s.item()] for s in species],
        device=device,
        dtype=torch.long
    )

    # ========== Step 5: Adaptive cutoff (if requested) ==========
    if num_neighbors_adaptive is not None:
        if adaptive_cutoff_method == "solver":
            atomic_cutoffs = get_adaptive_cutoffs_solver(
                centers=centers,
                edge_distances=edge_distances,
                num_neighbors_adaptive=num_neighbors_adaptive,
                num_nodes=len(positions),
                cutoff=cutoff,
                cutoff_width=cutoff_width,
            )
        elif adaptive_cutoff_method == "grid":
            atomic_cutoffs = get_adaptive_cutoffs_grid(
                centers=centers,
                edge_distances=edge_distances,
                num_neighbors_adaptive=num_neighbors_adaptive,
                num_nodes=len(positions),
                cutoff=cutoff,
                cutoff_width=adaptive_cutoff_width,
            )
        else:
            raise ValueError(f"Unknown adaptive cutoff method: {adaptive_cutoff_method}")

        atomic_cutoffs_stats = atomic_cutoffs.detach()

        # Symmetrize cutoffs between pairs (PET requires symmetry for ij -> ji indexing)
        pair_cutoffs = (atomic_cutoffs[centers] + atomic_cutoffs[neighbors]) / 2.0

        # Filter edges by adaptive cutoff
        keep = torch.nonzero(edge_distances <= pair_cutoffs).squeeze(-1)
        pair_cutoffs = pair_cutoffs.index_select(0, keep)
        centers = centers.index_select(0, keep)
        neighbors = neighbors.index_select(0, keep)
        edge_vectors = edge_vectors.index_select(0, keep)
        cell_shifts = cell_shifts.index_select(0, keep)
        edge_distances = edge_distances.index_select(0, keep)
    else:
        pair_cutoffs = torch.full((len(centers),), cutoff, device=device, dtype=positions.dtype)
        atomic_cutoffs_stats = torch.full((len(positions),), cutoff, device=device, dtype=positions.dtype)

    # Compute element_indices_neighbors after potential edge filtering
    element_indices_neighbors = element_indices_nodes[neighbors]

    # ========== Step 6: Apply cutoff function ==========
    if cutoff_function.lower() == "cosine":
        cutoff_factors = cutoff_func_cosine(edge_distances, pair_cutoffs, cutoff_width)
    elif cutoff_function.lower() == "bump":
        cutoff_factors = cutoff_func_bump(edge_distances, pair_cutoffs, cutoff_width)
    else:
        raise ValueError(f"Unknown cutoff function: {cutoff_function}")

    # ========== Step 7: Convert to NEF (Node Edge Feature) layout ==========
    # Count neighbors per node
    num_neighbors = torch.bincount(centers, minlength=len(positions))
    max_neighbors = num_neighbors.max().item()

    # Get NEF indices and mask
    nef_indices, nef_to_edges_neighbor, nef_mask = get_nef_indices(
        centers, num_neighbors, max_neighbors
    )

    # Convert edge arrays to NEF format
    edge_vectors_nef = edge_array_to_nef(edge_vectors, nef_indices)
    edge_distances_nef = torch.sqrt(torch.sum(edge_vectors_nef**2, dim=2) + 1e-15)
    element_indices_neighbors_nef = edge_array_to_nef(element_indices_neighbors, nef_indices)
    cutoff_factors_nef = edge_array_to_nef(cutoff_factors, nef_indices, nef_mask, 0.0)

    # ========== Step 8: Compute reverse neighbor list for message passing ==========
    # Find corresponding edges (i->j  and j->i with opposite cell shift)
    corresponding_edges = get_corresponding_edges(centers, neighbors, cell_shifts)

    # Compute reversed neighbor list
    reversed_neighbor_list = compute_reversed_neighbor_list(
        nef_indices, corresponding_edges, nef_to_edges_neighbor, nef_mask
    )
    neighbors_index = edge_array_to_nef(neighbors, nef_indices).to(torch.int64)

    # Flatten indexing: for accessing edges_ij[reversed_neighbor_list, neighbors_index]
    reverse_neighbor_index = (
        neighbors_index * neighbors_index.shape[1] + reversed_neighbor_list
    )

    # Replace padded indices with unique indices to avoid backward slowdown
    # (see https://github.com/pytorch/pytorch/issues/41162)
    num_padded = reverse_neighbor_index.numel() - centers.shape[0]
    reverse_neighbor_index[~nef_mask] = torch.arange(
        num_padded, device=reverse_neighbor_index.device
    )

    # ========== Step 9: Return all tensors ==========
    return {
        # Main outputs matching systems_to_batch() - all in NEF format where applicable
        "element_indices_nodes": element_indices_nodes,  # [n_atoms]
        "element_indices_neighbors": element_indices_neighbors_nef,  # [n_atoms, max_neighbors]
        "edge_vectors": edge_vectors_nef,  # [n_atoms, max_neighbors, 3]
        "edge_distances": edge_distances_nef,  # [n_atoms, max_neighbors]
        "nef_mask": nef_mask,  # [n_atoms, max_neighbors]
        "reverse_neighbor_index": reverse_neighbor_index,  # [n_atoms * max_neighbors]
        "cutoff_factors": cutoff_factors_nef,  # [n_atoms, max_neighbors]
        "system_indices": system_indices,  # [n_atoms]
        "sample_indices": sample_indices,  # [n_atoms]
        "species": species,  # [n_atoms]
        "atomic_cutoffs_stats": atomic_cutoffs_stats,  # [n_atoms]
        "n_atoms_per_system": sizes_tensor,  # [batch_size]
        "n_edges_per_system": num_edges_tensor,  # [batch_size]
        # Additional useful tensors (not in original output)
        "positions": positions,
        "cells": cells,
        "centers": centers,  # edge format, after filtering
        "neighbors": neighbors,  # edge format, after filtering
        "cell_shifts": cell_shifts,  # edge format, after filtering
        "num_neighbors": num_neighbors,
        "max_neighbors": max_neighbors,
        "nef_indices": nef_indices,
        "nef_to_edges_neighbor": nef_to_edges_neighbor,
        # Keep edge-format versions too for debugging
        "edge_vectors_edge": edge_vectors,
        "edge_distances_edge": edge_distances,
        "element_indices_neighbors_edge": element_indices_neighbors,
        "cutoff_factors_edge": cutoff_factors,
    }
