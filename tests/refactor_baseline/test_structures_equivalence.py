"""
Test that prepare_batch_full() produces the same tensors as systems_to_batch().

This ensures the simplified implementation maintains exact numerical equivalence
with the original metatensor-based implementation.
"""

import torch
import pytest
from pathlib import Path

# Import the original function
from metatrain.pet.modules.structures import systems_to_batch
from metatomic.torch import System, NeighborListOptions

# Import the new simplified function
from metatrain.pet.modules.simple_structures import prepare_batch_full, SimpleSystem


def metatomic_system_to_simple_system(system: System, neighbor_list_options: NeighborListOptions) -> SimpleSystem:
    """Convert a metatomic System to SimpleSystem."""
    # Get the neighbor list
    nl = system.get_neighbor_list(neighbor_list_options)
    nl_values = nl.samples.values  # [n_edges, 5]: [center, neighbor, shift_x, shift_y, shift_z]

    return SimpleSystem(
        positions=system.positions,
        types=system.types,
        cell=system.cell,
        pbc=system.pbc,
        neighbor_pairs=nl_values[:, :2],  # [center, neighbor]
        neighbor_shifts=nl_values[:, 2:],  # [shift_x, shift_y, shift_z]
        neighbor_distances=None,
        energy=None,
        forces=None,
        stress=None,
        metadata=None,
    )


def create_test_systems(device="cpu"):
    """Create a few test systems for comparison."""
    systems = []

    # System 1: Simple cubic lattice with 2 atoms
    positions1 = torch.tensor([
        [0.0, 0.0, 0.0],
        [1.5, 1.5, 1.5],
    ], device=device)
    types1 = torch.tensor([1, 1], device=device, dtype=torch.int32)
    cell1 = torch.eye(3, device=device) * 5.0
    pbc1 = torch.tensor([True, True, True], device=device)

    sys1 = System(
        positions=positions1,
        types=types1,
        cell=cell1,
        pbc=pbc1,
    )
    systems.append(sys1)

    # System 2: 4 atoms in a different configuration
    positions2 = torch.tensor([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],
        [2.0, 2.0, 0.0],
    ], device=device)
    types2 = torch.tensor([6, 6, 8, 8], device=device, dtype=torch.int32)
    cell2 = torch.eye(3, device=device) * 6.0
    pbc2 = torch.tensor([True, True, True], device=device)

    sys2 = System(
        positions=positions2,
        types=types2,
        cell=cell2,
        pbc=pbc2,
    )
    systems.append(sys2)

    return systems


def test_prepare_batch_equivalence_no_adaptive():
    """Test that prepare_batch_full matches systems_to_batch without adaptive cutoff."""
    device = "cpu"
    cutoff = 4.0
    cutoff_width = 0.5
    cutoff_function = "ShiftedCosine"

    # Create test systems
    systems = create_test_systems(device)

    # Compute neighbor lists
    neighbor_list_options = NeighborListOptions(cutoff=cutoff, full_list=True)
    for sys in systems:
        sys.compute_neighbor_list(neighbor_list_options)

    # Run original function
    original_output = systems_to_batch(
        positions=[sys.positions for sys in systems],
        species=[sys.types for sys in systems],
        cells=[sys.cell for sys in systems],
        centers=[sys.get_neighbor_list(neighbor_list_options).samples.values[:, 0] for sys in systems],
        neighbors=[sys.get_neighbor_list(neighbor_list_options).samples.values[:, 1] for sys in systems],
        cell_shifts=[sys.get_neighbor_list(neighbor_list_options).samples.values[:, 2:] for sys in systems],
        cutoff=cutoff,
        cutoff_width=cutoff_width,
        cutoff_function=cutoff_function,
        num_neighbors_adaptive=None,
    )

    # Convert to simple systems
    simple_systems = [metatomic_system_to_simple_system(sys, neighbor_list_options) for sys in systems]

    # Run new function
    new_output = prepare_batch_full(
        systems=simple_systems,
        cutoff=cutoff,
        cutoff_width=cutoff_width,
        cutoff_function=cutoff_function,
        num_neighbors_adaptive=None,
    )

    # Compare outputs
    assert torch.allclose(new_output["element_indices_nodes"], original_output[0]), \
        "element_indices_nodes mismatch"

    assert torch.allclose(new_output["element_indices_neighbors"], original_output[1]), \
        "element_indices_neighbors mismatch"

    assert torch.allclose(new_output["edge_vectors"], original_output[2], atol=1e-6), \
        "edge_vectors mismatch"

    assert torch.allclose(new_output["edge_distances"], original_output[3], atol=1e-6), \
        "edge_distances mismatch"

    assert torch.equal(new_output["nef_mask"], original_output[4]), \
        "nef_mask mismatch"

    assert torch.equal(new_output["reverse_neighbor_index"], original_output[5]), \
        "reverse_neighbor_index mismatch"

    assert torch.allclose(new_output["cutoff_factors"], original_output[6], atol=1e-6), \
        "cutoff_factors mismatch"

    assert torch.equal(new_output["system_indices"], original_output[7]), \
        "system_indices mismatch"

    # Compare sample_labels - original is metatensor Labels, new is plain tensor
    original_sample_indices = original_output[8].values[:, 1]  # Extract "atom" column
    assert torch.equal(new_output["sample_indices"], original_sample_indices), \
        "sample_indices mismatch"

    assert torch.equal(new_output["species"], original_output[9]), \
        "species mismatch"

    print("All tensors match! prepare_batch_full is equivalent to systems_to_batch")


if __name__ == "__main__":
    test_prepare_batch_equivalence_no_adaptive()
    print("Tests passed!")
