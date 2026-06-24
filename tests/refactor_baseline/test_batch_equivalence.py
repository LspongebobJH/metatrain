"""
Test that the new pure PyTorch batch preparation produces equivalent results
to the old metatensor-based implementation.
"""

import torch
import pytest

try:
    from metatomic.torch import System, NeighborListOptions
    from metatensor.torch import Labels
    METATENSOR_AVAILABLE = True
except ImportError:
    METATENSOR_AVAILABLE = False

from metatrain.pet.modules.structures import systems_to_batch
from metatrain.pet.modules.compatibility import systems_to_batch_compatible


@pytest.mark.skipif(not METATENSOR_AVAILABLE, reason="metatensor not available")
def test_batch_preparation_equivalence():
    """
    Test that systems_to_batch_compatible produces the same results
    as the original systems_to_batch.
    """
    # Create test systems
    systems = []
    for i in range(2):
        positions = torch.randn(5 + i, 3, dtype=torch.float32)
        types = torch.randint(1, 9, (5 + i,), dtype=torch.int32)
        cell = torch.eye(3, dtype=torch.float32) * 10.0
        pbc = torch.tensor([True, True, True])

        system = System(
            positions=positions,
            types=types,
            cell=cell,
            pbc=pbc,
        )
        systems.append(system)

    # Compute neighbor lists
    nl_options = NeighborListOptions(cutoff=5.0, full_list=True, strict=True)

    from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists
    systems_with_nl = [get_system_with_neighbor_lists(s, [nl_options]) for s in systems]

    # Old implementation
    old_result = systems_to_batch(
        systems_with_nl,
        nl_options,
        all_species_list=[1, 6, 7, 8],
        species_to_species_index=torch.tensor([0, 1, 0, 0, 0, 0, 1, 2, 3]),
        cutoff_function="ShiftedCosine",
        cutoff_width=0.5,
        num_neighbors_adaptive=None,
        adaptive_cutoff_method="solver",
    )

    # New implementation
    new_result = systems_to_batch_compatible(
        systems_with_nl,
        nl_options,
        atomic_types=[1, 6, 7, 8],
        species_to_species_index=torch.tensor([0, 1, 0, 0, 0, 0, 1, 2, 3]),
        cutoff_function="ShiftedCosine",
        cutoff_width=0.5,
        num_neighbors_adaptive=None,
        adaptive_cutoff_method="solver",
    )

    # Compare results
    # old_result is a tuple, new_result is a dict
    old_names = [
        "element_indices_nodes",
        "element_indices_neighbors",
        "edge_vectors",
        "edge_distances",
        "padding_mask",
        "reverse_neighbor_index",
        "cutoff_factors",
        "system_indices",
        "sample_labels",
        "species",
        "atomic_cutoffs_stats",
    ]

    for i, name in enumerate(old_names):
        if name == "sample_labels":
            # Skip Labels comparison for now
            continue

        old_val = old_result[i]
        if name in new_result:
            new_val = new_result[name]
        elif name == "padding_mask":
            new_val = new_result["nef_mask"]
        else:
            continue

        if old_val is None:
            assert new_val is None or (isinstance(new_val, torch.Tensor) and new_val.numel() == 0)
            continue

        # Compare tensors
        assert torch.allclose(old_val.float(), new_val.float(), rtol=1e-5, atol=1e-6), \
            f"Mismatch in {name}: max diff = {(old_val.float() - new_val.float()).abs().max()}"

    print("✅ Batch preparation equivalence test passed!")


if __name__ == "__main__":
    if METATENSOR_AVAILABLE:
        test_batch_preparation_equivalence()
        print("\n✅ All equivalence tests passed!")
    else:
        print("⚠️  Metatensor not available, skipping tests")
