"""
Compatibility layer for gradual migration from metatomic/metatensor to pure PyTorch.

This module provides wrapper functions to ease the transition.
"""

from typing import Dict, List, Union
import torch
from metatomic.torch import System
from metatensor.torch import Labels

from .simple_structures import SimpleSystem, prepare_batch_full


def convert_metatomic_to_simple(system: System) -> SimpleSystem:
    """Convert metatomic.System to SimpleSystem."""
    return SimpleSystem(
        positions=system.positions,
        types=system.types,
        cell=system.cell,
        pbc=system.pbc,
        neighbor_pairs=None,  # Will be extracted from neighbor list
        neighbor_shifts=None,
        neighbor_distances=None,
    )


def systems_to_batch_compatible(
    systems: Union[List[System], List[SimpleSystem], List[Dict]],
    nl_options,
    atomic_types: List[int],
    species_to_species_index: torch.Tensor,
    cutoff_function: str,
    cutoff_width: float,
    num_neighbors_adaptive: float = None,
    adaptive_cutoff_method: str = "solver",
) -> Dict[str, torch.Tensor]:
    """
    Compatibility wrapper that accepts both old and new format.

    This function bridges the gap during migration:
    - Accepts List[metatomic.System] (old format)
    - Accepts List[SimpleSystem] (new format)
    - Accepts List[Dict] (new format)
    - Always returns Dict[str, Tensor] (new format)

    Args:
        systems: List of systems in any supported format
        ... (other args same as before)

    Returns:
        Dictionary of batch tensors (new format)
    """

    # Detect input format and convert if needed
    if len(systems) == 0:
        raise ValueError("Empty systems list")

    first_system = systems[0]

    # If metatomic.System, convert to SimpleSystem
    if hasattr(first_system, 'get_neighbor_list'):  # metatomic.System
        simple_systems = []
        for sys in systems:
            # Extract neighbor list from metatomic format
            nl = sys.get_neighbor_list(nl_options)
            nl_values = nl.samples.values  # [n_edges, 5]: center, neighbor, shifts

            simple_sys = SimpleSystem(
                positions=sys.positions,
                types=sys.types,
                cell=sys.cell,
                pbc=sys.pbc,
                neighbor_pairs=nl_values[:, :2],  # [n_edges, 2]
                neighbor_shifts=nl_values[:, 2:],  # [n_edges, 3]
            )
            simple_systems.append(simple_sys)

        systems_to_process = simple_systems
    elif isinstance(first_system, dict):
        systems_to_process = systems
    else:  # SimpleSystem
        systems_to_process = systems

    # Call the new implementation
    batch = prepare_batch_full(
        systems_to_process,
        cutoff=nl_options.cutoff,
        cutoff_width=cutoff_width,
        cutoff_function=cutoff_function,
        species_to_species_index=species_to_species_index,
        all_species_list=atomic_types,
        num_neighbors_adaptive=num_neighbors_adaptive,
        adaptive_cutoff_method=adaptive_cutoff_method,
    )

    return batch


def unpack_batch_dict(batch: Dict[str, torch.Tensor]) -> tuple:
    """
    Unpack batch dict to 11-tuple for backward compatibility.

    This allows gradual migration of model.py forward() method.
    Eventually this function can be removed.
    """
    # Create sample_labels as metatensor.Labels for backward compatibility
    sample_labels = None
    if "system_indices" in batch and "sample_indices" in batch:
        sample_values = torch.stack([batch["system_indices"], batch["sample_indices"]], dim=1)
        sample_labels = Labels(
            names=["system", "atom"],
            values=sample_values,
            assume_unique=True,
        )

    return (
        batch["element_indices_nodes"],
        batch["element_indices_neighbors"],
        batch["edge_vectors"],
        batch["edge_distances"],
        batch["nef_mask"],  # This is padding_mask
        batch["reverse_neighbor_index"],
        batch["cutoff_factors"],
        batch["system_indices"],
        sample_labels,
        batch["species"],
        batch.get("atomic_cutoffs_stats", None),  # May not be present
    )
