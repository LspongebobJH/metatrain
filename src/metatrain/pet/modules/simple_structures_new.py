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
