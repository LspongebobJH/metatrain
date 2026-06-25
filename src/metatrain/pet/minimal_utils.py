"""
Minimal utilities needed by PET - inlined to remove metatrain.utils dependency.

This file contains only the absolute essentials extracted from metatrain.utils.
"""

from dataclasses import dataclass
from typing import Dict, Optional
import torch

# ========== DType Utils (from utils/dtype.py) ==========

def dtype_to_str(dtype: torch.dtype) -> str:
    """Convert torch dtype to string."""
    dtype_map = {
        torch.float16: "float16",
        torch.float32: "float32",
        torch.float64: "float64",
        torch.int32: "int32",
        torch.int64: "int64",
    }
    return dtype_map.get(dtype, str(dtype))


# ========== Sum Over Atoms (from utils/sum_over_atoms.py) ==========

def sum_over_atoms_tensor(
    values: torch.Tensor,
    system_indices: torch.Tensor,
    n_systems: int,
) -> torch.Tensor:
    """
    Sum per-atom values to per-structure values.

    Args:
        values: [n_atoms, ...] tensor
        system_indices: [n_atoms] tensor of system indices
        n_systems: Total number of systems

    Returns:
        [n_systems, ...] tensor with summed values
    """
    # Get the shape of additional dimensions
    extra_dims = values.shape[1:]

    # Initialize output tensor
    output = torch.zeros(
        (n_systems, *extra_dims),
        dtype=values.dtype,
        device=values.device,
    )

    # Sum using scatter_add
    output.scatter_add_(
        0,
        system_indices.view(-1, *([1] * len(extra_dims))).expand_as(values),
        values,
    )

    return output


# ========== Distributed Utils (from utils/distributed/) ==========


def is_main_process() -> bool:
    """Check if this is the main process in distributed training."""
    if not torch.distributed.is_available():
        return True
    if not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0

