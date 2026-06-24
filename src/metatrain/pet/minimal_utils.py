"""
Minimal utilities needed by PET - inlined to remove metatrain.utils dependency.

This file contains only the absolute essentials extracted from metatrain.utils.
"""

from dataclasses import dataclass
from typing import Dict, Optional
import torch


# ========== Data Types (from utils/data/target_info.py) ==========

@dataclass
class TargetInfo:
    """Target information for training."""
    quantity: str  # "energy", "forces", "stress"
    unit: str  # "eV", "eV/Angstrom", "GPa"
    per_atom: bool = False


@dataclass
class DatasetInfo:
    """Dataset metadata."""
    length_unit: str = "Angstrom"
    atomic_types: list = None
    targets: Dict[str, TargetInfo] = None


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

def should_skip_batch(batch, is_distributed: bool, device) -> bool:
    """Check if batch should be skipped (empty batch)."""
    if batch is None:
        return True
    if "systems" in batch and len(batch["systems"]) == 0:
        return True
    return False


def is_main_process() -> bool:
    """Check if this is the main process in distributed training."""
    if not torch.distributed.is_available():
        return True
    if not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0


# ========== Simple Logging ==========

class SimpleLogger:
    """Minimal logger that only prints from main process."""

    def __init__(self, name: str):
        self.name = name

    def info(self, msg: str):
        if is_main_process():
            print(f"[{self.name}] {msg}")

    def warning(self, msg: str):
        if is_main_process():
            print(f"[{self.name}] WARNING: {msg}")

    def error(self, msg: str):
        if is_main_process():
            print(f"[{self.name}] ERROR: {msg}")


def get_logger(name: str) -> SimpleLogger:
    """Get a simple logger."""
    return SimpleLogger(name)


# ========== Stub Types for Documentation ONLY ==========
# These stubs are ONLY used in documentation.py TrainerHypers type hints
# They are NOT used by the actual training/inference code (dict_trainer doesn't use TrainerHypers)
# Only kept to prevent import errors in documentation.py

# Used in TrainerHypers.atomic_baseline (composition model removed from dict_trainer)
class FixedCompositionWeights:
    """Stub: composition baselines removed (dict_trainer doesn't use them)."""
    pass


# Used in TrainerHypers.fixed_scaling_weights (old scaler removed)
class FixedScalerWeights:
    """Stub: scaler weights removed (dict_trainer has its own ScalerDict)."""
    pass


# Used in TrainerHypers.loss (old loss system removed)
class LossSpecification:
    """Stub: old loss specification removed (dict_trainer uses simple MSE/MAE)."""
    pass
