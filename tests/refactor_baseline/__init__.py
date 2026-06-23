"""
Baseline tests for PET model refactoring.

This package contains tests and utilities for creating baseline outputs
from the PET model before refactoring, and comparing them after refactoring.
"""

from .tensor_utils import (
    compare_tensors,
    generate_comparison_report,
    load_tensor_dict,
    save_tensor_dict,
)

__all__ = [
    "compare_tensors",
    "save_tensor_dict",
    "load_tensor_dict",
    "generate_comparison_report",
]
