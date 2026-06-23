"""
Utility functions for saving, loading, and comparing tensors in baseline tests.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch


def compare_tensors(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Compare two tensors for numerical equality.

    Args:
        tensor1: First tensor to compare
        tensor2: Second tensor to compare
        rtol: Relative tolerance for comparison
        atol: Absolute tolerance for comparison

    Returns:
        Tuple of (match: bool, details: dict) where details contains:
        - match: Whether tensors match within tolerance
        - max_abs_diff: Maximum absolute difference
        - max_rel_diff: Maximum relative difference
        - shape_match: Whether shapes match
        - dtype_match: Whether dtypes match
    """
    details = {
        "match": False,
        "max_abs_diff": None,
        "max_rel_diff": None,
        "shape_match": tensor1.shape == tensor2.shape,
        "dtype_match": tensor1.dtype == tensor2.dtype,
        "shape1": str(tensor1.shape),
        "shape2": str(tensor2.shape),
        "dtype1": str(tensor1.dtype),
        "dtype2": str(tensor2.dtype),
    }

    if not details["shape_match"]:
        return False, details

    # Compute differences
    abs_diff = torch.abs(tensor1 - tensor2)
    details["max_abs_diff"] = float(torch.max(abs_diff).item())

    # Avoid division by zero for relative difference
    denominator = torch.abs(tensor2)
    denominator = torch.where(denominator == 0, torch.ones_like(denominator), denominator)
    rel_diff = abs_diff / denominator
    details["max_rel_diff"] = float(torch.max(rel_diff).item())

    # Check if tensors are close
    match = torch.allclose(tensor1, tensor2, rtol=rtol, atol=atol)
    details["match"] = match

    return match, details


def save_tensor_dict(tensor_dict: Dict[str, torch.Tensor], filepath: str) -> None:
    """
    Save a dictionary of tensors to a file.

    Args:
        tensor_dict: Dictionary mapping names to tensors
        filepath: Path where to save the tensors
    """
    # Ensure directory exists
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Convert all tensors to CPU before saving
    cpu_dict = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in tensor_dict.items()}

    torch.save(cpu_dict, filepath)
    print(f"Saved {len(tensor_dict)} tensors to {filepath}")


def load_tensor_dict(filepath: str) -> Dict[str, torch.Tensor]:
    """
    Load a dictionary of tensors from a file.

    Args:
        filepath: Path to the saved tensors

    Returns:
        Dictionary mapping names to tensors
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Tensor file not found: {filepath}")

    tensor_dict = torch.load(filepath)
    print(f"Loaded {len(tensor_dict)} tensors from {filepath}")
    return tensor_dict


def generate_comparison_report(
    dict1: Dict[str, torch.Tensor],
    dict2: Dict[str, torch.Tensor],
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> str:
    """
    Generate a detailed comparison report between two tensor dictionaries.

    Args:
        dict1: First tensor dictionary (e.g., baseline)
        dict2: Second tensor dictionary (e.g., refactored)
        rtol: Relative tolerance for comparison
        atol: Absolute tolerance for comparison

    Returns:
        String containing the comparison report
    """
    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("TENSOR COMPARISON REPORT")
    report_lines.append("=" * 80)
    report_lines.append(f"Relative tolerance: {rtol}")
    report_lines.append(f"Absolute tolerance: {atol}")
    report_lines.append(f"Number of tensors in dict1: {len(dict1)}")
    report_lines.append(f"Number of tensors in dict2: {len(dict2)}")
    report_lines.append("")

    # Check for missing keys
    keys1 = set(dict1.keys())
    keys2 = set(dict2.keys())

    missing_in_dict2 = keys1 - keys2
    missing_in_dict1 = keys2 - keys1
    common_keys = keys1 & keys2

    if missing_in_dict2:
        report_lines.append(f"Keys in dict1 but not in dict2: {sorted(missing_in_dict2)}")
    if missing_in_dict1:
        report_lines.append(f"Keys in dict2 but not in dict1: {sorted(missing_in_dict1)}")

    if missing_in_dict1 or missing_in_dict2:
        report_lines.append("")

    # Compare common keys
    all_match = True
    mismatches = []

    for key in sorted(common_keys):
        tensor1 = dict1[key]
        tensor2 = dict2[key]

        match, details = compare_tensors(tensor1, tensor2, rtol=rtol, atol=atol)

        if not match:
            all_match = False
            mismatches.append((key, details))

    # Summary
    report_lines.append("-" * 80)
    report_lines.append("SUMMARY")
    report_lines.append("-" * 80)
    report_lines.append(f"Total tensors compared: {len(common_keys)}")
    report_lines.append(f"Matching tensors: {len(common_keys) - len(mismatches)}")
    report_lines.append(f"Mismatching tensors: {len(mismatches)}")
    report_lines.append(f"Overall match: {all_match}")
    report_lines.append("")

    # Detailed mismatch information
    if mismatches:
        report_lines.append("-" * 80)
        report_lines.append("MISMATCHES")
        report_lines.append("-" * 80)
        for key, details in mismatches:
            report_lines.append(f"\nTensor: {key}")
            report_lines.append(f"  Shape match: {details['shape_match']}")
            if not details["shape_match"]:
                report_lines.append(f"    Shape1: {details['shape1']}")
                report_lines.append(f"    Shape2: {details['shape2']}")
            report_lines.append(f"  Dtype match: {details['dtype_match']}")
            if not details["dtype_match"]:
                report_lines.append(f"    Dtype1: {details['dtype1']}")
                report_lines.append(f"    Dtype2: {details['dtype2']}")
            if details["max_abs_diff"] is not None:
                report_lines.append(f"  Max absolute difference: {details['max_abs_diff']:.2e}")
            if details["max_rel_diff"] is not None:
                report_lines.append(f"  Max relative difference: {details['max_rel_diff']:.2e}")

    report_lines.append("")
    report_lines.append("=" * 80)

    return "\n".join(report_lines)
