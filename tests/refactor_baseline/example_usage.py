"""
Example script demonstrating how to use the baseline comparison utilities.

This script shows how to:
1. Load baseline tensors
2. Load refactored tensors
3. Compare individual tensors
4. Generate a full comparison report
"""

from pathlib import Path

from tensor_utils import (
    compare_tensors,
    generate_comparison_report,
    load_tensor_dict,
)


def example_compare_single_tensor():
    """Example: Compare two individual tensors."""
    import torch

    # Create example tensors
    tensor1 = torch.tensor([1.0, 2.0, 3.0, 4.0])
    tensor2 = torch.tensor([1.0, 2.00001, 3.0, 4.0])

    # Compare them
    match, details = compare_tensors(tensor1, tensor2, rtol=1e-5, atol=1e-8)

    print("Single Tensor Comparison:")
    print(f"  Match: {match}")
    print(f"  Max absolute difference: {details['max_abs_diff']}")
    print(f"  Max relative difference: {details['max_rel_diff']}")
    print()


def example_load_and_compare():
    """Example: Load and compare full baseline files."""
    baseline_dir = Path(__file__).parent / "baseline_outputs"

    # Check if baseline files exist
    train_baseline = baseline_dir / "train_mode_baseline.pt"
    eval_baseline = baseline_dir / "eval_mode_baseline.pt"

    if not train_baseline.exists():
        print("Baseline files not yet generated.")
        print("Run: python test_pet_model_baseline.py")
        print()
        return

    # Load baseline
    print("Loading baseline tensors...")
    baseline_tensors = load_tensor_dict(str(train_baseline))
    print(f"Loaded {len(baseline_tensors)} tensors")
    print()

    # Show what's in the baseline
    print("Tensors in baseline:")
    for key in sorted(baseline_tensors.keys()):
        tensor = baseline_tensors[key]
        print(f"  {key}: shape={tensor.shape}, dtype={tensor.dtype}")
    print()

    # Compare with itself (should match perfectly)
    print("Comparing baseline with itself (sanity check)...")
    report = generate_comparison_report(
        baseline_tensors, baseline_tensors, rtol=1e-5, atol=1e-8
    )
    print(report)


def example_compare_train_vs_eval():
    """Example: Compare training mode vs evaluation mode outputs."""
    baseline_dir = Path(__file__).parent / "baseline_outputs"

    train_file = baseline_dir / "train_mode_baseline.pt"
    eval_file = baseline_dir / "eval_mode_baseline.pt"

    if not train_file.exists() or not eval_file.exists():
        print("Baseline files not yet generated.")
        print("Run: python test_pet_model_baseline.py")
        print()
        return

    # Load both files
    print("Comparing training mode vs evaluation mode outputs...")
    train_tensors = load_tensor_dict(str(train_file))
    eval_tensors = load_tensor_dict(str(eval_file))

    # Compare only output energies (inputs should be the same)
    train_energy = train_tensors.get("output.energy.values")
    eval_energy = eval_tensors.get("output.energy.values")

    if train_energy is not None and eval_energy is not None:
        match, details = compare_tensors(train_energy, eval_energy, rtol=1e-5, atol=1e-8)
        print(f"\nEnergy comparison (train vs eval):")
        print(f"  Match: {match}")
        print(f"  Max absolute difference: {details['max_abs_diff']}")
        print(f"  Max relative difference: {details['max_rel_diff']}")

        if not match:
            print(
                "\nNote: Train and eval modes may produce different outputs"
                " due to dropout, batch norm, etc."
            )
    print()


if __name__ == "__main__":
    print("=" * 80)
    print("Baseline Comparison Examples")
    print("=" * 80)
    print()

    example_compare_single_tensor()
    example_load_and_compare()
    example_compare_train_vs_eval()

    print("=" * 80)
    print("Examples completed!")
    print("=" * 80)
