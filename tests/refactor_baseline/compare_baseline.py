#!/usr/bin/env python
"""
Compare baseline outputs with refactored outputs.

Usage:
    python compare_baseline.py <baseline_file> <refactored_file> [--rtol RTOL] [--atol ATOL]

Example:
    python compare_baseline.py \\
        baseline_outputs/train_mode_baseline.pt \\
        refactored_outputs/train_mode_refactored.pt \\
        --rtol 1e-5 --atol 1e-8
"""

import argparse
import sys
from pathlib import Path

from tensor_utils import load_tensor_dict, generate_comparison_report


def main():
    parser = argparse.ArgumentParser(
        description="Compare baseline and refactored PET model outputs"
    )
    parser.add_argument(
        "baseline_file",
        type=str,
        help="Path to baseline tensor file (.pt)",
    )
    parser.add_argument(
        "refactored_file",
        type=str,
        help="Path to refactored tensor file (.pt)",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=1e-5,
        help="Relative tolerance for comparison (default: 1e-5)",
    )
    parser.add_argument(
        "--atol",
        type=float,
        default=1e-8,
        help="Absolute tolerance for comparison (default: 1e-8)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file for report (default: print to stdout)",
    )

    args = parser.parse_args()

    # Check if files exist
    baseline_path = Path(args.baseline_file)
    refactored_path = Path(args.refactored_file)

    if not baseline_path.exists():
        print(f"Error: Baseline file not found: {baseline_path}", file=sys.stderr)
        sys.exit(1)

    if not refactored_path.exists():
        print(f"Error: Refactored file not found: {refactored_path}", file=sys.stderr)
        sys.exit(1)

    # Load tensors
    print(f"Loading baseline from: {baseline_path}")
    baseline_tensors = load_tensor_dict(str(baseline_path))

    print(f"Loading refactored from: {refactored_path}")
    refactored_tensors = load_tensor_dict(str(refactored_path))

    # Generate comparison report
    print("\nGenerating comparison report...")
    report = generate_comparison_report(
        baseline_tensors,
        refactored_tensors,
        rtol=args.rtol,
        atol=args.atol,
    )

    # Output report
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(report)
        print(f"\nReport saved to: {output_path}")
    else:
        print("\n" + report)

    # Return exit code based on comparison result
    if "Overall match: True" in report:
        print("\n✓ All tensors match within tolerance!")
        sys.exit(0)
    else:
        print("\n✗ Some tensors do not match - see report for details")
        sys.exit(1)


if __name__ == "__main__":
    main()
