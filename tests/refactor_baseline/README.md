# PET Model Refactoring Baseline Tests

This directory contains baseline tests for the PET model forward pass. These tests are designed to capture the current behavior of the PET model before refactoring, enabling numerical validation after changes.

## Purpose

The baseline tests:
- Create minimal, reproducible test cases for the PET model
- Run forward passes in different modes (train/eval)
- Test with different system configurations (single/multi-system, with/without forces)
- Save all input and output tensors for future comparison
- Provide utilities for comparing tensors between baseline and refactored versions

## Directory Structure

```
tests/refactor_baseline/
├── README.md                          # This file
├── test_pet_model_baseline.py         # Main baseline test suite
├── tensor_utils.py                    # Utilities for tensor comparison
└── baseline_outputs/                  # Saved baseline tensor outputs
    ├── train_mode_baseline.pt
    ├── eval_mode_baseline.pt
    ├── multi_system_baseline.pt
    └── with_forces_baseline.pt
```

## Test Cases

### 1. Training Mode Test (`test_pet_forward_train_mode`)
- Tests forward pass with model in training mode
- Uses a simple 2-atom carbon system
- Saves: input system data, model mode flag, output energy values

### 2. Evaluation Mode Test (`test_pet_forward_eval_mode`)
- Tests forward pass with model in evaluation mode (no gradients)
- Uses the same 2-atom carbon system
- Saves: input system data, model mode flag, output energy values

### 3. Multi-System Test (`test_pet_forward_multi_system`)
- Tests batch processing with multiple systems
- Uses both a 2-atom system and a 5-atom methane-like structure
- Saves: data for both systems, output energies for both

### 4. Forces/Gradients Test (`test_pet_forward_with_gradients`)
- Tests energy prediction with forces (position gradients)
- Uses a 5-atom methane-like structure
- Saves: input system data, energy values, force gradients

## Running the Tests

### Option 1: Run with pytest
```bash
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/metatrain-refactor
python -m pytest tests/refactor_baseline/test_pet_model_baseline.py -v
```

### Option 2: Run directly
```bash
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/metatrain-refactor
python tests/refactor_baseline/test_pet_model_baseline.py
```

### Option 3: Run specific test
```bash
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/metatrain-refactor
python -m pytest tests/refactor_baseline/test_pet_model_baseline.py::test_pet_forward_train_mode -v
```

## What Gets Saved

For each test case, the following data is saved in `.pt` files:

### Input Data
- `input.types`: Atomic types (atomic numbers)
- `input.positions`: Atomic positions
- `input.cell`: Unit cell (if applicable)
- `input.nl_*.samples`: Neighbor list samples
- `input.nl_*.values`: Neighbor list distances/vectors
- `input.mode`: Training mode indicator (1.0 = train, 0.0 = eval)

### Output Data
- `output.energy.values`: Predicted energy values
- `output.energy.gradient.positions.values`: Force gradients (if computed)

## Comparing Results After Refactoring

After refactoring the PET model, you can compare the new outputs against the baseline:

```python
from tests.refactor_baseline.tensor_utils import (
    load_tensor_dict,
    generate_comparison_report
)

# Load baseline and new outputs
baseline = load_tensor_dict("tests/refactor_baseline/baseline_outputs/train_mode_baseline.pt")
new_outputs = load_tensor_dict("path/to/new/outputs.pt")

# Generate comparison report
report = generate_comparison_report(baseline, new_outputs, rtol=1e-5, atol=1e-8)
print(report)
```

## Tensor Comparison Utilities

### `compare_tensors(tensor1, tensor2, rtol=1e-5, atol=1e-8)`
Compares two tensors for numerical equality within tolerances.

Returns:
- Boolean indicating if tensors match
- Dictionary with details (max differences, shape/dtype match)

### `save_tensor_dict(tensor_dict, filepath)`
Saves a dictionary of tensors to a file.

### `load_tensor_dict(filepath)`
Loads a dictionary of tensors from a file.

### `generate_comparison_report(dict1, dict2, rtol=1e-5, atol=1e-8)`
Generates a detailed comparison report between two tensor dictionaries.

Returns a string with:
- Summary of matching/mismatching tensors
- Detailed information about each mismatch
- Maximum absolute and relative differences

## Model Configuration

The baseline tests use minimal hyperparameters for fast execution:

```python
{
    "cutoff": 4.5,
    "d_pet": 8,
    "d_node": 8,
    "d_head": 4,
    "d_feedforward": 16,
    "num_heads": 2,
    "num_attention_layers": 1,
    "num_gnn_layers": 1,
    "featurizer_type": "gnn",
}
```

These parameters create a small model that captures the essential behavior while running quickly.

## Validation Strategy

After refactoring:

1. **Run the same tests** with the refactored code
2. **Save the new outputs** to separate files
3. **Compare tensors** using the comparison utilities
4. **Verify matches** within acceptable tolerances (rtol=1e-5, atol=1e-8 by default)
5. **Investigate mismatches** if any are found

Expected behavior:
- Outputs should match within floating-point precision
- Small differences (< 1e-6) may occur due to numerical precision
- Larger differences indicate potential bugs or behavior changes

## Notes

- All tests are self-contained and don't require external data files
- Systems are created synthetically for reproducibility
- Random seed is not set, so model initialization may vary (use same checkpoint for exact comparison)
- Neighbor lists are computed automatically
- The tests focus on forward pass; backward pass/training is not tested here

## Troubleshooting

### Import errors
Ensure you're running from the repository root and the package is installed:
```bash
pip install -e .
```

### CUDA out of memory
The tests use small models and systems, but if you encounter OOM errors:
- Reduce model dimensions in `get_minimal_hypers()`
- Use CPU instead of CUDA
- Reduce the number of atoms in test systems

### Missing baseline outputs
If `.pt` files are missing, run the tests again to regenerate them:
```bash
python tests/refactor_baseline/test_pet_model_baseline.py
```

## Maintenance

When updating these tests:
1. Document any changes to test cases or configurations
2. Regenerate baseline outputs after confirmed code changes
3. Update tolerance thresholds if needed based on empirical results
4. Keep tests minimal and fast (< 10 seconds per test)
