# Setup Instructions for Running Baseline Tests

## Prerequisites

The baseline tests require the following Python packages:
- torch
- metatensor
- metatomic
- metatrain (this package)

## Option 1: Using Existing Environment

If you have an existing conda/virtual environment with metatrain installed:

```bash
# Activate your environment
conda activate metatrain  # or your environment name

# Run the tests
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/metatrain-refactor
python tests/refactor_baseline/test_pet_model_baseline.py
```

## Option 2: Install Dependencies

If you need to set up a new environment:

```bash
# Create a new conda environment
conda create -n metatrain-baseline python=3.10
conda activate metatrain-baseline

# Install PyTorch (adjust for your CUDA version)
conda install pytorch pytorch-cuda=11.8 -c pytorch -c nvidia

# Install metatrain and dependencies
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/metatrain-refactor
pip install -e .
```

## Option 3: Using pytest (if available)

```bash
# Install pytest if not available
pip install pytest

# Run with pytest
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/metatrain-refactor
python -m pytest tests/refactor_baseline/test_pet_model_baseline.py -v
```

## Verifying the Setup

Test that all dependencies are available:

```bash
python -c "import torch; import metatensor.torch; import metatomic.torch; from metatrain.pet import PET; print('All dependencies available!')"
```

## Running the Tests

Once the environment is set up:

```bash
cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/metatrain-refactor
python tests/refactor_baseline/test_pet_model_baseline.py
```

Expected output:
```
================================================================================
Running PET Model Baseline Tests
================================================================================

1. Testing training mode...
Saved X tensors to .../baseline_outputs/train_mode_baseline.pt

2. Testing evaluation mode...
Saved X tensors to .../baseline_outputs/eval_mode_baseline.pt

================================================================================
Baseline tests completed successfully!
Outputs saved to: .../baseline_outputs
================================================================================
```

## Troubleshooting

### ModuleNotFoundError: No module named 'torch'
- Ensure you have activated the correct conda/virtual environment
- Install PyTorch: `conda install pytorch -c pytorch`

### ModuleNotFoundError: No module named 'metatrain'
- Install metatrain in development mode: `pip install -e .`
- Ensure you're running from the repository root

### ImportError: cannot import name 'PET'
- Verify metatrain is properly installed
- Try reinstalling: `pip install -e . --force-reinstall --no-deps`

### CUDA out of memory
- The tests use small models but if OOM occurs, you can:
  - Reduce model dimensions in `get_minimal_hypers()`
  - Force CPU usage by modifying the test to use `torch.device('cpu')`
  - Close other GPU-using processes

## Next Steps

After successfully running the baseline tests:
1. Verify that `.pt` files are created in `baseline_outputs/`
2. Proceed with refactoring the PET model
3. Re-run the tests after refactoring
4. Compare outputs using the utilities in `tensor_utils.py`
