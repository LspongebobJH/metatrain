# PET Trainer: Checkpoint and Validation Logic Changes

## Summary

This document describes the changes made to the PET trainer to ensure validation and checkpointing are tightly coupled, with support for optional step-wise checkpointing.

## Key Requirement

**Validation and checkpointing are always coupled:**
- When validation runs, a checkpoint is saved
- When a checkpoint is saved, validation must have run first
- They are implemented in the same function to enforce this coupling

## Changes Made

### 1. New Hyperparameter: `validation_interval`

Added to [pet/documentation.py](src/metatrain/pet/documentation.py):

```python
validation_interval: Optional[int] = None
```

- **Purpose**: Controls step-wise validation and checkpointing within epochs
- **Behavior**: 
  - If `None` (default): Validation and checkpointing only happen at the **end of each epoch** (existing behavior)
  - If set to integer N: Validation and checkpointing occur every N steps within each epoch, **in addition to** the end-of-epoch checkpoint

### 2. End-of-Epoch Behavior (Unchanged)

The PET trainer already validated and checkpointed at the end of every epoch, so this behavior is preserved:

- Every epoch ends with validation + checkpoint
- Checkpoint name: `model_${epoch}.ckpt`

### 3. New Step-wise Behavior (Optional)

If `validation_interval` is set:
- Validation and checkpointing occur every N steps within an epoch
- Checkpoint name: `model_${epoch}_${step}.ckpt`
- `self.step` is a global step counter that increments across all epochs

### 4. Refactored Code

Created new method `validate_and_checkpoint()` in [pet/trainer.py](src/metatrain/pet/trainer.py):

- **Always coupled**: When validation runs, a checkpoint is saved
- **Never separated**: Checkpoints cannot be saved without validation
- **Naming convention**:
  - Mid-epoch checkpoints: `model_${epoch}_${step}.ckpt` (where step is global step counter)
  - End-of-epoch checkpoints: `model_${epoch}.ckpt`

### 5. Refactored Training Loop

Modified the training loop in [pet/trainer.py](src/metatrain/pet/trainer.py):

#### Within-Epoch (Step-wise) - Optional:
```python
# Global step counter (across all epochs)
self.step += 1

# Step-wise validation and checkpointing (if validation_interval is set)
if validation_interval is not None and self.step % validation_interval == 0:
    validate_and_checkpoint(epoch, self.step)
```

#### End-of-Epoch - Always:
```python
# End-of-epoch validation and checkpointing (ALWAYS at the end of each epoch)
validate_and_checkpoint(epoch, None)
```

## Checkpoint Naming Examples

### Scenario 1: No step-wise validation (`validation_interval=None`)
Training for 5 epochs produces:
- `model_0.ckpt` (end of epoch 0)
- `model_1.ckpt` (end of epoch 1)
- `model_2.ckpt` (end of epoch 2)
- `model_3.ckpt` (end of epoch 3)
- `model_4.ckpt` (end of epoch 4)

### Scenario 2: With step-wise validation (`validation_interval=100`)
Training for 2 epochs with 250 steps per epoch produces (assuming starting from step 0):
- `model_0_100.ckpt` (epoch 0, global step 100)
- `model_0_200.ckpt` (epoch 0, global step 200)
- `model_0.ckpt` (end of epoch 0)
- `model_1_350.ckpt` (epoch 1, global step 350)
- `model_1_450.ckpt` (epoch 1, global step 450)
- `model_1.ckpt` (end of epoch 1)

Note: `self.step` is a **global** step counter that increments across epochs, not per-epoch.

## Configuration Examples

### Example 1: Only end-of-epoch checkpoints (default, existing behavior)
```yaml
training:
  validation_interval: null  # No step-wise validation
```
- Validates and checkpoints at: end of each epoch (0, 1, 2, ...)
- Checkpoint names: `model_0.ckpt`, `model_1.ckpt`, `model_2.ckpt`, ...

### Example 2: Both step-wise and end-of-epoch checkpoints
```yaml
training:
  validation_interval: 100  # Validate every 100 global steps
```
- Validates and checkpoints at:
  - Every 100 global steps (step 100, 200, 300, ...)
  - End of each epoch
- Checkpoint names include global step: `model_0_100.ckpt`, `model_0_200.ckpt`, ..., `model_0.ckpt`, `model_1_350.ckpt`, ...

## Benefits

1. **Consistency**: Validation always accompanies checkpoint saving
2. **Reproducibility**: Every checkpoint has associated validation metrics
3. **Clear naming**: Distinction between mid-epoch and end-of-epoch checkpoints
4. **Flexibility**: Can configure both step-wise and epoch-wise checkpointing
5. **Backward compatible**: Default behavior unchanged (end-of-epoch only)
6. **Global step tracking**: Step counter persists across epochs for better tracking

## Migration Notes

### No Breaking Changes

The default behavior is unchanged:
- Without `validation_interval`, validation and checkpointing happen at end of each epoch only
- Existing configs work without modification
- New parameter is optional

### Adding Step-wise Checkpointing

To add step-wise validation/checkpointing:
```yaml
training:
  validation_interval: 100  # Validate and checkpoint every 100 steps
```

Note: The step counter (`self.step`) is global and persists across epochs, so if you train for multiple epochs, the step numbers will continue incrementing.
