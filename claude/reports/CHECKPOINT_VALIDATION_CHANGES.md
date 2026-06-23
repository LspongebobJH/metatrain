# Checkpoint and Validation Logic Refactoring

## Summary

This document describes the refactoring of checkpoint and validation logic in the LLPR trainer to ensure they are tightly coupled as required.

## Key Requirement

**Validation and checkpointing are always coupled:**
- When validation runs, a checkpoint is saved
- When a checkpoint is saved, validation must have run first
- They are implemented in the same function to enforce this coupling

## Key Changes

### 1. New Hyperparameter: `validation_interval`

Added to [documentation.py](src/metatrain/llpr/documentation.py):

```python
validation_interval: Optional[int] = None
```

- **Purpose**: Controls step-wise validation and checkpointing within epochs
- **Behavior**: 
  - If `None` (default): Validation and checkpointing only happen at the **end of each epoch**
  - If set to integer N: Validation and checkpointing occur every N steps within each epoch, **in addition to** the end-of-epoch checkpoint

### 2. End-of-Epoch Behavior

**Important: Validation and checkpointing now happen at the END OF EVERY EPOCH** (not controlled by `checkpoint_interval`)

- Every epoch ends with validation + checkpoint
- Checkpoint name: `model_${epoch}.ckpt`

### 3. Step-wise Behavior (Optional)

If `validation_interval` is set:
- Validation and checkpointing occur every N steps within an epoch
- Checkpoint name: `model_${epoch}_${step}.ckpt`

### 4. Deprecated Parameters

The following parameters are now **DEPRECATED** and no longer used in training:

- `checkpoint_interval`: Previously controlled how often to save checkpoints at the end of epochs. Now checkpoints are saved at the end of **every** epoch.
- `best_model_metric`: Previously used to track and save the "best" model during training. Now all checkpoints are saved with their validation metrics, allowing you to select the best one post-training.

### 5. Removed "Best Model" Tracking

**Training no longer tracks the "best" model:**
- Removed all `best_model_state_dict`, `best_epoch`, `best_metric`, and `best_optimizer_state_dict` tracking during training
- All checkpoints are saved, and you can select the best one after training based on saved validation metrics
- The fields are kept in checkpoint structure for backward compatibility with old checkpoints (saved as `None`)
- When loading old checkpoints, these fields are loaded but ignored during training

### 6. Coupled Validation and Checkpointing

Created new method `validate_and_checkpoint()` in [trainer.py](src/metatrain/llpr/trainer.py):

- **Always coupled**: When validation runs, a checkpoint is saved
- **Never separated**: Checkpoints cannot be saved without validation
- **Naming convention**:
  - Mid-epoch checkpoints: `model_${epoch}_${step}.ckpt`
  - End-of-epoch checkpoints: `model_${epoch}.ckpt`

### 7. Refactored Training Loop

Modified the training loop in [trainer.py](src/metatrain/llpr/trainer.py):

#### Within-Epoch (Step-wise) - Optional:
```python
# Step counter tracks position within epoch
step += 1

# Step-wise validation and checkpointing (if validation_interval is set)
if validation_interval is not None and step % validation_interval == 0:
    finalized_val_info = self.validate_and_checkpoint(
        ...,
        epoch=epoch,
        step=step,  # Current step number
        ...
    )
```

#### End-of-Epoch - Always:
```python
# End-of-epoch validation and checkpointing (ALWAYS at the end of each epoch)
finalized_val_info = self.validate_and_checkpoint(
    ...,
    epoch=epoch,
    step=None,  # None indicates end-of-epoch
    ...
)
```

### 8. Cleaned Up Imports

Removed unused imports:
- `copy` module (no longer needed since we don't track best model)
- `get_selected_metric` from `metatrain.utils.metrics` (no longer needed)

## Checkpoint Naming Examples

### Scenario 1: No step-wise validation (`validation_interval=None`)
Training for 5 epochs produces:
- `model_1.ckpt` (end of epoch 1)
- `model_2.ckpt` (end of epoch 2)
- `model_3.ckpt` (end of epoch 3)
- `model_4.ckpt` (end of epoch 4)
- `model_5.ckpt` (end of epoch 5)

### Scenario 2: With step-wise validation (`validation_interval=100`)
Training for 2 epochs with 250 steps per epoch produces:
- `model_1_100.ckpt` (epoch 1, step 100)
- `model_1_200.ckpt` (epoch 1, step 200)
- `model_1.ckpt` (end of epoch 1)
- `model_2_100.ckpt` (epoch 2, step 100)
- `model_2_200.ckpt` (epoch 2, step 200)
- `model_2.ckpt` (end of epoch 2)

## Configuration Examples

### Example 1: Only end-of-epoch checkpoints (default)
```yaml
training:
  validation_interval: null  # No step-wise validation
```
- Validates and checkpoints at: end of each epoch (1, 2, 3, ...)
- Checkpoint names: `model_1.ckpt`, `model_2.ckpt`, `model_3.ckpt`, ...

### Example 2: Both step-wise and end-of-epoch checkpoints
```yaml
training:
  validation_interval: 100  # Validate every 100 steps
```
- Validates and checkpoints at:
  - Step 100, 200, 300, ... within each epoch
  - End of each epoch
- Checkpoint names: `model_1_100.ckpt`, `model_1_200.ckpt`, ..., `model_1.ckpt`, `model_2_100.ckpt`, ...

## Benefits

1. **Consistency**: Validation always accompanies checkpoint saving
2. **Reproducibility**: Every checkpoint has associated validation metrics
3. **Clear naming**: Distinction between mid-epoch and end-of-epoch checkpoints
4. **Flexibility**: Can configure both step-wise and epoch-wise checkpointing
5. **Simplicity**: One checkpoint per epoch guaranteed, with optional additional step-wise checkpoints
6. **No best model tracking**: All checkpoints saved, you choose the best one post-training
7. **Cleaner code**: Removed unused tracking logic and imports

## Migration Notes

### Checkpoint Interval
If you were using `checkpoint_interval` to control how often to save checkpoints:

**Before:**
```yaml
checkpoint_interval: 10  # Save checkpoint every 10 epochs
```

**After:**
- Checkpoints are now saved at the end of every epoch
- If you want fewer checkpoints, you can manually delete intermediate ones or adjust your training to use fewer epochs
- The `checkpoint_interval` parameter is still present for backward compatibility but has no effect

### Best Model Selection
If you were relying on automatic "best model" selection:

**Before:**
- Training automatically tracked and saved the best model based on `best_model_metric`
- The final checkpoint contained `best_model_state_dict` with the best model weights

**After:**
- All checkpoints are saved with their validation metrics
- After training, review the validation metrics and load the checkpoint with the best metric
- Example: If `model_5.ckpt` has the lowest validation loss, use that checkpoint for inference
- Old checkpoints with `best_model_state_dict` can still be loaded for inference

## Backward Compatibility

### Loading Old Checkpoints
- Old checkpoints with `best_model_state_dict` and other best_* fields can still be loaded
- The fields are loaded into the trainer but not used during training
- For inference, old checkpoints work exactly as before

### New Checkpoints
- New checkpoints save `best_*` fields as `None` for compatibility
- The checkpoint structure remains unchanged, so old code can still load new checkpoints

