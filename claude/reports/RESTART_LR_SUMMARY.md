# Summary: Restart LR Implementation

## Implementation Complete

I've successfully implemented the `restart_lr` feature that allows you to specify a new learning rate when restarting training from a checkpoint. The scheduler will be recalculated for the remaining epochs.

## Key Changes

### 1. **New Hyperparameter**: `restart_lr` (Optional[float], default: None)
   - Location: `src/metatrain/pet/documentation.py`
   - When None: Continue with saved scheduler state (original behavior)
   - When set: Use as new base LR and recalculate scheduler for remaining epochs

### 2. **Scheduler Function Enhanced**: `get_scheduler()`
   - Location: `src/metatrain/pet/trainer.py`
   - New parameter: `restart_epoch` (Optional[int])
   - Calculates total_steps based on:
     - Full schedule: `num_epochs × steps_per_epoch`
     - Restart mode: `(num_epochs - restart_epoch) × steps_per_epoch`

### 3. **Optimizer & Scheduler Initialization Logic Updated**
   - Location: `src/metatrain/pet/trainer.py`, in `train()` method
   - Detects restart mode: `self.epoch is not None and restart_lr is not None`
   - Sets effective LR: `restart_lr` if restarting, else `learning_rate`
   - Conditionally loads state dicts: Only if NOT using restart_lr
   - Creates scheduler with appropriate `restart_epoch` value

### 4. **Fixed Distributed Training Bug**: `steps_per_epoch` persistence
   - **Bug**: Scheduler had different `total_steps` when switching between single GPU and distributed modes
   - **Fix**: Save and restore `steps_per_epoch` in checkpoints
   - Files: `trainer.py` (save/load), `checkpoints.py` (upgrade function)
   - Checkpoint version: 14 → 15

## Usage Example

```yaml
# Original training
num_epochs: 10
learning_rate: 1e-3
warmup_fraction: 0.1

# After checkpoint at epoch 5, restart with new LR
restart_from: model_5.ckpt
num_epochs: 10
learning_rate: 1e-3      # Original LR (for reference)
restart_lr: 5e-4         # NEW: Reset scheduler with this LR
warmup_fraction: 0.1     # Applied to remaining 5 epochs
```

**Result**:
- Restarts from epoch 6
- New scheduler for epochs 6-10 (5 remaining epochs)
- Warmup: 10% of (5 × steps_per_epoch) steps
- LR schedule: 5e-4 → cosine decay → 0

## What Happens With restart_lr

1. **Optimizer**: Created fresh with `restart_lr`, state dict NOT loaded
2. **Scheduler**: Created with `restart_epoch = checkpoint_epoch + 1`
3. **Total steps**: Computed as `(num_epochs - restart_epoch) × steps_per_epoch`
4. **Warmup**: Applied to first `warmup_fraction` of remaining steps
5. **Logging**: Shows restart epoch, new LR, and remaining epochs

## What Happens Without restart_lr (Original Behavior)

1. **Optimizer**: Created with `learning_rate`, state dict loaded from checkpoint
2. **Scheduler**: Created with full schedule, state dict loaded from checkpoint
3. **LR continues**: From where it left off in the original schedule

## Backward Compatibility

- Old checkpoints (v14): Automatically upgraded to v15
- Missing `steps_per_epoch`: Defaults to None, computed from dataloader
- No breaking changes: Default behavior unchanged

## Files Modified

1. `src/metatrain/pet/documentation.py` - Added restart_lr hyperparameter
2. `src/metatrain/pet/trainer.py` - Enhanced scheduler, restart logic, steps_per_epoch
3. `src/metatrain/pet/checkpoints.py` - Added trainer_update_v14_v15 upgrade function

## Testing Checklist

- [ ] Normal restart (no restart_lr): LR continues correctly
- [ ] Restart with restart_lr: New LR schedule applied
- [ ] Single GPU → Multi-GPU restart: Scheduler consistent
- [ ] Multi-GPU → Single GPU restart: Scheduler consistent  
- [ ] Extended training (increase num_epochs): Works with restart_lr
- [ ] Warmup behavior: Applies to remaining epochs only
