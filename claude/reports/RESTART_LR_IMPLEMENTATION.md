# Restart Learning Rate Implementation

## Overview

This implementation adds support for `restart_lr` parameter that allows resetting the learning rate and scheduler when restarting training from a checkpoint. This is useful when you want to continue training with a different learning rate schedule for the remaining epochs.

## Changes Made

### 1. Added `restart_lr` to TrainerHypers (`documentation.py`)

```python
restart_lr: Optional[float] = None
```

- Default: `None` (continues with saved scheduler state)
- When set: Uses this as the new base learning rate and recalculates the scheduler for remaining epochs

### 2. Updated `get_scheduler` function (`trainer.py`)

Added `restart_epoch` parameter to calculate scheduler based on remaining epochs:

```python
def get_scheduler(
    optimizer: torch.optim.Optimizer,
    train_hypers: TrainerHypers,
    steps_per_epoch: int,
    restart_epoch: Optional[int] = None,
) -> LambdaLR:
```

**Behavior:**
- `restart_epoch=None`: Full training schedule (num_epochs × steps_per_epoch)
- `restart_epoch=N`: Schedule from epoch N to num_epochs

### 3. Modified Optimizer & Scheduler Initialization (`trainer.py`)

The training loop now:

1. **Detects restart mode**: Checks if restarting and `restart_lr` is set
2. **Sets effective LR**: Uses `restart_lr` if provided, otherwise uses `learning_rate`
3. **Manages state loading**:
   - With `restart_lr`: Creates fresh optimizer/scheduler (no state loading)
   - Without `restart_lr`: Loads saved optimizer/scheduler states

4. **Calculates scheduler schedule**:
   - With `restart_lr`: Schedule computed for `(num_epochs - restart_epoch)` epochs
   - Without `restart_lr`: Full schedule or continue from saved state

### 4. Added `steps_per_epoch` Persistence

**Problem Fixed**: When switching between single GPU and distributed training, the dataloader length changes (due to `DistributedSampler`), causing the scheduler to have different `total_steps`.

**Solution**:
- Save `steps_per_epoch` in checkpoint
- Use saved value when recreating scheduler
- Ensures consistent LR schedule across training modes

**Files Modified**:
- `trainer.py`: Added `self.steps_per_epoch` field
- `trainer.py`: Save/load `steps_per_epoch` in checkpoint methods
- `checkpoints.py`: Added `trainer_update_v14_v15` upgrade function
- Checkpoint version: 14 → 15

## Usage Examples

### Example 1: Normal Restart (Continue Existing Schedule)

```yaml
# options.yaml
restart_from: model_5.ckpt
# restart_lr not specified - continues with saved scheduler state
```

**Behavior**: Training resumes from epoch 6 with the LR that would have been used at that point in the original schedule.

### Example 2: Restart with New Learning Rate

```yaml
# options.yaml
restart_from: model_5.ckpt
learning_rate: 1e-4
restart_lr: 5e-5      # New base LR for remaining epochs
warmup_fraction: 0.1  # Applied to remaining training
```

**Behavior**:
- Checkpoint shows epoch 5 completed
- Training restarts from epoch 6
- New scheduler calculated for epochs 6-10 (if num_epochs=10)
- Warmup: 10% of remaining steps (5 epochs × steps_per_epoch)
- Base LR: 5e-5 → cosine decay to 0

### Example 3: Extended Training with New LR

```yaml
# Original training: 10 epochs
# Now extend to 20 epochs with different LR

restart_from: model_10.ckpt
num_epochs: 20
restart_lr: 1e-5
warmup_fraction: 0.05
```

**Behavior**:
- Restarts from epoch 11
- Scheduler computed for 10 remaining epochs (11-20)
- Warmup for first 5% of remaining training
- Allows fine-tuning with lower LR in extended training

## Technical Details

### Scheduler Calculation

**Without restart_lr**:
```python
total_steps = num_epochs × steps_per_epoch
warmup_steps = warmup_fraction × total_steps
# Then load saved state to resume at correct step
```

**With restart_lr**:
```python
restart_epoch = checkpoint_epoch + 1
remaining_epochs = num_epochs - restart_epoch
total_steps = remaining_epochs × steps_per_epoch
warmup_steps = warmup_fraction × total_steps
# Starts fresh from step 0 of new schedule
```

### Distributed Training Compatibility

The `steps_per_epoch` persistence ensures:
- Train on single GPU, checkpoint, resume on multi-GPU: ✓
- Train on multi-GPU, checkpoint, resume on single GPU: ✓
- Scheduler uses consistent `total_steps` regardless of mode

### Logging

When using `restart_lr`, the log shows:
```
Restarting from epoch 5 with new learning rate: 5e-05
Base learning rate: 0.0001 (using restart_lr: 5e-05)
Scheduler configured for remaining 5 epochs (from epoch 6 to 10)
```

## Checkpoint Compatibility

- **Version 14 → 15**: Added `steps_per_epoch` field
- **Backward compatible**: Old checkpoints automatically upgraded
- **Forward compatible**: Missing `steps_per_epoch` defaults to `None` (computed from dataloader)

## Testing Recommendations

1. **Test normal restart**: Verify LR continues correctly
2. **Test restart_lr**: Verify new LR schedule is applied
3. **Test mode switching**: Single GPU ↔ Multi-GPU
4. **Test extended training**: Increase num_epochs with restart_lr
5. **Test warmup behavior**: Verify warmup in remaining epochs

## Notes

- `restart_lr` only affects restart mode (not finetune mode)
- Optimizer state is discarded when using `restart_lr` (starts fresh)
- `warmup_fraction` applies to remaining training, not total training
- Compatible with all other training hyperparameters (weight_decay, etc.)
