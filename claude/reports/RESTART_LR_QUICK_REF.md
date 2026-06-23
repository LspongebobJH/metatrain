# Quick Reference: restart_lr Usage

## Basic Usage

### Continue with Original Schedule (Default)
```yaml
restart_from: model_5.ckpt
# No restart_lr specified → continues where it left off
```

### Reset Learning Rate for Remaining Epochs
```yaml
restart_from: model_5.ckpt
restart_lr: 5e-4
# New LR schedule computed for remaining epochs
```

## Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `restart_lr` | New base learning rate when restarting | `None` (continue) |
| `learning_rate` | Original/base learning rate | `1e-4` |
| `warmup_fraction` | Fraction of steps for warmup | `0.01` |
| `num_epochs` | Total epochs (including completed) | Required |

## How It Works

### Without restart_lr
```
Checkpoint: Epoch 5 completed, LR was 0.00082
Restart:    Continue from epoch 6, LR continues at 0.00075 (from saved state)
```

### With restart_lr
```
Checkpoint: Epoch 5 completed
Restart:    epoch 6 with NEW schedule:
  - Base LR: restart_lr = 5e-4
  - Remaining: 4 epochs (6, 7, 8, 9)
  - Total steps: 4 × steps_per_epoch
  - Warmup: warmup_fraction × total_steps
  - Schedule: 5e-4 → cosine decay → 0
```

## Distributed Training Fix

The implementation also fixes a bug where the learning rate was incorrect when switching between single GPU and distributed training modes.

**Now works correctly**:
- Train on single GPU → restart on multi-GPU ✓
- Train on multi-GPU → restart on single GPU ✓

## Examples

### Example 1: Fine-tune Last Few Epochs
```yaml
# Original training stopped at epoch 7
restart_from: model_7.ckpt
num_epochs: 10
restart_lr: 1e-5          # Lower LR for fine-tuning
warmup_fraction: 0.0      # No warmup needed
```

### Example 2: Extend Training Beyond Original num_epochs
```yaml
# Original: 10 epochs, training completed
restart_from: model_10.ckpt
num_epochs: 15            # Extend by 5 epochs
restart_lr: 5e-5
warmup_fraction: 0.1      # 10% warmup of 5 epochs
```

### Example 3: Recover from High LR
```yaml
# Training at epoch 3 with LR too high (loss exploding)
restart_from: model_2.ckpt  # Use earlier checkpoint
num_epochs: 10
restart_lr: 1e-4            # Lower LR
warmup_fraction: 0.2        # More warmup
```

## When to Use restart_lr

✅ **Use restart_lr when**:
- You want to fine-tune with a different learning rate
- You're extending training beyond original num_epochs
- You need to recover from bad LR settings
- You want to experiment with different LR schedules

❌ **Don't use restart_lr when**:
- You just want to continue training normally
- The original LR schedule was working well
- You want the LR to continue from where it left off

## Logging Output

When using `restart_lr`, you'll see:
```
Restarting from epoch 5 with new learning rate: 0.0005
Base learning rate: 0.001 (using restart_lr: 0.0005)
Scheduler configured for remaining 5 epochs (from epoch 6 to 10)
```

Without `restart_lr`:
```
Base learning rate: 0.001
```

## Implementation Details

- Checkpoint version: 14 → 15
- New field saved: `steps_per_epoch`
- Backward compatible: Old checkpoints auto-upgraded
- Files modified:
  - `src/metatrain/pet/documentation.py`
  - `src/metatrain/pet/trainer.py`
  - `src/metatrain/pet/checkpoints.py`
