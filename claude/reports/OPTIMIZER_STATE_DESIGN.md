# Design Decision: Optimizer State with restart_lr

## Question
When using `restart_lr` to change the learning rate on restart, should we load the optimizer state dict (momentum buffers, adaptive LR info) from the checkpoint?

## Answer: YES - Load Optimizer State

### Reasoning

The optimizer state contains valuable information that improves optimization, **independent of the base learning rate**:

1. **First moment estimates (momentum)**: Accumulated gradient history that stabilizes training
2. **Second moment estimates (RMSProp/Adam)**: Per-parameter adaptive learning rate adjustments  
3. **Step counts**: Used by some optimizers for learning rate scheduling

These are **optimization state**, not configuration. Changing the base LR doesn't invalidate them.

### Implementation

```python
# 1. Create optimizer with NEW learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=restart_lr)

# 2. Load optimizer state dict (contains OLD learning rate + momentum buffers)
optimizer.load_state_dict(self.optimizer_state_dict)

# 3. Override the LR that was restored from state dict
for param_group in optimizer.param_groups:
    param_group['lr'] = restart_lr

# Result: New LR + preserved momentum buffers
```

### What Gets Preserved

| Component | Preserved? | Why |
|-----------|------------|-----|
| Momentum buffers (`exp_avg`) | ✅ Yes | Stabilizes optimization |
| Adaptive LR terms (`exp_avg_sq`) | ✅ Yes | Per-parameter scaling |
| Step count | ✅ Yes | Used by optimizer internally |
| Base learning rate | ❌ No | Explicitly set to `restart_lr` |

### Example: Adam Optimizer State

```python
# Checkpoint contains:
state_dict = {
    'state': {
        0: {'step': 5000, 'exp_avg': [...], 'exp_avg_sq': [...]},
        1: {'step': 5000, 'exp_avg': [...], 'exp_avg_sq': [...]},
        ...
    },
    'param_groups': [{'lr': 0.001, 'betas': (0.9, 0.999), ...}]
}

# After load_state_dict + LR override:
# - step, exp_avg, exp_avg_sq: PRESERVED (good!)
# - lr in param_groups: OVERRIDDEN to restart_lr (intended!)
```

### Benefits

1. **Smoother convergence**: Momentum from previous training carries over
2. **Better adaptive scaling**: Per-parameter LR adjustments are preserved
3. **Consistent with fine-tuning practice**: Standard to preserve optimizer state when changing LR

### Alternative Considered (Rejected)

**Don't load optimizer state when using restart_lr:**
- ❌ Loses momentum information
- ❌ Resets per-parameter adaptive scaling
- ❌ Causes "cold start" in optimization
- ❌ May cause training instability or slower convergence

## Comparison: With vs Without Optimizer State

### Scenario: Restart at epoch 5 with restart_lr=1e-4

#### WITH optimizer state (our implementation):
```
Epoch 5 checkpoint:
  - Momentum: [accumulated from epochs 0-5]
  - Adaptive scales: [learned from epochs 0-5]
  
Restart at epoch 6:
  - LR: 1e-4 (NEW)
  - Momentum: [preserved] (GOOD)
  - Adaptive scales: [preserved] (GOOD)
  - Training continues smoothly
```

#### WITHOUT optimizer state (rejected):
```
Epoch 5 checkpoint:
  - Momentum: [accumulated from epochs 0-5]
  
Restart at epoch 6:
  - LR: 1e-4 (NEW)
  - Momentum: ZERO (BAD - cold start)
  - Adaptive scales: RESET (BAD - loses per-param info)
  - Training may be unstable initially
```

## Scheduler State

**Scheduler state is NOT loaded** when using `restart_lr`, which is correct because:
- The scheduler needs to be recomputed for remaining epochs
- Total steps changes (remaining epochs instead of full training)
- Warmup should restart

## Code Location

File: `src/metatrain/pet/trainer.py`, lines 431-448

```python
# Load optimizer state dict (preserves momentum buffers even when changing LR)
if self.optimizer_state_dict is not None:
    if not (model.module if is_distributed else model).has_new_targets:
        optimizer.load_state_dict(self.optimizer_state_dict)
        
        # Override the LR after loading (since load_state_dict restores old LR)
        if restart_lr:
            for param_group in optimizer.param_groups:
                param_group['lr'] = effective_lr
```

## Conclusion

Loading optimizer state when using `restart_lr` is the correct design because:
1. Momentum and adaptive LR info improve optimization
2. These are independent of the base learning rate
3. This is standard practice in fine-tuning
4. PyTorch makes it easy to override the LR after loading

The key insight: **Learning rate is a hyperparameter**, but **optimizer state is training progress** that should be preserved.
