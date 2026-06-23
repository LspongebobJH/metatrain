# Quick Reference: Epoch Boundary Force MAE Issue

## Problem
Force MAE shows discontinuities (apparent "drops") when entering new epochs during training with ASE database (aselmdb) dataloader.

## Root Cause
1. **Batch re-shuffling**: Different batch order each epoch (by design)
2. **Worker recycling**: Workers killed/respawned without persistent connections
3. **Different structures**: First batch of new epoch has different characteristics

## Is This a Bug?
**No.** The apparent "drop" is:
- ✅ Expected behavior from batch shuffling
- ✅ Amplified by worker/connection churn
- ❌ NOT a real performance improvement
- ❌ NOT model quality degradation

## Solutions

### Quick Fix (Recommended)
**Already implemented in this codebase:**
- `persistent_workers=True` automatically enabled for ASE DB + multi-worker
- No config changes needed
- Look for log message confirming it's enabled

### Alternative: Disable Workers
Add to your config:
```yaml
architecture:
  training:
    num_workers: 0
```

## Verification

**Look for this log message:**
```
Using ASE database dataset with N workers. Enabling persistent_workers to 
maintain database connections across epochs and reduce force MAE discontinuities.
```

## Key Insights

**Why ASE DB is different:**
- Regular memmap: No connections, no overhead
- ASE DB: File handles + SQLite connections per worker

**Why batch order changes:**
```python
# Intentional for training diversity
sampler.set_epoch(epoch)  # New seed → new batch order
```

**What "drop" really means:**
- Last batch epoch N: Hard structures, high MAE
- First batch epoch N+1: Easy structures, low MAE
- = Discontinuity in metric curve (not performance)

## Files Changed
- `src/metatrain/pet/trainer.py`: Added persistent_workers support

## Documentation
- `FORCE_MAE_EPOCH_FIX_SUMMARY.md`: Complete summary
- `EPOCH_BOUNDARY_ANALYSIS.md`: Detailed technical analysis  
- `VISUAL_EXPLANATION.md`: Visual diagrams and examples
- This file: Quick reference

## Need More Info?
See the detailed documentation files listed above.
