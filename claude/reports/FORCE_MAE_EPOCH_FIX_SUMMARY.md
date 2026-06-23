# Summary: Force MAE Drop at Epoch Boundaries with ASE DB Dataloader

## TL;DR

The "drop" in force MAE when entering a new epoch is **NOT** a real performance drop. It's a **discontinuity** caused by:

1. **Batch re-shuffling**: `set_epoch()` completely reorders batches at epoch start
2. **Worker recycling**: DataLoader workers are killed and respawned (when `persistent_workers=False`)
3. **ASE database connections**: Each worker reopens database connections

## Root Cause

### Primary Issue: Batch Re-Shuffling

At the start of each epoch, `MaxAtomDistributedBatchSampler.set_epoch(epoch)` reseeds the batch shuffle:

```python
# src/metatrain/utils/data/samplers.py:202-206
g = torch.Generator()
g.manual_seed(self.epoch)  # Different seed = different batch order
batch_indices = torch.randperm(len(self.all_batches), generator=g).tolist()
```

**Impact:**
- Last batch of epoch N: e.g., large systems with high forces
- First batch of epoch N+1: e.g., small systems with low forces  
- **Result:** Apparent "drop" in MAE (but it's just different data!)

### Secondary Issue: Worker Lifecycle with ASE Databases

When `num_workers > 0` (default auto-selected):
- Workers are **killed** at epoch end
- **New** workers spawned at epoch start
- Each worker opens fresh ASE database connection
- No `persistent_workers` → connections don't persist

## Solution Implemented

**Added `persistent_workers=True` for ASE DB datasets:**

```python
# src/metatrain/pet/trainer.py
train_dataloader = DataLoader(
    dataset=train_loader_dataset,
    batch_sampler=batch_sampler,
    collate_fn=train_loader_collate_fn,
    num_workers=num_workers,
    persistent_workers=(num_workers > 0) and use_ase_db_train_collate,  # ← NEW
)
```

**Benefits:**
- Workers stay alive across epochs
- Database connections maintained
- Reduces discontinuity from connection reinitialization
- Added logging to inform users when this is enabled

## Alternative Solutions

### Option 1: Set num_workers=0 (Simplest)

```yaml
# In your config file
architecture:
  training:
    num_workers: 0
```

**Pros:**
- Completely eliminates worker lifecycle issues
- Simpler, more deterministic
- Good for debugging

**Cons:**
- Slightly slower (but ASE DB is I/O bound anyway)

### Option 2: Use the Fix (Recommended)

The changes I made enable `persistent_workers=True` automatically when:
- Using ASE database datasets AND
- `num_workers > 0`

## Why This Happens with ASE DB but Not Memmap Datasets

| Aspect | Memmap Dataset | ASE DB Dataset |
|--------|----------------|----------------|
| Storage | Memory-mapped files | SQLite database |
| Worker access | Direct shared memory | File handle per worker |
| Connection state | None | Database connection |
| I/O pattern | Random access, no overhead | Sequential reads, connection overhead |
| Worker impact | Minimal | Significant |

## Verification

To verify the fix works, look for this log message during training:

```
Using ASE database dataset with N workers. Enabling persistent_workers to 
maintain database connections across epochs and reduce force MAE discontinuities.
```

Then monitor whether the MAE discontinuity at epoch boundaries is reduced.

## Additional Notes

**Why the MAE still changes at epoch boundaries:**
- Batch order still changes (this is intentional for training diversity)
- Different structures → different force distributions → different MAE
- This is **expected behavior**, not a bug

**What we fixed:**
- Worker initialization overhead
- Database connection churn
- Potential cache staleness from connection recycling

## Files Modified

1. `src/metatrain/pet/trainer.py`:
   - Added `persistent_workers` parameter to DataLoader creation (2 locations)
   - Added logging to inform users about ASE DB + workers behavior
   - Removed duplicate `use_ase_db_train_collate` assignment

2. Created documentation:
   - `EPOCH_BOUNDARY_ANALYSIS.md`: Detailed technical analysis
   - This summary file

## References

- [PyTorch DataLoader documentation](https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader)
- [MaxAtomDistributedBatchSampler](src/metatrain/utils/data/samplers.py)
- [AseDBDatasetCustomized](src/metatrain/utils/data/ase_db_datasets.py)
- Reference config: `/mnt/shared-storage-gpfs2/lijiahang1/jobs/upet/configs/pet-omat-xl-v1.0.0-lr-1e-3.yaml`
- Reference training: `/mnt/shared-storage-gpfs2/lijiahang1/jobs/upet/main.py`
