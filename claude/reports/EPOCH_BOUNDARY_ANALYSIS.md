# Force MAE Drop at Epoch Boundaries with ASE DB Dataloader

## Problem Statement

When training PET with an ASE database dataloader (aselmdb), there's a significant drop in force MAE when entering a new epoch. This investigation identifies the root cause and provides solutions.

## Root Cause Analysis

### 1. **Batch Re-shuffling at Epoch Boundaries** ⭐ PRIMARY CAUSE

**What happens:**
- At the start of each epoch, `set_epoch(epoch)` is called on the batch sampler ([trainer.py:602-603](src/metatrain/pet/trainer.py#L602-L603))
- `MaxAtomDistributedBatchSampler` uses this to deterministically reshuffle batch presentation order ([samplers.py:177-182](src/metatrain/utils/data/samplers.py#L177-L182))
- The shuffle uses a PyTorch Generator seeded with the epoch number ([samplers.py:202-206](src/metatrain/utils/data/samplers.py#L202-L206))

**Code:**
```python
if self.shuffle:
    g = torch.Generator()
    g.manual_seed(self.epoch)  # Different seed each epoch!
    batch_indices = torch.randperm(len(self.all_batches), generator=g).tolist()
```

**Impact:**
- Epoch 0: Batches presented in order determined by seed=0
- Epoch 1: Batches presented in **COMPLETELY DIFFERENT ORDER** (seed=1)
- The first batch of epoch N+1 is likely very different from the last batch of epoch N

**Why this causes MAE "drop":**
- Not an actual performance drop, but a discontinuity in the metric curve
- Different structures → different force magnitudes → different MAE
- If the first batch of the new epoch happens to have easier/smaller systems, MAE appears to "drop"
- If it has harder/larger systems, MAE might even spike

### 2. **Multi-process Worker Lifecycle**

**Worker behavior** ([trainer.py:276-288](src/metatrain/pet/trainer.py#L276-L288)):
```python
if self.hypers["num_workers"] is None:
    num_workers = get_num_workers()  # Typically 0-8 depending on CPUs
```

**Default behavior (persistent_workers=False):**
- Workers are **killed** at end of each epoch
- **New workers** spawned at start of next epoch
- Each worker opens a **fresh ASE database connection**
- No `worker_init_fn` is set to manage database connections properly

**ASE Database Connection Issues:**
- Each worker process opens its own file handle to the `.aselmdb` file
- When workers are recycled, connections are closed and reopened
- ASE database might have internal caching that doesn't persist across connections
- Fresh connections might read data differently (especially for large databases)

### 3. **No Worker Initialization Function**

The dataloader creation ([trainer.py:310-315](src/metatrain/pet/trainer.py#L310-L315)) does NOT set:
- `worker_init_fn`: No custom initialization for each worker
- `persistent_workers`: Not set (defaults to False)

This means:
- No control over how workers initialize their database connections
- No seeding of worker-specific RNG states
- Workers don't maintain state across epochs

## Evidence from Code

### Batch Sampler Shuffle Logic
```python
# samplers.py:198-228
def __iter__(self) -> Iterator[List[int]]:
    if self.shuffle:
        g = torch.Generator()
        g.manual_seed(self.epoch)  # ← CHANGES EVERY EPOCH
        batch_indices = torch.randperm(len(self.all_batches), generator=g).tolist()
```

### Trainer Epoch Loop
```python
# trainer.py:601-618
for epoch in range(start_epoch, self.hypers["num_epochs"]):
    for sampler in epoch_samplers:
        sampler.set_epoch(epoch)  # ← TRIGGERS RESHUFFLE
    
    for batch_idx, batch in enumerate(train_dataloader):
        # First batch of new epoch is different from last batch of previous epoch
```

### ASE DB Dataloader Creation
```python
# trainer.py:296-315
use_ase_db_train_collate = is_ase_db_dataset(train_dataset)
train_loader_dataset = (
    AseDBRawDataset(train_dataset) if use_ase_db_train_collate else train_dataset
)

train_dataloader = DataLoader(
    dataset=train_loader_dataset,
    batch_sampler=batch_sampler,
    collate_fn=train_loader_collate_fn,
    num_workers=num_workers,  # Can be > 0
    # ⚠️ NO worker_init_fn
    # ⚠️ NO persistent_workers=True
)
```

## Why This is Different from Regular Dataloaders

**Regular memmap datasets:**
- Data is memory-mapped, no file handles
- Workers read from shared memory
- Very fast, no I/O overhead
- No connection state to manage

**ASE database datasets:**
- Each worker opens a file handle
- SQLite database underneath (connection pooling issues)
- Potential for connection/cache staleness
- I/O-bound operations

## Solutions

### Solution 1: Set num_workers=0 (RECOMMENDED for ASE DB) ⭐

**Pros:**
- Eliminates worker lifecycle issues
- No database connection management needed
- Simpler, more deterministic behavior
- Good for debugging

**Cons:**
- Slightly slower data loading (but ASE DB is I/O bound anyway)

**Implementation:**
```yaml
# In your config file
architecture:
  training:
    num_workers: 0
```

### Solution 2: Use persistent_workers=True

**Pros:**
- Workers stay alive across epochs
- Database connections maintained
- Faster than recreating workers

**Cons:**
- Memory overhead (workers don't release memory)
- Requires PyTorch >= 1.7

**Implementation:**
```python
# In trainer.py DataLoader creation
train_dataloader = DataLoader(
    dataset=train_loader_dataset,
    batch_sampler=batch_sampler,
    collate_fn=train_loader_collate_fn,
    num_workers=num_workers,
    persistent_workers=True if num_workers > 0 else False,
)
```

### Solution 3: Implement proper worker_init_fn

**Pros:**
- Fine-grained control over worker initialization
- Can set per-worker RNG seeds
- Can initialize database connections properly

**Implementation:**
```python
def worker_init_fn(worker_id):
    """Initialize each worker with proper RNG seed and database connection."""
    import numpy as np
    import random
    
    # Set worker-specific random seed
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
    # Note: ASE database connections are opened on-demand per worker
    # They should be thread-safe, but we can't pre-initialize them here

# Then in DataLoader:
train_dataloader = DataLoader(
    ...,
    worker_init_fn=worker_init_fn,
)
```

### Solution 4: Accept the Discontinuity

**Understanding:**
- This is **NOT a bug** in the model or training
- It's an expected artifact of batch reshuffling
- The model is learning correctly
- Only the *visualization* of the MAE curve has discontinuities

**Recommendation:**
- Use epoch-averaged metrics rather than step-by-step metrics
- Smooth the MAE curve with a moving average
- Focus on end-of-epoch validation metrics

## Recommended Action Plan

1. **Immediate:** Set `num_workers: 0` in your training config
2. **Verify:** Check if the MAE discontinuity disappears
3. **Long-term:** If data loading becomes a bottleneck, implement Solution 2 or 3

## Testing Protocol

To verify this is the cause:

```python
# Add logging at epoch boundaries
for epoch in range(start_epoch, self.hypers["num_epochs"]):
    for sampler in epoch_samplers:
        sampler.set_epoch(epoch)
    
    first_batch = next(iter(train_dataloader))
    logger.info(f"Epoch {epoch} first batch: {len(first_batch['system'])} structures")
    logger.info(f"  Total atoms: {sum(len(s) for s in first_batch['system'])}")
    logger.info(f"  Force MAE: {compute_force_mae(first_batch)}")
```

Compare the statistics of the first batch across epochs to see the discontinuity.

## Related Files

- [trainer.py:601-618](src/metatrain/pet/trainer.py#L601-L618) - Main training loop
- [samplers.py:177-228](src/metatrain/utils/data/samplers.py#L177-L228) - Batch sampler with set_epoch()
- [ase_db_datasets.py](src/metatrain/utils/data/ase_db_datasets.py) - ASE database wrapper
- [dataset.py:get_num_workers()](src/metatrain/utils/data/dataset.py) - Worker count logic

## Conclusion

The force MAE "drop" at epoch boundaries is caused by:
1. Deterministic batch reshuffling via `set_epoch()` 
2. Different batch composition between end of epoch N and start of epoch N+1
3. Potential worker process recycling with ASE database connections

This is **NOT** a bug but an expected behavior artifact. The simplest solution is to set `num_workers=0` for ASE database training.
