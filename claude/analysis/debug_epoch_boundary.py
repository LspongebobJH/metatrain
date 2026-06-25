#!/usr/bin/env python3
"""
Investigate force MAE drop at epoch boundaries with AseDB dataloader.

This script analyzes potential causes:
1. Batch sampler shuffling behavior at set_epoch()
2. Data loading consistency across epochs
3. Database connection state
4. Worker process initialization
"""

import sys
sys.path.insert(0, 'src')

import torch
import numpy as np
from pathlib import Path

# Load configuration
import yaml
config_path = "/mnt/shared-storage-gpfs2/lijiahang1/jobs/upet/configs/pet-omat-xl-v1.0.0-lr-1e-3.yaml"

print("="*80)
print("Investigating ASE DB dataloader epoch boundary behavior")
print("="*80)

with open(config_path) as f:
    config = yaml.safe_load(f)

print(f"\nTraining config:")
print(f"  Dataset: {config['training_set']['systems']['read_from']}")
print(f"  Batch size: {config['architecture']['training']['batch_size']}")
print(f"  Distributed: {config['architecture']['training']['distributed']}")
print(f"  Num epochs: {config['architecture']['training']['num_epochs']}")

# Check if num_workers is set
num_workers = config['architecture']['training'].get('num_workers', 'not set')
print(f"  Num workers: {num_workers}")

print("\n" + "="*80)
print("HYPOTHESIS 1: Batch sampler re-shuffling at epoch boundaries")
print("="*80)
print("""
When set_epoch() is called at the start of each epoch, MaxAtomDistributedBatchSampler
reshuffles the batch presentation order using a Generator seeded with the epoch number.

This means:
- Epoch 0: batches presented in order determined by seed=0
- Epoch 1: batches presented in order determined by seed=1 (DIFFERENT ORDER)

If the first batch of epoch 1 happens to be significantly different in character
(e.g., different atomic species, different force magnitudes, different system sizes)
from the last batch of epoch 0, this could cause an apparent "drop" in force MAE.
""")

print("\n" + "="*80)
print("HYPOTHESIS 2: Database connection/caching issues")
print("="*80)
print("""
AseDBDatasetCustomized from fairchem uses an ASE database connection. Potential issues:

1. **Database file handle exhaustion**: If using num_workers > 0, each worker process
   opens its own database connection. At epoch boundaries, if workers are not properly
   initialized or connections are not properly closed/reopened, stale data could be read.

2. **Caching behavior**: ASE database might cache metadata or structure data. If this
   cache is not properly invalidated between epochs, workers might serve stale data.

3. **Worker process lifecycle**: PyTorch dataloaders with num_workers > 0 can recycle
   or restart workers. If worker_init_fn is not set properly, workers might have
   inconsistent RNG states or database connections across epochs.

Recommendation: Check if num_workers > 0 and if there's a worker_init_fn set.
""")

print(f"\nCurrent num_workers setting: {num_workers}")
if num_workers != 0 and num_workers != 'not set':
    print("⚠️  WARNING: num_workers > 0 detected!")
    print("   This can cause issues with ASE database connections across epochs.")
    print("   Each worker opens its own database connection, and these connections")
    print("   may not be properly managed across epoch boundaries.")

print("\n" + "="*80)
print("HYPOTHESIS 3: set_epoch() timing and data staleness")
print("="*80)
print("""
Looking at trainer.py lines 601-603:

```python
for epoch in range(start_epoch, self.hypers["num_epochs"]):
    for sampler in epoch_samplers:
        sampler.set_epoch(epoch)
```

set_epoch() is called BEFORE iterating through the dataloader for that epoch.
This should be correct behavior. However, if there are multiple samplers and they
get different epoch seeds, or if the dataloader iterator is created BEFORE set_epoch()
is called, stale shuffle state could be used.
""")

print("\n" + "="*80)
print("HYPOTHESIS 4: Force scaling or normalization state")
print("="*80)
print("""
The config shows fixed_scaling_weights for non_conservative_forces per atomic type.
If there's any stateful scaling/normalization that gets reset or recomputed at
epoch boundaries, this could cause apparent MAE changes.

However, looking at the config, these are 'fixed' weights, so they shouldn't change.
""")

print("\n" + "="*80)
print("RECOMMENDED DEBUGGING STEPS")
print("="*80)
print("""
1. **Set num_workers=0**: Test if the issue disappears with single-process data loading

2. **Add detailed logging**: Log the first few batch indices at the start of each epoch
   to verify the shuffle is working as expected

3. **Check database connection state**: Add logging in AseDBDatasetCustomized.get_atoms() to
   verify the database connection is healthy across epochs

4. **Compare batch statistics**: Log mean/std of forces for first batch of each epoch
   to see if there's an actual data distribution shift

5. **Verify worker_init_fn**: Check if a proper worker_init_fn is set to initialize
   database connections and RNG state for each worker

6. **Test with persistent_workers**: Try setting persistent_workers=True in DataLoader
   to keep workers alive across epochs (requires PyTorch >= 1.7)
""")

print("\n" + "="*80)
print("MOST LIKELY CAUSE")
print("="*80)
print("""
Based on the evidence:

🎯 **Batch re-shuffling combined with non-persistent workers**

When num_workers > 0 (multiprocess) and persistent_workers=False (default):
- Workers are killed at the end of each epoch
- New workers are spawned at the start of the next epoch
- Each worker opens a fresh database connection
- The batch order is reshuffled via set_epoch()

The "drop" in force MAE at epoch boundaries is likely NOT a drop in model performance,
but rather a discontinuity caused by:
- Different batch sampling order (different structures in first batch)
- Fresh worker processes with new database connections
- Possible differences in how ASE database handles reads in fresh connections

SOLUTION: Set num_workers=0 for ASE database training, or implement proper
worker_init_fn and use persistent_workers=True.
""")

print("\n" + "="*80)
