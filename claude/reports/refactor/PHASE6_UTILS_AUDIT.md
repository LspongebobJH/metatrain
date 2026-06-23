# Utils Audit: What to Keep vs Remove

**Goal**: Identify which utilities are actually used by PET and can be simplified

---

## Utils Used by PET (from import analysis)

### KEEP - Core Functionality

#### Data Loading & Processing
- ✅ `utils/data/` - Dataset, DataLoader, CollateFn
- ✅ `utils/data/ase_db_datasets.py` - ASELMDB dataloader (SIMPLIFY)
- ✅ `utils/data/atomic_basis_helpers.py` - May need simplification
- ⚠️ `utils/data/target_info.py` - Target metadata (SIMPLIFY)

#### Neighbor Lists  
- ✅ `utils/neighbor_lists.py` - Critical, keep optimizations

#### Distributed Training
- ✅ `utils/distributed/batch_utils.py` - should_skip_batch()
- ✅ `utils/distributed/distributed_data_parallel.py` - DDP wrapper
- ✅ `utils/distributed/slurm.py` - SLURM integration
- ✅ `utils/distributed/logging.py` - is_main_process()

#### Model Components
- ✅ `utils/additive/` - CompositionModel, ZBL (if PET uses)
- ✅ `utils/scaler/` - Scaler for target normalization (SIMPLIFY)
- ✅ `utils/long_range/` - LongRangeFeaturizer (if PET uses)
- ✅ `utils/sum_over_atoms.py` - Atom-wise summation

#### Training Infrastructure
- ✅ `utils/loss.py` - LossAggregator, LossSpecification
- ✅ `utils/metrics.py` - MAEAccumulator, RMSEAccumulator
- ✅ `utils/augmentation.py` - RotationalAugmenter (if used)
- ✅ `utils/evaluate_model.py` - Model evaluation
- ✅ `utils/logging.py` - MetricLogger

#### Utilities
- ✅ `utils/transfer.py` - batch_to() for device movement
- ✅ `utils/per_atom.py` - average_by_num_atoms()
- ✅ `utils/dtype.py` - dtype_to_str()
- ✅ `utils/io.py` - check_file_extension()
- ✅ `utils/hypers.py` - init_with_defaults()
- ✅ `utils/metadata.py` - merge_metadata()

### SIMPLIFY - Remove metatensor dependencies

#### Abstractions (REMOVE ModelInterface)
- ⚠️ `utils/abc.py` - ModelInterface, TrainerInterface
  - **Action**: Remove ModelInterface, keep TrainerInterface if simple
  - PET should inherit from torch.nn.Module directly

#### Data Helpers (SIMPLIFY TensorMap usage)
- ⚠️ `utils/data/atomic_basis_helpers.py`
  - Functions: densify_atomic_basis_dataset_info, sparsify_atomic_basis_target
  - **Action**: Simplify or remove if not critical

#### Scaler (SIMPLIFY)
- ⚠️ `utils/scaler/`
  - Currently uses TensorMap
  - **Action**: Make it work with simple dicts

### REMOVE - Unused or Model-Specific

#### Not in PET imports
- ❌ `utils/architectures.py` - Multi-model registry (not needed)
- ❌ `utils/errors.py` - Custom error classes (review if used)
- ❌ `utils/external_naming.py` - External naming conventions
- ❌ `utils/output_gradient.py` - Gradient utilities (check if used)
- ❌ `utils/omegaconf.py` - OmegaConf utilities (check if used)
- ❌ `utils/units.py` - May still be needed
- ❌ `utils/device.py` - May still be needed

---

## Simplification Strategy by Component

### 1. abc.py - Remove ModelInterface

**Current**:
```python
class PET(ModelInterface[ModelHypers]):
    ...
```

**Target**:
```python
class PET(torch.nn.Module):
    def __init__(self, hypers, dataset_info):
        super().__init__()
        self.hypers = hypers
        self.dataset_info = dataset_info
        ...
```

**Impact**: Remove all ModelInterface methods and abstractions

---

### 2. data/ - Simplify TensorMap usage

**Files to modify**:
- `ase_db_datasets.py` - Return SimpleSystem instead of metatomic.System
- `dataset.py` - Update collate functions
- `target_info.py` - Simplify target metadata
- `atomic_basis_helpers.py` - Remove TensorMap operations

---

### 3. scaler/ - Work with dicts

**Current**: Operates on TensorMap
**Target**: Operate on Dict[str, torch.Tensor]

```python
# Old
scaled_output = scaler.transform(output_tensormap)

# New
scaled_output = {
    key: scaler.transform_target(val, key)
    for key, val in output.items()
}
```

---

### 4. additive/ - Simplify if kept

Check if PET actually uses:
- CompositionModel
- ZBL
- FixedCompositionWeights

If yes, simplify to work with dicts instead of TensorMap

---

### 5. long_range/ - Simplify if kept

Check if PET uses LongRangeFeaturizer.
If yes, make it return simple dicts.

---

## Files to DELETE

After checking imports and usage:

```bash
# Likely safe to remove
rm src/metatrain/utils/architectures.py
rm src/metatrain/utils/external_naming.py
rm src/metatrain/utils/omegaconf.py  # check first
rm src/metatrain/utils/output_gradient.py  # check first
rm src/metatrain/utils/errors.py  # check first

# Check if used, then potentially remove
# utils/augmentation.py - RotationalAugmenter imported, check if actually used
# utils/per_atom.py - average_by_num_atoms imported
```

---

## Priority Order for Simplification

### Phase 6A: Critical Simplifications
1. **abc.py** - Remove ModelInterface (HIGH IMPACT)
2. **data/ase_db_datasets.py** - Return SimpleSystem
3. **scaler/** - Work with dicts

### Phase 6B: Component Simplifications
4. **additive/** - Check if used, simplify if yes
5. **long_range/** - Check if used, simplify if yes
6. **data/atomic_basis_helpers.py** - Simplify or remove

### Phase 6C: Cleanup
7. Remove unused files
8. Inline trivial functions
9. Update imports throughout

---

## Testing Strategy

For each simplified utility:
1. Create test showing old and new produce same results
2. Update all call sites
3. Run integration tests
4. Commit atomically

---

## Estimated Impact

### LOC Reduction
- Remove ModelInterface: ~200 lines saved across codebase
- Simplify data loading: ~500 lines
- Simplify scaler: ~100 lines
- Remove unused utils: ~1000 lines

**Total Phase 6 reduction**: ~1800 lines

---

## Dependencies After Simplification

**Keep**:
- torch
- ase
- rascaline (for descriptors in PET)
- Standard Python libraries

**Remove**:
- metatensor
- metatomic

**Result**: Simpler dependency tree, easier installation, faster imports

---

## Next Steps

1. Wait for Phase 3 agents to complete
2. Integrate Phase 3 changes
3. Start Phase 4 (model simplification)
4. Then Phase 5 (trainer)
5. Finally Phase 6 (utils cleanup)
