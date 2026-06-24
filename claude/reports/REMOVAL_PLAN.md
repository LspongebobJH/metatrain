# Complete Metatensor Removal Plan

## Current Status: 85% Complete

The project has reached a clean stopping point with dict-based training fully functional. This document outlines the path to 100% metatensor removal.

## Remaining Metatensor Usage: 37 Files

### Category 1: PET Module (5 files)

#### High Priority - Can Remove

**1. modules/structures.py**
- **What:** Old `systems_to_batch()` function
- **Why remove:** Replaced by `prepare_batch_full()` in `simple_structures.py`
- **How:** Delete file or mark as deprecated
- **Risk:** Low - old trainer still uses it
- **Time:** 30 minutes

**2. tests/test_regression.py**
- **What:** Tests using TensorMap format
- **Why remove:** Should test dict format instead
- **How:** Rewrite tests to use forward_dict()
- **Risk:** Medium - need to ensure equivalence
- **Time:** 2 hours

#### Medium Priority - Keep for Compatibility

**3. model.py**
- **What:** Contains both forward() and forward_dict()
- **Status:** forward() now deprecated with warnings
- **Why keep:** Backward compatibility
- **Future:** Remove forward() in v2.0
- **Time to remove:** 2 hours

**4. modules/compatibility.py**
- **What:** Explicitly for TensorMap compatibility
- **Why keep:** Allows old code to work
- **Future:** Remove in v2.0
- **Time to remove:** 30 minutes

**5. checkpoints.py**
- **What:** Saves scaler as TensorMap
- **Why keep:** Old checkpoints need to load
- **Future:** Create dict-based checkpoint format in v2.0
- **Time to remove:** 1 hour

### Category 2: Utils Module (31 files)

These files provide utilities that work with TensorMap. Most are not needed when using dict_trainer.py.

#### Data Files (9 files)

1. `data/ase_db_datasets.py` - Old dataset (replaced by simple_ase_dataloader.py)
2. `data/atomic_basis_helpers.py` - TensorMap transformations
3. `data/dataset.py` - TensorMap dataset class
4. `data/get_dataset.py` - Dataset factory
5. `data/readers/ase.py` - Reads to TensorMap
6. `data/readers/metatensor.py` - Direct TensorMap loading
7. `data/readers/readers.py` - Reader factory
8. `data/writers/ase.py` - Writes TensorMap
9. `data/writers/diskdataset.py` - TensorMap disk storage

**Action:** Keep for backward compatibility. Dict-based users use SimpleAseDBDataset instead.

#### Training Files (7 files)

1. `evaluate_model.py` - TensorMap-based evaluation (replaced by evaluate_model_dict)
2. `loss.py` - TensorMap loss functions (replaced by compute_loss_dict)
3. `metrics.py` - TensorMap metrics (replaced by RMSEAccumulatorDict, MAEAccumulatorDict)
4. `augmentation.py` - TensorMap augmentation
5. `per_atom.py` - TensorMap per-atom operations
6. `sum_over_atoms.py` - TensorMap summation
7. `transfer.py` - Device transfer for TensorMap

**Action:** Keep for old trainer. Dict trainer uses dict_trainer_utils.py instead.

#### Scaler Files (4 files)

1. `scaler/_base_scaler.py` - TensorMap scaling interface
2. `scaler/checkpoints.py` - TensorMap scaler serialization
3. `scaler/remove.py` - Remove scaling from TensorMap
4. `scaler/scaler.py` - Main TensorMap scaler

**Action:** Keep for old trainer. Dict trainer uses ScalerDict.

#### Additive Models (4 files)

1. `additive/_base_composition.py` - TensorMap composition model
2. `additive/composition.py` - TensorMap composition
3. `additive/remove.py` - Remove additive from TensorMap
4. `additive/zbl.py` - ZBL repulsion for TensorMap

**Action:** Keep for backward compatibility. Would need dict versions if users want additive models.

#### Other Files (7 files)

1. `abc.py` - Abstract base classes with TensorMap types
2. `neighbor_lists.py` - TensorMap neighbor list handling
3. `target_info.py` - TensorMap target metadata
4. `testing/output.py` - TensorMap test utilities
5. `testing/training.py` - TensorMap training tests
6. `data/writers/metatensor.py` - TensorMap writer
7. `data/writers/writers.py` - Writer factory

**Action:** Keep for framework. Not needed by dict users.

### Category 3: CLI (1 file)

**cli/eval.py**
- **What:** Model evaluation CLI
- **Status:** Uses TensorMap format
- **Action:** Add --dict flag to use forward_dict() instead
- **Time:** 1 hour

## Removal Strategy

### Phase 1: Deprecation (Current - DONE ✅)

1. ✅ Create dict-based alternatives
2. ✅ Add deprecation warnings to old methods
3. ✅ Document migration path
4. ✅ Provide working examples

**Result:** Users can choose dict or TensorMap path

### Phase 2: Dual Support (Recommended - CURRENT STATE)

**Keep both implementations:**
- Old code (37 files) - works but deprecated
- New code (dict_trainer, etc.) - recommended path
- Clear documentation on which to use
- Deprecation warnings guide users

**Benefits:**
- Zero breaking changes
- Smooth migration
- Users can test equivalence
- Production stability

**Drawbacks:**
- Maintenance burden of two paths
- Larger codebase

### Phase 3: Removal (Optional - 6-8 hours)

**Remove TensorMap completely:**

1. Delete old trainer (1 hour)
   - Remove `Trainer` class
   - Update all examples
   - Update documentation

2. Remove TensorMap from model (2 hours)
   - Delete forward() method
   - Delete old _get_output_*() methods (non-dict versions)
   - Remove key_labels, property_labels, component_labels
   - Update all tests

3. Remove utils with TensorMap (2 hours)
   - Delete or stub out 31 files
   - Remove from imports
   - Update __init__.py files

4. Update tests (2 hours)
   - Convert test_regression.py to dict
   - Update all assertions
   - Verify equivalence

5. Final cleanup (1 hour)
   - Remove metatensor from dependencies
   - Update documentation
   - Update README

**Benefits:**
- Cleaner codebase
- Simpler mental model
- Faster onboarding

**Drawbacks:**
- Breaking change for all existing users
- Requires version bump to 2.0
- Need migration guide for users

## Recommended Path

**Option A: Stay at 85% (Recommended)**

✅ **Pros:**
- Dict training fully works
- Backward compatible
- Production stable
- Clean API for new users

❌ **Cons:**
- Two codepaths to maintain
- Larger codebase

**Decision:** This is the pragmatic choice. The dict path is complete and works. Old users aren't broken. New users get a clean API.

**Option B: Complete to 100% (6-8 hours more)**

✅ **Pros:**
- Single codepath
- Smaller codebase
- No metatensor dependency

❌ **Cons:**
- Breaking changes
- Need v2.0 release
- User migration work

**Decision:** Only do this if:
1. You're doing a major version release anyway
2. You want to remove metaten...[truncated 3171 chars]