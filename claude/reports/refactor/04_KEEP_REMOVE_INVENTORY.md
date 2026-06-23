# Code Inventory: Keep vs Remove

**Date**: 2026-06-23  
**Purpose**: Catalog what to keep and what to remove during refactoring

---

## Models: Remove All Except PET

### ✅ KEEP
- `src/metatrain/pet/` - The entire PET directory

### ❌ REMOVE  
- `src/metatrain/gap/` (1.1M) - GAP model
- `src/metatrain/llpr/` (1.8M) - LLPR model
- `src/metatrain/soap_bpnn/` (3.6M) - SOAP-BPNN model
- `src/metatrain/experimental/` (11M) - All experimental models
  - `experimental/classifier/`
  - `experimental/dpa3/`
  - `experimental/flashmd/`
  - `experimental/flashmd_symplectic/`
  - `experimental/mace/`
  - `experimental/phace/`
- `src/metatrain/deprecated/` (512B) - Deprecated code

**Estimated LOC removal**: ~50,000 lines

---

## Utils: Keep Only PET-Critical Components

### ✅ KEEP (Essential for PET)

#### Data Loading
- `src/metatrain/utils/data/ase_db_datasets.py` - ASELMDB dataloader *(simplify)*
- `src/metatrain/utils/data/dataset.py` - Dataset utilities *(review and simplify)*
- `src/metatrain/utils/data/samplers.py` - Data samplers *(if used)*
- `src/metatrain/utils/data/target_info.py` - Target metadata *(simplify)*

#### Neighbor Lists
- `src/metatrain/utils/neighbor_lists.py` - Optimized neighbor list computation *(keep optimizations)*

#### Training Utilities
- `src/metatrain/utils/distributed/` - DDP/FSDP support *(if PET trainer uses it)*
- `src/metatrain/utils/loss.py` - Loss functions *(if custom losses needed)*
- `src/metatrain/utils/metrics.py` - Evaluation metrics *(review which are used)*

#### Model Components
- `src/metatrain/utils/additive/` - Additive models *(if PET uses CompositionModel/ZBL)*
- `src/metatrain/utils/scaler/` - Target scaling *(if PET uses Scaler)*
- `src/metatrain/utils/sum_over_atoms.py` - Atom-wise summation *(if used)*

#### Core Utilities
- `src/metatrain/utils/dtype.py` - Dtype handling
- `src/metatrain/utils/device.py` - Device management
- `src/metatrain/utils/units.py` - Unit conversions
- `src/metatrain/utils/io.py` - I/O utilities

### ⚠️ REVIEW (Simplify or Remove)

#### Abstractions to Simplify
- `src/metatrain/utils/abc.py` - ModelInterface base class *(remove, use torch.nn.Module)*
- `src/metatrain/utils/architectures.py` - Architecture registry *(may not need)*
- `src/metatrain/utils/output_gradient.py` - Gradient utilities *(review if PET needs)*

#### Data Processing (Heavy metatensor usage)
- `src/metatrain/utils/data/atomic_basis_helpers.py` (26KB) - *(simplify/remove TensorMap)*
- `src/metatrain/utils/data/system_to_ase.py` - Conversion utilities *(review)*
- `src/metatrain/utils/data/readers_metatensor.py` - TensorMap readers *(likely remove)*
- `src/metatrain/utils/data/writers.py` - TensorMap writers *(simplify)*

#### Long-Range Interactions
- `src/metatrain/utils/long_range/` - Long-range featurizers
  - Check if PET hypers use this feature
  - If not used, remove entirely
  - If used, simplify to remove TensorMap

### ❌ LIKELY REMOVE

#### Model-Specific Utils (non-PET)
- `src/metatrain/utils/data/readers_gap.py` - GAP-specific
- Any SOAP-specific utilities
- Any MACE-specific utilities

#### Unused Features
- `src/metatrain/utils/augmentation.py` - Data augmentation *(if unused)*
- `src/metatrain/utils/external_naming.py` - External naming conventions *(if unused)*
- `src/metatrain/utils/per_atom.py` - Per-atom utilities *(if unused)*

#### Testing Utilities (mostly)
- `src/metatrain/utils/testing/` - Keep minimal testing utils if needed

---

## Tests: Remove All Non-PET Tests

### ✅ KEEP
- `tests/refactor_baseline/` - Our new baseline tests
- Select PET-specific tests from `src/metatrain/pet/tests/` *(review each)*

### ❌ REMOVE
- `tests/test_registered_archs.py` - Tests all models
- `tests/utils/` - Most utility tests for removed features
  - Keep only tests for utils we keep (neighbor lists, etc.)
- All model-specific test directories except PET

---

## PET-Specific Files: Simplify

### src/metatrain/pet/

#### Keep and Simplify
- **model.py** (1523 lines)
  - Remove ModelInterface inheritance
  - Change forward signature to accept dict
  - Return simple dict instead of TensorMap
  - Remove TensorMap construction logic
  
- **trainer.py** (939 lines)
  - Remove TensorMap handling
  - Simplify to handle dict inputs/outputs
  - Keep DDP/FSDP if used
  - Remove multi-model support
  
- **modules/structures.py** (321 lines)
  - Completely rewrite systems_to_batch()
  - Remove metatomic.System dependency
  - Return dict instead of 11-tuple
  - Keep neighbor list logic
  
- **modules/transformer.py** (552 lines)
  - Review for metatensor dependencies
  - Likely minimal changes (pure PyTorch)
  
- **modules/nef.py** (223 lines)
  - Review for TensorMap usage
  - Simplify if needed
  
- **modules/adaptive_cutoff.py** (395 lines)
  - Should be mostly pure PyTorch
  - Review and test
  
- **modules/finetuning.py** (264 lines)
  - Review if used in current training
  - Simplify if needed
  
- **checkpoints.py** (545 lines)
  - Update to work with simplified model
  - May need checkpoint converter
  - Remove ModelInterface assumptions

#### Keep As-Is (Mostly)
- **documentation.py** (308 lines) - Model hyperparameters definition
- **modules/utilities.py** (50 lines) - Simple utility functions

#### Review Tests
- **tests/test_basic.py** (88 lines) - Keep
- **tests/test_functionality.py** (271 lines) - Simplify
- **tests/test_regression.py** (475 lines) - Keep for validation
- **tests/test_adaptive_cutoff.py** (503 lines) - Keep if feature is used
- **tests/test_long_range.py** (111 lines) - Keep if feature is used
- **tests/test_finetuning.py** (237 lines) - Keep if feature is used
- **tests/test_pet_mad.py** (98 lines) - Review

---

## CLI and Entry Points

### src/metatrain/cli/
- Review CLI commands
- Remove multi-model dispatching
- Simplify to PET-only

### src/metatrain/__main__.py
- Simplify entry point
- Remove model selection logic
- Direct to PET only

---

## Dependencies to Remove from requirements/pyproject

After refactoring, these can be removed:
- `metatensor` - Core dependency to remove
- `metatomic` - Core dependency to remove
- `rascaline` - If not used directly by PET
- Any model-specific dependencies (SOAP calculators, etc.)

Keep:
- `torch`
- `ase` - For data loading
- `lmdb` - For ASELMDB
- Standard dependencies (numpy, etc.)

---

## Summary Statistics

### Expected Reductions

**Code Removal**:
- Non-PET models: ~17.5M (~50,000 lines)
- Non-PET tests: ~20,000 lines
- Unused utilities: ~15,000 lines
- **Total removal**: ~85,000 lines

**Code Simplification** (will reduce further):
- PET model: 1523 → ~1000 lines (est.)
- PET trainer: 939 → ~600 lines (est.)
- structures.py: 321 → ~200 lines (est.)
- Utils: 7.2M → ~2M (est.)

**Final Estimate**: 60-70% code reduction overall

---

## Validation Strategy

For each kept file:
1. Identify metatensor/metatomic usage
2. Plan replacement strategy
3. Write tests before modification
4. Modify incrementally
5. Verify tests pass
6. Commit

For each removed file:
1. Check for imports in PET code
2. If imported, plan replacement
3. Remove and commit
4. Verify build succeeds

---

## Next Steps

1. Wait for dependency analysis agent to complete
2. Create comprehensive baseline tests
3. Start with Phase 2: Remove non-PET code
4. Then Phase 3: Simplify data structures
5. Proceed systematically through all phases

---

## Notes

- **Conservative approach**: When in doubt, keep and simplify later
- **Test frequently**: After every major change
- **Document decisions**: Why we kept/removed each component
- **Git discipline**: Atomic commits, clear messages
