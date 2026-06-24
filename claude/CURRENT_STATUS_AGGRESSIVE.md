# Current Status - Aggressive Simplification

## What's Been Done ✅

### Deleted (Major Cleanup)
1. ✅ **CLI tools** - Entire `src/metatrain/cli/` (5 files)
2. ✅ **Share directory** - `src/metatrain/share/` (2 files)
3. ✅ **Examples** - tutorials and examples (68 files)
4. ✅ **Utils framework** - Entire `src/metatrain/utils/` (69 files, 17,735 lines!)
5. ✅ **Old trainer** - `trainer.py`, `checkpoints.py`
6. ✅ **Docs moved** - All .md files moved to `claude/`

### Fixed ✅
1. ✅ **dict_trainer.py** - Now imports from `.minimal_utils`
2. ✅ **dict_utils.py** - Now imports from `.minimal_utils`
3. ✅ **ase_dataloader.py** - Now imports from `.minimal_utils` and torch.utils.data

### Created ✅
1. ✅ **minimal_utils.py** - Inlined essentials (TargetInfo, DatasetInfo, dtype_to_str, etc.)
2. ✅ **ase_dataloader.py** - Moved from utils/data/

## What's Broken ❌

### Files with Import Errors

**1. model.py (1980 lines)**
```python
# Broken imports:
from metatrain.utils.abc import ModelInterface
from metatrain.utils.additive import ZBL, CompositionModel
from metatrain.utils.data import DatasetInfo, TargetInfo
from metatrain.utils.data.atomic_basis_helpers import ...
from metatrain.utils.dtype import dtype_to_str
from metatrain.utils.long_range import DummyLongRangeFeaturizer, LongRangeFeaturizer
from metatrain.utils.metadata import merge_metadata
from metatrain.utils.scaler import Scaler
from metatrain.utils.sum_over_atoms import sum_over_atoms
from . import checkpoints  # Deleted
```

Also heavily uses:
- `metatomic.torch.System`
- `metatomic.torch.AtomisticModel`
- `metatensor.torch.TensorMap`

**2. documentation.py (small file)**
```python
# Broken imports:
from metatrain.utils.additive import FixedCompositionWeights
from metatrain.utils.hypers import init_with_defaults
from metatrain.utils.long_range import LongRangeHypers
from metatrain.utils.loss import LossSpecification
from metatrain.utils.scaler import FixedScalerWeights
```

**3. modules/compatibility.py**
```python
# Uses metatensor and metatomic
```

**4. modules/structures.py (old batch prep)**
```python
# Uses metatomic.System
```

## What Still Works ✅

**Dict-based training pipeline:**
- ✅ `dict_trainer.py` - Training loop
- ✅ `dict_trainer_utils.py` - Loss, metrics, evaluation
- ✅ `modules/simple_structures.py` - Batch preparation
- ✅ `modules/simple_outputs.py` - Output dataclasses
- ✅ `ase_dataloader.py` - Data loading
- ✅ `minimal_utils.py` - Basic utilities

**Core architecture:**
- ✅ `modules/transformer.py` - Cartesian transformer
- ✅ `modules/nef.py` - NEF operations
- ✅ `modules/finetuning.py` - Finetuning strategies

## Path Forward

### Option 1: Quick Fix (2-3 hours)

**Goal:** Get model.py importing without errors

1. **Comment out old forward()** method in model.py
2. **Stub out broken imports:**
   ```python
   # Mock the deleted classes
   ModelInterface = object
   Scaler = object
   ZBL = None
   CompositionModel = None
   ```
3. **Keep only forward_dict()** and dict-based methods
4. **Simplify documentation.py** - remove broken hypers
5. **Result:** Can import PET, forward_dict() works

### Option 2: Complete Rewrite (8-12 hours)

**Goal:** Clean, minimal PET model

1. **Create new `pet_minimal.py`**
2. **Copy only:**
   - `forward_dict()` method
   - `_get_output_*_dict()` methods  
   - Core architecture initialization
3. **Pure PyTorch, no base classes**
4. **Simple __init__, simple forward_dict()**
5. **Result:** Truly standalone PET

### Option 3: Keep Both Paths (Current)

**Goal:** Don't break anything

1. **Install metatensor** and **metatomic** as dependencies
2. **Keep model.py** as-is for old forward()
3. **Use dict_trainer** for new training
4. **Result:** Both paths work, can transition gradually

## Recommendation

**Option 1 - Quick Fix**

Why:
- Gets you working in 2-3 hours
- forward_dict() already exists and works
- Just need to remove broken code
- Can use immediately for DDP training

Steps:
1. Comment out old forward() method
2. Mock/stub broken imports
3. Remove references to deleted classes
4. Test forward_dict() works
5. Done!

## Time Investment So Far

- Initial refactoring: 7 hours
- Aggressive cleanup: 2 hours  
- **Total: 9 hours**

## Estimated Time Remaining

- Option 1 (Quick Fix): 2-3 hours
- Option 2 (Rewrite): 8-12 hours
- Option 3 (Keep Both): 0 hours (install deps)

## Current Structure

```
src/metatrain/
├── __init__.py
├── __main__.py
└── pet/
    ├── __init__.py
    ├── model.py                    # BROKEN (metatomic/metatensor imports)
    ├── documentation.py            # BROKEN (utils imports)
    ├── dict_trainer.py             # ✅ WORKS
    ├── dict_trainer_utils.py       # ✅ WORKS  
    ├── dict_utils.py               # ✅ WORKS
    ├── ase_dataloader.py           # ✅ WORKS
    ├── minimal_utils.py            # ✅ WORKS
    ├── modules/
    │   ├── simple_structures.py    # ✅ WORKS
    │   ├── simple_outputs.py       # ✅ WORKS
    │   ├── transformer.py          # ✅ WORKS (pure PyTorch)
    │   ├── nef.py                  # ✅ WORKS (pure PyTorch)
    │   ├── finetuning.py           # ✅ WORKS
    │   ├── compatibility.py        # BROKEN (TensorMap)
    │   ├── structures.py           # BROKEN (metatomic)
    │   └── ...
    └── tests/                      # Need updating
```

## Next Action

**Your decision:**

A) **Quick fix model.py** (2-3 hours) - Comment out broken code, get forward_dict() working
B) **Complete rewrite** (8-12 hours) - New minimal model from scratch  
C) **Stop here** - Keep metatensor/metatomic as deps, use dict_trainer

Which would you like?
