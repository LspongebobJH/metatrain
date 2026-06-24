# Aggressive Simplification Plan - Bare PET Only

## Goal
Strip to absolute minimum:
- PET model (pure PyTorch)
- ASE LMDB dataset  
- DDP training script
- Energy/forces/stress only
- NO metatrain framework
- NO metatomic
- NO metatensor

## Strategy

### Phase 1: Create Standalone PET (NEW)
```
pet_standalone/
├── model/
│   ├── pet.py                    # Core PET model
│   ├── transformer.py            # Cartesian transformer
│   ├── batch_prep.py            # prepare_batch_full()
│   └── __init__.py
├── data/
│   ├── ase_lmdb.py              # ASE LMDB reader
│   └── __init__.py
├── training/
│   ├── trainer.py               # Simple DDP trainer
│   ├── loss.py                  # MSE loss for energy/forces/stress
│   └── __init__.py
└── __init__.py
```

### Phase 2: Remove Everything Else
```bash
# Delete
rm -rf src/metatrain/utils/
rm -rf src/metatrain/cli/
rm -rf examples/
rm -rf src/metatrain/share/

# Keep only
src/metatrain/pet/
```

### Phase 3: Inline Dependencies
Move these INTO pet/:
- simple_structures.py (already there)
- simple_ase_dataloader.py (already there)  
- dict_trainer.py (already there)
- dict_trainer_utils.py (already there)

Remove imports from metatrain.utils

### Phase 4: Simplify Imports
```python
# Before
from metatrain.utils.data import TargetInfo
from metatrain.utils.distributed import DistributedDataParallel

# After  
from pet.data import TargetInfo
from pet.training import SimpleDDP
```

## What Gets Removed

### Entire Directories
- [x] examples/ (except train_dict_based.py → keep as template)
- [x] src/metatrain/cli/
- [ ] src/metatrain/utils/ (69 files!)
- [ ] src/metatrain/share/
- [ ] src/metatrain/__main__.py

### From PET Module
- [ ] trainer.py (old TensorMap trainer)
- [ ] checkpoints.py (TensorMap checkpoints)
- [ ] modules/structures.py (old batch prep)
- [ ] modules/compatibility.py (TensorMap compat)
- [ ] All TensorMap-related code in model.py

### Dependencies to Remove
```python
# Remove
import metatensor
import metatomic  
from metatrain.utils import *

# Keep
import torch
import ase
```

## What Stays

### Core PET Files
```
pet/
├── model.py                     # SLIM DOWN - remove TensorMap
├── dict_trainer.py              # KEEP
├── dict_trainer_utils.py        # KEEP  
├── modules/
│   ├── simple_structures.py     # KEEP (batch prep)
│   ├── simple_outputs.py        # KEEP
│   ├── transformer.py           # KEEP
│   └── finetuning.py            # KEEP
├── documentation.py             # KEEP (hypers)
└── __init__.py                  # SLIM DOWN
```

### Inline Needed Utils
Extract and inline:
- TargetInfo dataclass
- DDP wrapper (simple)
- Logging (simple)
- dtype utils (simple)

Total: ~200 lines to inline

## Implementation Steps

1. **Create pet/core/** - Minimal dependencies
2. **Inline utils** - Copy needed code into PET
3. **Remove metatrain framework** - Delete utils/, cli/, etc.
4. **Clean model.py** - Remove all TensorMap code
5. **Update imports** - No more metatrain.utils
6. **Test** - Verify training still works

## Result

```
Before: 15M code, 69 utils files, complex framework
After:  <1M code, PET only, simple scripts
```

Clean, minimal, maintainable.
