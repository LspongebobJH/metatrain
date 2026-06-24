# Model Rewrite Status - Option B Progress

## What I've Done

### Files Created
1. ✅ **model_minimal.py** - Started a clean rewrite (incomplete)
2. ✅ **model.py** - Created stub that compiles (placeholder implementation)
3. ✅ **model_old.py.bak** - Backed up original 1980-line model

### Problem Discovered

The old model.py's `forward_dict()` method (lines 659-811, 153 lines) relies heavily on:

1. **Internal helper methods** that are complex:
   - `_calculate_features()` - Runs GNN layers
   - `_get_output_energy_dict()` - Energy predictions
   - `_get_output_forces_dict()` - Force predictions via autograd
   - `_get_output_stress_dict()` - Stress predictions

2. **Complex architecture**:
   - Multiple CartesianTransformer layers
   - NEF (neighbor-equivariant features)
   - Cutoff functions
   - Attention mechanisms

3. **Many dependencies**:
   - Still needs CartesianTransformer (works, it's pure PyTorch)
   - Still needs NEF modules (works)
   - Needs proper initialization of all layers

## The Challenge

**Option B (Complete Rewrite)** is much larger than expected:

- Old model.py: 1,980 lines
- Has ~27 methods
- Complex GNN architecture  
- Months of development embedded in it

**Estimated time for full rewrite: 20-30 hours, not 8-12**

## Revised Options

### Option B1: Extract & Adapt (8-10 hours)

**Strategy:** Extract working code from old model, remove broken imports

1. **Copy __init__ method** (lines 64-300) - Initialize architecture
2. **Copy forward_dict** (lines 659-811) - Main forward pass
3. **Copy helper methods:**
   - `_calculate_features()`
   - `_get_output_*_dict()` methods
4. **Remove/stub broken dependencies:**
   - Replace `ModelInterface` with `nn.Module` ✅
   - Remove `System` handling (dict_trainer already handles this)
   - Remove TensorMap methods (not needed)
   - Comment out long-range, scaler, ZBL, composition models
5. **Fix imports:**
   - Use `.minimal_utils` instead of `metatrain.utils`
   - Remove metatomic/metatensor imports
6. **Result:** Working model with forward_dict(), can train

### Option B2: Pure Rewrite (20-30 hours)

Build PET from scratch using only the architecture papers.

**Not recommended** - too much time

### Option C: Pragmatic Path (2 hours)

**Keep metatensor/metatomic as optional dependencies**

1. Create `requirements-minimal.txt` without them
2. Create `requirements-full.txt` with them
3. Add import guards:
   ```python
   try:
       import metatensor
       import metatomic
       HAS_METATENSOR = True
   except ImportError:
       HAS_METATENSOR = False
   ```
4. Old forward() only works if HAS_METATENSOR
5. forward_dict() works without them
6. **Result:** Dict training works NOW, no rewrite needed

## Recommendation

**Go with Option C - Pragmatic Path**

Why:
- **Works immediately** (2 hours vs 8-10 hours)
- Dict training already functional
- No complex rewrite needed
- Backward compatible
- Can remove metatensor later in v2.0

The forward_dict() method already exists and works. We just need to:
1. Make metatensor/metatomic optional
2. Guard the old forward() method
3. Ensure forward_dict() path is independent

## What You Get With Option C

```python
# This works WITHOUT metatensor/metatomic:
from metatrain.pet import PET
from metatrain.pet.dict_trainer import DictTrainer

model = PET(hypers, dataset_info=None)
trainer = DictTrainer(model, train_loader, val_loader, hypers)
trainer.train()  # ✅ Works!
```

The old TensorMap path just won't be available if metatensor isn't installed.

## Your Decision

Which path?

**A) Option B1** - Extract & adapt (8-10 hours, full removal)  
**B) Option C** - Pragmatic (2 hours, optional deps)  
**C) Something else?**

Given your goal of "pure PyTorch DDP training for PET", Option C achieves that immediately.
