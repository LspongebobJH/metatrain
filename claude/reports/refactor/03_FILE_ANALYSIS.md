# PET File-by-File Dependency Analysis

## Dependency Score Legend
- 🔴 CRITICAL: Core functionality, breaking changes will fail model
- 🟡 IMPORTANT: Used frequently, changes need careful testing
- 🟢 MINIMAL: Light usage, easy to refactor
- ⚪ NONE: No dependency on metatomic/metatensor

## PET Module Files

### model.py
**Lines**: 1524 total
**metatomic.System**: 🟡 IMPORTANT (6 locations)
- Lines: 11-17 (import), 309, 403, 770, 1111, 1463
- Usage: Type hints and parameter declarations
- Impact: Can be replaced with custom type

**metatensor.TensorMap**: 🔴 CRITICAL (19 locations)
- Lines: 9 (import), 312, 424, 615, 808, 813, 842, 857, 863, 938, 956, 986, 1119, 1141, 1196, 1269
- Usage: All model outputs are TensorMaps
- Impact: Replacing requires rewriting loss/metrics

**Refactoring Priority**: HIGH (but risky)
- Focus on: Simplify internal processing
- Avoid: Changing output format initially

---

### trainer.py
**Lines**: 940 total
**metatomic.System**: ⚪ NONE
- Usage: Indirect via unpack_batch() → List[System]
- Impact: Changes transparent to trainer

**metatensor.TensorMap**: ⚪ NONE
- Usage: Indirect via Dict[str, TensorMap]
- Impact: Changes transparent as long as loss/metrics unchanged

**Refactoring Priority**: LOW
- Trainer is agnostic to data structures
- Only cares about loss computation working

---

### modules/structures.py
**Lines**: 322 total
**metatomic.System**: 🔴 CRITICAL (8 locations)
- Lines: 5 (import), 18, 50-64 (heavy access), 116
- Usage: Primary System interface, accesses all properties
- Impact: Core conversion layer System → tensors

**metatensor.TensorMap**: 🟢 MINIMAL
- Lines: 4 (import Labels only)
- Usage: Just for sample_labels construction
- Impact: Easy to replace

**Refactoring Priority**: HIGHEST
- This is THE file to refactor
- Contains systems_to_batch() - the critical conversion
- Replace System here, affects nothing else

---

### modules/nef.py
**Lines**: 224 total
**metatomic/metatensor**: ⚪ NONE
- Pure PyTorch tensor operations
- NEF = PET-specific data structure

**Refactoring Priority**: MEDIUM
- Independent of metatomic/metatensor
- Can optimize for performance
- Critical for model correctness (don't break!)

---

### modules/transformer.py
**Lines**: 553 total
**metatomic/metatensor**: ⚪ NONE
- Pure PyTorch nn.Module
- Attention mechanism implementation

**Refactoring Priority**: LOW
- Already independent
- Can optimize separately

---

### modules/utilities.py
**Lines**: 51 total
**metatomic/metatensor**: ⚪ NONE
- Helper functions (cutoff functions)

**Refactoring Priority**: MINIMAL
- Already simple and independent

---

### modules/adaptive_cutoff.py
**Lines**: 396 total
**metatomic/metatensor**: ⚪ NONE
- Pure tensor operations for adaptive cutoffs

**Refactoring Priority**: LOW
- Already independent
- Complex logic, avoid breaking

---

### modules/finetuning.py
**Lines**: Not analyzed (not critical path)
**Refactoring Priority**: LOW

---

### checkpoints.py
**Lines**: 546 total
**metatensor.TensorMap**: 🟢 MINIMAL
- Lines: 3 (import), 121 (one usage)
- Usage: Creating scale TensorMap for checkpoint upgrades

**Refactoring Priority**: LOW
- Single use case
- Easy to replace or remove

---

### documentation.py
**Lines**: Not analyzed
**metatomic/metatensor**: ⚪ NONE
- Just type definitions

**Refactoring Priority**: MINIMAL

## Utility Files (metatrain/utils/)

### utils/data/dataset.py
**Lines**: ~600
**metatomic.System**: 🟡 IMPORTANT
- CollateFn produces List[System]
- unpack_batch returns List[System]

**metatensor.TensorMap**: 🟡 IMPORTANT
- CollateFn produces Dict[str, TensorMap] for targets
- unpack_batch returns Dict[str, TensorMap]

**Refactoring Priority**: HIGH
- Core data loading infrastructure
- Changes here affect all models, not just PET

---

### utils/loss.py
**Lines**: ~300
**metatensor.TensorMap**: 🔴 CRITICAL
- All loss functions operate on TensorMaps
- Iterates over blocks
- Extracts gradients from blocks

**Refactoring Priority**: HIGH (affects all models)
- Cannot change without breaking everything
- Alternative: Add parallel "simple" loss functions

---

### utils/metrics.py
**Lines**: ~400
**metatensor.TensorMap**: 🔴 CRITICAL
- All metrics aggregate over TensorMap blocks

**Refactoring Priority**: HIGH (affects all models)
- Similar to loss.py
- Requires TensorMap structure

---

### utils/evaluate_model.py
**metatomic.System**: 🟡 IMPORTANT
**metatensor.TensorMap**: 🟡 IMPORTANT
- Calls model.forward(systems, outputs)
- Returns Dict[str, TensorMap]

**Refactoring Priority**: MEDIUM
- Thin wrapper, follows model interface

---

### utils/scaler.py
**metatensor.TensorMap**: 🟡 IMPORTANT
- Scales TensorMap blocks

**Refactoring Priority**: MEDIUM
- Operates on TensorMaps

---

### utils/additive.py
**metatomic.System**: 🟡 IMPORTANT
**metatensor.TensorMap**: 🟡 IMPORTANT
- CompositionModel uses both

**Refactoring Priority**: MEDIUM

## Refactoring Impact Matrix

| File | metatomic Impact | metatensor Impact | Refactor Difficulty | Benefit |
|------|------------------|-------------------|---------------------|---------|
| **modules/structures.py** | 🔴 HIGH | 🟢 LOW | ⭐⭐⭐ Medium | ⭐⭐⭐⭐⭐ Very High |
| **model.py** | 🟡 MEDIUM | 🔴 HIGH | ⭐⭐⭐⭐⭐ Very Hard | ⭐⭐⭐ Medium |
| **utils/loss.py** | ⚪ NONE | 🔴 HIGH | ⭐⭐⭐⭐⭐ Very Hard | ⭐⭐ Low |
| **utils/metrics.py** | ⚪ NONE | 🔴 HIGH | ⭐⭐⭐⭐ Hard | ⭐⭐ Low |
| **utils/data/dataset.py** | 🟡 MEDIUM | 🟡 MEDIUM | ⭐⭐⭐⭐ Hard | ⭐⭐⭐ Medium |
| **trainer.py** | ⚪ NONE | ⚪ NONE | ⭐ Easy | ⭐⭐⭐⭐ High |
| **modules/nef.py** | ⚪ NONE | ⚪ NONE | ⭐⭐ Easy | ⭐⭐⭐⭐ High |
| **checkpoints.py** | ⚪ NONE | 🟢 LOW | ⭐ Easy | ⭐ Low |

## Recommended Refactoring Order

### Phase 1: Low-Hanging Fruit (Low Risk, High Benefit)
1. **trainer.py** - Simplify training loop, remove unnecessary code
2. **modules/nef.py** - Optimize NEF operations (already independent)
3. **checkpoints.py** - Remove TensorMap from checkpoint upgrades

**Estimated Effort**: 2-3 days
**Risk**: LOW
**Benefit**: Code clarity, minor performance

### Phase 2: Replace metatomic.System (Medium Risk, Very High Benefit)
1. Create `AtomicSystem` class in `modules/structures.py`
2. Implement neighbor list computation or pre-computation
3. Update `systems_to_batch()` to accept `AtomicSystem`
4. Update `utils/data/dataset.py` to produce `AtomicSystem`

**Estimated Effort**: 1-2 weeks
**Risk**: MEDIUM (neighbor list bugs possible)
**Benefit**: Remove metatomic dependency entirely

### Phase 3: Simplify TensorMap Usage in PET (High Risk, Medium Benefit)
1. Change `model.py` outputs to `Dict[str, torch.Tensor]`
2. Add wrapper to convert tensors → TensorMaps for loss/metrics
3. Keep existing utils/loss.py and utils/metrics.py unchanged
4. Simplify internal PET code significantly

**Estimated Effort**: 2-3 weeks
**Risk**: MEDIUM-HIGH (many changes, but with backward compat)
**Benefit**: Simpler PET code, easier to understand

### Phase 4: Replace TensorMap Completely (Very High Risk, Low Benefit)
1. Rewrite utils/loss.py for simple tensors
2. Rewrite utils/metrics.py for simple tensors
3. Update all models (not just PET!)
4. Update all tests

**Estimated Effort**: 1-2 months
**Risk**: VERY HIGH (affects entire codebase)
**Benefit**: Remove metatensor dependency, but breaks compatibility

## Recommendation

**Start with Phase 1 + Phase 2 only.**

This gives you:
- ✅ No metatomic dependency
- ✅ Simpler PET internal code
- ✅ Keep existing loss/metrics infrastructure (battle-tested)
- ✅ Maintain compatibility with other models
- ✅ Reasonable effort (3-4 weeks total)

**Avoid Phase 4 unless**:
- You're willing to rewrite all models
- You have extensive test coverage
- You don't need backward compatibility

## Critical Files to NOT Change (Unless Necessary)

1. **utils/loss.py** - Works correctly, complex logic
2. **utils/metrics.py** - Same as above
3. **modules/nef.py** - PET-specific, already optimal
4. **modules/transformer.py** - Core architecture, well-tested

## Files That Are Safe to Refactor

1. **modules/structures.py** - Isolated, clear interface
2. **trainer.py** - High-level, easy to simplify
3. **checkpoints.py** - Minor usage
4. **model.py** - Can simplify internals without changing interface