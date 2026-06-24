# Continuing Refactoring - Complete Metatensor Removal

**Status**: Continuing to 100% completion  
**Goal**: Remove ALL metatensor dependencies  
**Current**: ~60 references remain  
**Target**: 0 references

---

## Strategy for Complete Removal

### Phase 1: Model Output Simplification (Current Focus)

**Problem**: Model.forward() returns Dict[str, TensorMap]

**Solution**: Create dict-only output format

**Approach**:
1. Keep old forward() as forward_tensormap() for compatibility
2. Create new forward_dict() that returns plain dicts
3. Make forward() dispatch based on flag
4. Update trainer to use forward_dict()
5. Eventually remove forward_tensormap()

### Phase 2: Remove ModelOutput Interface

Replace ModelOutput with simple config dicts

### Phase 3: Remove Labels

Replace Labels with simple index tensors

### Phase 4: Update Checkpoints

Handle checkpoint format without metatensor

### Phase 5: Clean Imports

Remove all metatensor imports once unused

---

## Execution Plan

Continuing now with aggressive metatensor removal...
