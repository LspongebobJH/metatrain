# PET Dependency Analysis - Executive Summary

## Overview

This analysis examines the PET (Point Edge Transformer) model's dependencies on metatensor and metatomic, with a focus on identifying what is critical for correctness versus what can be simplified during refactoring.

## Key Findings

### 1. Dependency Scope

**metatensor Usage**: 
- 26 locations across model.py, checkpoints.py, and tests
- Primary use: TensorMap/TensorBlock for model outputs and targets
- Secondary use: Labels for metadata

**metatomic Usage**:
- 8 locations in model.py, 4 in modules/structures.py
- Primary use: System object for atomic structures
- Critical use: Neighbor list computation and access

### 2. Critical Path Analysis

The data flows through PET in this sequence:

```
DataLoader → CollateFn → unpack_batch() → List[metatomic.System]
    ↓
systems_to_batch() converts to 11 batched tensors
    ↓
PET forward pass (pure PyTorch on tensors)
    ↓
_get_atomic_predictions_tmaps() converts back to TensorMaps
    ↓
Loss/Metrics operate on TensorMaps
```

**Critical Bottleneck**: Only 2 functions bridge the metatomic/metatensor world:
1. `systems_to_batch()`: System → tensors (model input)
2. `_get_atomic_predictions_tmaps()`: tensors → TensorMap (model output)

### 3. What MUST Be Preserved

#### 3.1 Neighbor List Format (CRITICAL)
- Format: `[n_edges, 5]` tensor with columns `[center, neighbor, shift_x, shift_y, shift_z]`
- Full lists required (both i→j and j→i)
- **Location**: `modules/structures.py:52`
- **Why**: NEF array conversion depends on exact format

#### 3.2 NEF Array Operations (CRITICAL)
- PET's core data structure: `[n_nodes, n_edges_per_node, features]`
- Functions in `modules/nef.py` convert edge lists to NEF layout
- **Why**: Entire attention mechanism operates on NEF arrays
- **Note**: Independent of metatomic/metatensor, PET-specific

#### 3.3 TensorMap Block Structure (CRITICAL FOR LOSS)
- Loss functions iterate over TensorMap blocks
- Each block = different species/components
- **Location**: `utils/loss.py:177`, `model.py:1196`
- **Why**: Multi-species models, gradient handling

#### 3.4 systems_to_batch() Outputs (CRITICAL)
- 11 specific tensor outputs
- Most complex: `reverse_neighbor_index`, `edge_vectors`, `padding_mask`
- **Location**: `modules/structures.py:116-321`
- **Why**: All model layers depend on these exact formats

### 4. What Can Be Simplified

#### 4.1 Replace metatomic.System ✅
**Difficulty**: Moderate
**Impact**: High reduction in dependencies

Current System usage:
- `.positions`, `.types`, `.cell`, `.device`, `len()`
- `.get_neighbor_list(options)` → neighbor list

Can create lightweight replacement:
```python
class AtomicSystem:
    positions: torch.Tensor     # [n_atoms, 3]
    atomic_numbers: torch.Tensor  # [n_atoms]
    cell: torch.Tensor          # [3, 3]
    neighbor_list: torch.Tensor # [n_edges, 5]
```

**Benefit**: Remove metatomic dependency entirely

#### 4.2 Simplify TensorMap Usage ✅
**Difficulty**: High (affects many files)
**Impact**: High reduction in complexity

Current TensorMap usage:
- Wraps predictions/targets with metadata
- Loss iterates over blocks
- Metrics aggregate over blocks

Alternative approach:
- Use simple `Dict[str, torch.Tensor]` for predictions/targets
- Track metadata separately (species, gradients)
- Simplify loss/metrics to operate on flat tensors

**Tradeoff**: Loses some structure but vastly simpler

#### 4.3 Inline labels/metadata ✅
**Difficulty**: Low
**Impact**: Moderate reduction

metatensor.Labels usage:
- Mostly for metadata (atom indices, component names)
- Can be replaced with torch.Tensor or simple dicts

**Benefit**: No Labels objects needed

### 5. Refactoring Strategy Recommendations

#### Phase 1: Isolate Critical Dependencies (Low Risk)
1. Keep metatomic.System and metatensor.TensorMap
2. Focus on simplifying PET internals:
   - Optimize NEF operations
   - Simplify transformer layers
   - Remove unnecessary abstractions

#### Phase 2: Replace metatomic.System (Medium Risk)
1. Create `AtomicSystem` class with same interface
2. Implement neighbor list computation (or pre-compute)
3. Update `systems_to_batch()` to accept AtomicSystem
4. **Risk**: Neighbor list computation is complex (PBC, adaptive cutoffs)

#### Phase 3: Replace TensorMap (High Risk)
1. Change model outputs to `Dict[str, torch.Tensor]`
2. Rewrite loss functions for flat tensors
3. Update metrics for flat tensors
4. Handle gradients (forces) differently
5. **Risk**: Affects training loop, loss, metrics, evaluation

#### Phase 4: Remove All External Dependencies (Highest Risk)
1. Complete Phases 1-3
2. Remove metatensor and metatomic from imports
3. Update all tests
4. Verify numerical equivalence

### 6. Recommended Approach

**Conservative** (Recommended for production):
- Do NOT replace TensorMap initially
- Replace metatomic.System with simple wrapper
- Keep existing loss/metrics infrastructure
- Focus on performance optimizations within PET

**Aggressive** (For research/experimentation):
- Replace both System and TensorMap
- Flatten all data structures
- Simplify loss/metrics significantly
- Accept risk of temporary bugs

### 7. Files by Refactoring Priority

**High Priority** (Most impact, least risk):
- `modules/structures.py` - Simplify neighbor list handling
- `modules/nef.py` - Optimize NEF operations
- `modules/transformer.py` - Simplify attention layers

**Medium Priority** (Moderate impact and risk):
- `model.py` - Simplify forward pass
- `trainer.py` - Streamline training loop

**Low Priority** (High risk, uncertain benefit):
- `utils/loss.py` - Requires TensorMap replacement
- `utils/metrics.py` - Requires TensorMap replacement

## Conclusion

The PET model's dependence on metatomic/metatensor is concentrated in two key functions:
1. Input conversion: `systems_to_batch()`
2. Output conversion: `_get_atomic_predictions_tmaps()`

**Most valuable refactoring**: Replace metatomic.System with a simpler structure. This removes one major dependency with moderate effort.

**Most risky refactoring**: Replace TensorMap structure. This affects loss, metrics, and training loop. Only do this if there's a compelling reason.

**Best strategy**: Phase 1 → Phase 2, then evaluate before Phase 3.

---

## Quick Reference

**Total metatensor imports**: 3 files (model.py, checkpoints.py, test files)
**Total metatomic imports**: 2 files (model.py, modules/structures.py)

**TensorMap construction sites**: 6 locations in model.py
**System access sites**: 4 locations in modules/structures.py

**Files requiring changes to remove metatomic**: 2-3 files
**Files requiring changes to remove metatensor**: 15+ files

**Recommendation**: Remove metatomic first, evaluate metatensor separately.
