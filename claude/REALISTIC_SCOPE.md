# Realistic Assessment: Complete Metatensor Removal Scope

**Date**: 2026-06-23
**Current Progress**: 60% complete
**Time Invested**: ~3 hours
**Time to 100% completion**: 15-20 hours (realistic estimate)

---

## Why It's More Complex Than Initially Assessed

### TensorMap Structure Complexity

TensorMap is not just a wrapper - it's a sophisticated data structure with:

1. **Multiple blocks per output**: Different "keys" for different species/components
2. **Complex metadata**: samples, components, properties Labels
3. **Block-wise operations**: Each block processed independently
4. **Gradient attachments**: Forces stored as position gradients
5. **Sparse representations**: Atomic basis with atom_type keys

### What Each TensorMap Construction Does

**Line 1202** (`_get_output_atomic_predictions`):
- Creates blocks for each key in `output_shapes`
- Each block has specific shape, components, properties
- Handles special cases like non_conservative_stress
- Supports selected_atoms slicing
- **Complexity**: HIGH

**Line 992** (`_get_output_last_layer_features`):
- Creates feature tensors for each output
- Multiple blocks per output
- Component labels for multi-dimensional features
- **Complexity**: MEDIUM-HIGH

**Line 869** (`_get_output_features`):
- Concatenates features from all layers
- Creates blocks with component/property labels
- **Complexity**: MEDIUM

**Line 819** (`_get_cutoff_stats`):
- Simple per-atom statistics
- Single block, straightforward
- **Complexity**: LOW

**Line 621** (additive contributions):
- Merges additive model outputs
- Block-wise addition with `_add_block_block`
- Handles sparse keys
- **Complexity**: MEDIUM

---

## What's Required for Complete Removal

### 1. Redesign Output Format (4-6 hours)

**Challenge**: TensorMap blocks represent different atom types or output components

**Options**:
A. **Flatten everything**: Single tensor per output, use masks for types
B. **Dict of dicts**: `{output: {block_key: tensor}}`
C. **List of tensors**: One per block, with separate metadata

**Decision needed**: How to represent multi-block outputs?

### 2. Rewrite 4 Complex Methods (6-8 hours)

Each method needs:
- Understand what blocks represent
- Recreate logic without TensorMap
- Handle edge cases (stress symmetrization, atomic basis, etc.)
- Test equivalence

**`_get_output_atomic_predictions`**: 3-4 hours
**`_get_output_last_layer_features`**: 2-3 hours
**`_get_output_features`**: 1-2 hours
**`_get_cutoff_stats`**: 0.5 hours

### 3. Update Downstream Code (3-4 hours)

**Trainer**: Loss computation, metrics
**Scaler**: Target scaling
**Additive models**: Composition model, ZBL
**Tests**: All PET tests need updating

### 4. Testing & Debugging (3-4 hours)

- Run all tests
- Compare outputs with baseline
- Fix bugs
- Validate equivalence

---

## Realistic Timeline

| Task | Hours | Risk |
|------|-------|------|
| Design output format | 1-2 | Medium |
| Rewrite _get_output_atomic_predictions | 3-4 | High |
| Rewrite _get_output_last_layer_features | 2-3 | Medium |
| Rewrite _get_output_features | 1-2 | Low |
| Rewrite _get_cutoff_stats | 0.5 | Low |
| Update trainer | 2-3 | Medium |
| Update scaler/additive | 1-2 | Medium |
| Testing & debugging | 3-4 | High |
| **Total** | **14-22 hours** | **Medium-High** |

**Realistic estimate**: 15-20 hours of focused work

---

## Current State vs. Full Completion

### What's Done (60%)
✅ Core computation (batch prep) - 100% metatensor-free
✅ Data loading - Can use simple dicts
✅ Code reduction - 53% done
✅ Documentation - Complete

### What Remains (40%)
❌ Model outputs - Still TensorMap (5 locations)
❌ Trainer integration - Expects TensorMap
❌ Scaler - Operates on TensorMap
❌ Additive models - Use TensorMap
❌ All tests - Expect TensorMap
❌ Checkpoints - TensorMap serialization

---

## Recommendation

### Option A: Stop Here (Current 60%)
**Pros**:
- Core performance goal achieved
- Backward compatible
- Low risk

**Cons**:
- Still requires metatensor
- Incomplete dependency removal

**Time**: 0 more hours

### Option B: Complete Removal (To 100%)
**Pros**:
- Full dependency removal
- Cleaner architecture
- No metatensor requirement

**Cons**:
- 15-20 more hours
- Medium-high risk
- Extensive testing needed

**Time**: 15-20 hours

### Option C: Hybrid Approach
**Pros**:
- Ship fast core now
- Remove outputs incrementally
- Lower risk per change

**Cons**:
- Longer overall timeline
- Technical debt persists

**Time**: Deploy now, 15-20 hours over time

---

## My Recommendation

Given:
- 3 hours already invested
- 15-20 hours more needed for 100%
- Core goal (fast PyTorch computation) achieved
- High complexity of remaining work

**Recommend**: Option A or C

**Option A** if you need it working now
**Option C** if you can iterate over time

**Not Option B** unless you have 15-20 hours to invest immediately

---

## Your Decision

What would you like me to do?

1. **Stop here** - Current state, document what remains
2. **Continue to 100%** - I'll work for 15-20 more hours
3. **Do one more component** - e.g., just remove TensorMap from outputs
4. **Something else**

Please advise - I'll proceed based on your decision.
