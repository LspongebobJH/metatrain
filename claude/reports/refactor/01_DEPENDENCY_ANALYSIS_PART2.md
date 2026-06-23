# PET Model Dependency Analysis - Part 2: Critical Dependencies & Refactoring Strategy

## 5. Critical Dependencies That MUST Be Preserved

### 5.1 Neighbor List Format ⚠️ CRITICAL

**What**: The neighbor list must be in metatomic format with specific structure.

**Why Critical**: 
- PET's NEF (Node Edge Feature) representation depends on exact neighbor list format
- Message passing requires both forward and backward edges
- Adaptive cutoffs require per-atom cutoff modification

**Current Implementation**:
```python
# In modules/structures.py:52
neighbor_list = system.get_neighbor_list(neighbor_list_options)
nl_values = neighbor_list.samples.values  # [n_edges, 5]
centers = nl_values[:, 0]                 # center atom indices
neighbors = nl_values[:, 1]               # neighbor atom indices
cell_shifts = nl_values[:, 2:]            # [shift_x, shift_y, shift_z]
```

**Refactoring Impact**:
- If replacing metatomic.System, must provide equivalent neighbor list interface
- Edge ordering matters for correctness
- Full lists (both i->j and j->i) are required

**Files Affected**: `modules/structures.py:52`, `modules/nef.py` (entire file)

### 5.2 NEF Array Representation ⚠️ CRITICAL

**What**: Node Edge Feature arrays with shape `[n_nodes, n_edges_per_node, features]`

**Why Critical**:
- Core data structure for PET's attention mechanism
- Enables efficient batched attention over variable-size neighborhoods
- Required for bidirectional message passing

**Current Implementation**:
```python
# In modules/nef.py:get_nef_indices()
# Converts edge arrays [n_edges, ...] to NEF layout [n_nodes, max_neighbors, ...]
nef_indices, nef_to_edges_neighbor, nef_mask = get_nef_indices(
    centers, num_neighbors, n_edges_per_node
)
```

**Refactoring Impact**:
- This is PET-specific and independent of metatomic/metatensor
- Should NOT be changed unless fundamentally redesigning PET architecture
- Can be simplified if we control neighbor list format

**Files Affected**: `modules/nef.py` (entire file), `modules/transformer.py` (attention operations)

### 5.3 TensorMap Structure for Outputs ⚠️ CRITICAL

**What**: All predictions and targets are metatensor.TensorMap objects

**Why Critical**:
- Loss functions expect TensorMap structure to iterate over blocks
- Each block can have different species, components, properties
- Gradient computation (forces, stress) relies on TensorMap gradients
- Evaluation metrics aggregate over TensorMap blocks

**Current Implementation**:
```python
# In model.py:1196
atomic_predictions_tmap_dict[output_name] = TensorMap(
    keys=self.component_labels[output_name][output_idx][layer_idx].keys,
    blocks=blocks_for_this_output
)
```

**Refactoring Impact**:
- Loss computation in `utils/loss.py` iterates over TensorMap blocks
- Metrics in `utils/metrics.py` aggregate over blocks
- If replacing metatensor, must provide equivalent block-based structure
- Alternative: Flatten to simple tensors and track metadata separately

**Files Affected**: 
- `model.py:615, 813, 863, 986, 1196`
- `utils/loss.py:143` (compute_flattened)
- `utils/metrics.py` (all metric accumulators)
- `trainer.py:539, 707` (loss and metric computation)

### 5.4 systems_to_batch() Output Format ⚠️ CRITICAL

**What**: Converts List[System] to batched tensors for model forward pass

**Why Critical**:
- Only interface between metatomic.System and PET internals
- All downstream processing depends on these exact outputs
- Edge vector computation requires positions + cell information

**Current Output Signature**:
```python
(
    element_indices_nodes,        # [n_atoms] int - species index
    element_indices_neighbors,    # [n_atoms, max_neighbors] int - neighbor species
    edge_vectors,                 # [n_atoms, max_neighbors, 3] float - cartesian vectors
    edge_distances,               # [n_atoms, max_neighbors] float - distances
    padding_mask,                 # [n_atoms, max_neighbors] bool - valid neighbors
    reverse_neighbor_index,       # [n_atoms * max_neighbors] int - reverse edges
    cutoff_factors,               # [n_atoms, max_neighbors] float - cutoff weights
    system_indices,               # [n_atoms] int - system membership
    sample_labels,                # Labels - metatensor metadata
    species,                      # [n_atoms] int - original atomic numbers
    atomic_cutoffs_stats,         # Optional[Dict] - adaptive cutoff info
)
```

**Refactoring Impact**:
- This is the PRIMARY interface to replace
- All 11 outputs are used somewhere in the model
- `edge_vectors` computation requires PBC handling: `positions[neighbors] - positions[centers] + cell_shifts @ cell`
- `reverse_neighbor_index` is complex - requires correct neighbor list ordering

**Files Affected**: 
- `modules/structures.py:116-321` (entire function)
- `model.py:444` (call site)

### 5.5 Gradient Computation for Forces ⚠️ CRITICAL

**What**: Forces computed as gradients of energy w.r.t. positions

**Why Critical**:
- Conservative forces require `edge_vectors.requires_grad = True`
- Must use manual attention for double backward compatibility
- TensorMap gradient blocks must be properly structured

**Current Implementation**:
```python
# In model.py:471
use_manual_attention = edge_vectors.requires_grad and self.training

# In trainer.py:507
with torch.set_grad_enabled(
    any(target_info.gradients for target_info in train_targets.values())
):
```

**Refactoring Impact**:
- Gradient computation is torch autograd - independent of metatomic/metatensor
- BUT: TensorMap gradient blocks add complexity to loss/metrics
- Simplification possible if we flatten structure

**Files Affected**: 
- `model.py:471` (manual attention decision)
- `trainer.py:507, 677` (gradient enabling)
- `utils/loss.py:170` (gradient extraction from TensorMap)

## 6. Dependencies That Can Be Simplified or Removed

### 6.1 metatomic.System → Custom AtomicSystem ✅ SIMPLIFIABLE

**Current Usage**: metatomic.System wraps atomic positions, species, cell, neighbor lists

**Simplification Strategy**:
```python
@dataclass
class AtomicSystem:
    positions: torch.Tensor      # [n_atoms, 3]
    species: torch.Tensor        # [n_atoms] - atomic numbers
    cell: torch.Tensor           # [3, 3]
    neighbor_list: NeighborList  # Custom neighbor list structure
    device: torch.device
    
    def __len__(self) -> int:
        return len(self.positions)
```

**Benefits**:
- Removes dependency on metatomic package
- Simpler structure, easier to understand
- Direct control over neighbor list format
- Can optimize for PET's specific needs

**Migration Path**:
1. Create `AtomicSystem` class in `modules/data_structures.py`
2. Create adapter functions to convert from metatomic.System
3. Update `systems_to_batch()` to accept both types
4. Gradually migrate utilities to use `AtomicSystem`

### 6.2 metatensor.TensorMap → Dict[str, torch.Tensor] ✅ SIMPLIFIABLE

**Current Usage**: TensorMap provides block-based structure for multi-species outputs

**Simplification Strategy**:
```python
# Instead of TensorMap with blocks per species:
{
    "energy": torch.Tensor,                    # [n_systems, 1]
    "forces": torch.Tensor,                    # [n_atoms, 3]
    "energy_per_atom": torch.Tensor,           # [n_atoms, 1]
    "energy_species_breakdown": {
        1: torch.Tensor,  # hydrogen
        6: torch.Tensor,  # carbon
        ...
    }
}
```

**Benefits**:
- Removes dependency on metatensor package
- Simpler data structures
- Easier debugging and inspection
- More Pythonic (dicts vs TensorMap blocks)
- Faster development iteration

**Challenges**:
- Loss functions currently iterate over TensorMap blocks
- Metrics aggregate over blocks
- Atomic basis targets use TensorMap sparsification
- Need to rewrite loss/metrics to work with flat tensors

**Migration Path**:
1. Create new output format specification
2. Update model forward to return Dict[str, torch.Tensor]
3. Rewrite loss functions to work with flat tensors
4. Rewrite metrics to work with flat tensors
5. Update trainer to handle new format

### 6.3 Additive Models (CompositionModel, ZBL) ⚠️ PRESERVE BUT ISOLATE

**Current Usage**: Additive contributions to energy predictions

**Simplification Strategy**:
- Keep functionality but make it optional
- Move to separate module with clear interface
- Don't require metatensor internally

**Files Affected**:
- `utils/additive.py` (CompositionModel, ZBL)
- `model.py:21` (imports)
- `model.py:147-158` (initialization)
- `trainer.py:193-205` (training composition model)

### 6.4 Scaler ⚠️ PRESERVE BUT SIMPLIFY

**Current Usage**: Scales targets and predictions

**Simplification Strategy**:
- Keep scaling functionality
- Simplify interface to work with plain tensors
- Remove TensorMap-specific code

**Files Affected**:
- `utils/scaler.py` (Scaler class)
- `model.py:30` (import)
- `trainer.py:208-217` (training scaler)

## 7. Refactoring Strategy: Three-Phase Approach

### Phase 1: Interface Abstraction (Low Risk)

**Goal**: Abstract metatomic/metatensor behind clean interfaces

**Steps**:
1. Create `modules/data_structures.py`:
   - `AtomicSystem` dataclass
   - `NeighborList` dataclass
   - Conversion functions from metatomic.System

2. Create `modules/output_structures.py`:
   - Simple dict-based output format
   - Conversion functions to/from TensorMap

3. Update `systems_to_batch()` to accept both System and AtomicSystem

4. Add unit tests for conversions

**Validation**: All existing tests pass with conversions

**Estimated Effort**: 2-3 days

### Phase 2: Core Model Migration (Medium Risk)

**Goal**: Replace metatomic.System usage in model.py

**Steps**:
1. Update model.forward() signature to accept `List[AtomicSystem]`
2. Update all methods in model.py
3. Keep conversion layer at trainer level (trainer still uses metatomic)
4. Update tests to use AtomicSystem

**Validation**: 
- All model tests pass
- Training works with conversion layer
- Inference works with conversion layer

**Estimated Effort**: 3-5 days

### Phase 3: Full Decoupling (Higher Risk)

**Goal**: Remove metatensor TensorMap from outputs

**Steps**:
1. Design new output format (nested dicts of tensors)
2. Update model output structure
3. Rewrite loss functions for flat tensors
4. Rewrite metrics for flat tensors
5. Update trainer completely
6. Update evaluation utilities

**Validation**:
- All tests pass
- Training converges as before
- Evaluation metrics match
- Checkpoint compatibility (migration needed)

**Estimated Effort**: 5-7 days

## 8. Risk Assessment

### High Risk Areas

1. **Neighbor List Computation**
   - Risk: Breaking edge ordering breaks message passing
   - Mitigation: Extensive unit tests comparing against metatomic
   - Validation: Compare neighbor lists element-by-element

2. **Gradient Computation**
   - Risk: Breaking autograd for forces/stress
   - Mitigation: Test gradient computation at each step
   - Validation: Compare gradients numerically

3. **Loss Function Changes**
   - Risk: Different block iteration could change training dynamics
   - Mitigation: Verify loss computation matches exactly
   - Validation: Compare loss values on same batch pre/post refactor

### Medium Risk Areas

1. **TensorMap Block Iteration**
   - Different iteration order could affect determinism
   - Need to ensure consistent ordering

2. **Checkpoint Compatibility**
   - Old checkpoints won't load in new format
   - Need checkpoint migration utility

### Low Risk Areas

1. **NEF Array Operations**
   - Purely internal to PET
   - Well-tested
   - Independent of metatomic/metatensor

2. **Transformer Layers**
   - Pure PyTorch operations
   - Independent of data format

## 9. Recommended Next Steps

1. **Immediate**: Create Phase 1 abstractions
   - Start with `AtomicSystem` dataclass
   - Add conversion utilities
   - Write comprehensive unit tests

2. **Short-term**: Migrate model.py (Phase 2)
   - Update function signatures
   - Keep conversion at trainer boundary
   - Validate training still works

3. **Medium-term**: Consider Phase 3
   - Evaluate if metatensor removal is worth the effort
   - TensorMap may provide value for multi-species handling
   - Could keep TensorMap but remove metatomic dependency

4. **Long-term**: Performance optimization
   - Profile neighbor list computation
   - Optimize NEF conversions
   - Consider JIT compilation of critical paths

## 10. Key Files for Refactoring

### Must Modify
- `src/metatrain/pet/modules/structures.py` - Primary interface layer
- `src/metatrain/pet/model.py` - Forward pass and output creation
- `src/metatrain/pet/trainer.py` - Training loop and batch handling

### Should Review
- `src/metatrain/pet/modules/nef.py` - NEF operations (keep as-is)
- `src/metatrain/pet/modules/transformer.py` - Attention (keep as-is)
- `src/metatrain/utils/loss.py` - Loss computation (may need updates)
- `src/metatrain/utils/metrics.py` - Metrics (may need updates)

### Can Ignore Initially
- `src/metatrain/pet/modules/adaptive_cutoff.py` - Independent utility
- `src/metatrain/pet/modules/utilities.py` - Helper functions
- `src/metatrain/pet/modules/finetuning.py` - Transfer learning
- `src/metatrain/pet/checkpoints.py` - Checkpoint versioning

## 11. Testing Strategy

### Unit Tests
- [ ] `AtomicSystem` creation and properties
- [ ] Conversion from metatomic.System
- [ ] Neighbor list format validation
- [ ] `systems_to_batch()` output shapes
- [ ] Edge vector computation (PBC handling)
- [ ] Reverse neighbor index correctness

### Integration Tests
- [ ] Full forward pass with AtomicSystem
- [ ] Gradient computation for forces
- [ ] Loss computation matches
- [ ] Training convergence matches
- [ ] Checkpoint save/load

### Regression Tests
- [ ] Energy predictions match
- [ ] Force predictions match
- [ ] Stress predictions match
- [ ] Training metrics match
- [ ] Evaluation metrics match

## 12. Summary of Findings

### Critical Dependencies (MUST PRESERVE)
1. Neighbor list format: `[center, neighbor, shift_x, shift_y, shift_z]`
2. NEF array representation for attention
3. Output structure for loss/metrics (TensorMap or equivalent)
4. Gradient computation flow for forces
5. `systems_to_batch()` interface and outputs

### Simplifiable Dependencies
1. metatomic.System → Custom AtomicSystem
2. metatensor.TensorMap → Dict[str, torch.Tensor] (optional)
3. Additive models (can be isolated)
4. Scaler (can be simplified)

### Independent Components
1. NEF operations (`modules/nef.py`)
2. Transformer layers (`modules/transformer.py`)
3. Adaptive cutoff logic
4. Attention mechanisms

### Recommended Approach
- Start with Phase 1 (abstraction layer)
- Evaluate Phase 2 (remove metatomic) - **HIGH PRIORITY**
- Consider Phase 3 (remove metatensor) - **EVALUATE BENEFIT/COST**
