# Simplification Strategy

**Date**: 2026-06-23
**Status**: Planning
**Goal**: Map out the exact simplification strategy for each component

---

## Key Insight from Code Inspection

### Current metatensor/metatomic Usage in PET Model

From initial code inspection, PET model (model.py) has **38 references** to TensorMap/TensorBlock/System.

**Critical imports**:
```python
import metatensor.torch as mts
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import (
    AtomisticModel, ModelCapabilities, ModelMetadata,
    ModelOutput, NeighborListOptions, System
)
```

### Data Flow (Current)

```
ASE Atoms objects
    ↓
metatomic.System (with neighbor lists stored as TensorBlocks)
    ↓
systems_to_batch() [pet/modules/structures.py]
    ↓
Batch tensors: positions, centers, neighbors, species, cells, etc.
    ↓
PET model forward()
    ↓
TensorMap outputs (model predictions)
    ↓
Trainer processes TensorMap for loss computation
```

---

## Simplification Strategy by Component

### 1. Data Structures

#### Current: metatomic.System
- Stores positions, types, cell as TensorBlocks
- Neighbor lists as TensorBlocks with complex metadata
- Device-aware, supports batching

#### Target: Simple Python dict or dataclass
```python
@dataclass
class SimpleSystem:
    positions: torch.Tensor  # [n_atoms, 3]
    types: torch.Tensor      # [n_atoms] (atomic numbers)
    cell: torch.Tensor       # [3, 3]
    pbc: torch.Tensor        # [3] (bool)
    neighbors: torch.Tensor  # [n_pairs, 2] (center_idx, neighbor_idx)
    shifts: torch.Tensor     # [n_pairs, 3] (cell shifts)
    distances: Optional[torch.Tensor] = None  # [n_pairs]
```

**Key change**: No TensorBlock wrapper, direct tensors

#### Current: metatensor.TensorMap (outputs)
- Complex structure with samples/components/properties Labels
- Supports sparse representations
- Gradients metadata

#### Target: Simple dict of tensors
```python
{
    "energy": torch.Tensor,  # [batch_size] or [batch_size, 1]
    "forces": torch.Tensor,  # [n_atoms, 3]
    "stress": torch.Tensor,  # [batch_size, 3, 3] (if requested)
    # Additional outputs as needed
}
```

**Key change**: Flatten complex metadata, use simple dicts

---

### 2. Model Interface Simplification

#### Current: PET(ModelInterface)
```python
class PET(ModelInterface[ModelHypers]):
    def forward(self, systems: List[System], ...) -> Dict[str, TensorMap]:
        # Complex TensorMap construction
        return {target: TensorMap(...)}
```

#### Target: PET(torch.nn.Module)
```python
class PET(torch.nn.Module):
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # Simple dict of tensors
        return {"energy": ..., "forces": ...}
```

**Benefits**:
- Standard PyTorch interface
- Easy to debug (no wrapper layers)
- Simple to extend

---

### 3. Batch Preparation (structures.py)

#### Current: systems_to_batch()
```python
def systems_to_batch(
    systems: List[System],  # metatomic.System
    options: NeighborListOptions,
    ...
) -> Tuple[torch.Tensor, ...]:  # 11 return values!
    # Extract data from System objects
    # Concatenate neighbor lists
    # Build metatensor Labels
```

#### Target: prepare_batch()
```python
def prepare_batch(
    systems: List[SimpleSystem],  # or List[Dict]
    cutoff: float,
    ...
) -> Dict[str, torch.Tensor]:
    return {
        "positions": torch.Tensor,
        "species": torch.Tensor,
        "cells": torch.Tensor,
        "centers": torch.Tensor,  # edge source
        "neighbors": torch.Tensor,  # edge target
        "cell_shifts": torch.Tensor,
        "system_indices": torch.Tensor,  # which system each atom belongs to
        "edge_mask": torch.Tensor,  # cutoff mask
        "batch_size": int,
        "n_atoms": int,
    }
```

**Benefits**:
- Single dict return (vs 11-tuple)
- Named keys (self-documenting)
- Easy to extend with new fields

---

### 4. Dataloader Simplification

#### Current: ASELMDB with metatensor conversion
```python
class ASELMDBDataset:
    def __getitem__(self, idx):
        atoms = self.db[idx]  # ASE Atoms
        system = self._atoms_to_system(atoms)  # → metatomic.System
        return system, targets  # targets as TensorMap
```

#### Target: ASELMDB with direct tensors
```python
class ASELMDBDataset:
    def __getitem__(self, idx):
        atoms = self.db[idx]  # ASE Atoms
        system = self._atoms_to_dict(atoms)  # → Dict[str, torch.Tensor]
        return system, targets  # targets as simple dict
```

**Key changes**:
- Remove `metatomic.System` construction
- Remove `TensorMap` construction for targets
- Direct conversion to PyTorch tensors

---

### 5. Trainer Simplification

#### Current: Processes TensorMap outputs
```python
outputs = model(systems)  # Dict[str, TensorMap]
for name, output_tm in outputs.items():
    pred = output_tm.block().values  # Extract tensor
    loss += criterion(pred, target.block().values)
```

#### Target: Processes dict outputs directly
```python
outputs = model(batch)  # Dict[str, torch.Tensor]
loss = criterion(outputs["energy"], targets["energy"])
if "forces" in targets:
    loss += criterion(outputs["forces"], targets["forces"])
```

**Benefits**:
- No .block().values extraction
- Simpler loss computation
- Direct tensor operations

---

### 6. Critical Files to Modify (Priority Order)

1. **src/metatrain/pet/modules/structures.py** [321 lines]
   - Replace systems_to_batch() signature and implementation
   - Remove TensorBlock/System dependencies
   - Return dict instead of 11-tuple

2. **src/metatrain/pet/model.py** [1523 lines]
   - Change forward() signature: List[System] → Dict[str, torch.Tensor]
   - Change return type: Dict[str, TensorMap] → Dict[str, torch.Tensor]
   - Remove ModelInterface inheritance → torch.nn.Module
   - Remove TensorMap construction logic

3. **src/metatrain/pet/trainer.py** [939 lines]
   - Update to handle dict inputs/outputs
   - Remove TensorMap processing
   - Simplify loss computation

4. **src/metatrain/utils/data/ase_db_datasets.py** [~450 lines]
   - Modify __getitem__ to return dict instead of System
   - Remove TensorMap target construction

5. **src/metatrain/pet/checkpoints.py** [545 lines]
   - Update save/load to work with simplified model
   - Consider backward compatibility

---

### 7. Utilities to Preserve

These utils are needed by PET and should be kept:

- **neighbor_lists.py** - Neighbor list computation (already optimized)
- **scaler.py** - Target normalization
- **additive/** - Composition models (if used)
- **sum_over_atoms.py** - Reduction operations
- **dtype.py**, **device.py** - Type/device handling

---

### 8. Utilities to Remove/Simplify

- **abc.py** - ModelInterface abstraction (remove)
- **long_range.py** - If not used by PET
- **data/atomic_basis_helpers.py** - Complex metadata handling
- **data/target_info.py** - Simplify target specification
- **testing/** - Most test utilities

---

## Implementation Plan

### Step 1: Create Baseline Tests (In Progress)
- Agent creating test_pet_model_baseline.py
- Will capture current I/O behavior

### Step 2: Define Simple Data Structures
- Create `simple_structures.py` with SimpleSystem dataclass
- Create conversion utilities (ASE → SimpleSystem)

### Step 3: Modify structures.py
- Rewrite systems_to_batch() to use SimpleSystem
- Return dict instead of tuple
- Test output equivalence

### Step 4: Modify Model Forward
- Update PET.forward() signature
- Remove TensorMap construction
- Return simple dict
- Test output equivalence

### Step 5: Modify Dataloader
- Update ASELMDB to return SimpleSystem
- Remove TensorMap targets
- Test batch equivalence

### Step 6: Modify Trainer
- Update to handle new I/O formats
- Simplify loss computation
- Test training step equivalence

### Step 7: Update Checkpoints
- Ensure save/load works
- Consider compatibility layer if needed

### Step 8: Cleanup
- Remove unused imports
- Remove dead code
- Update documentation

---

## Risk Mitigation

### High-Risk Changes
1. **structures.py modifications** - Affects all data flow
   - Mitigation: Test each transformation step independently
   
2. **Model I/O format changes** - Affects training and inference
   - Mitigation: Keep old code commented until tests pass

3. **Checkpoint compatibility** - Could break model loading
   - Mitigation: Write converter or compatibility layer

### Testing Strategy
- Baseline tests capture current behavior
- Unit tests for each modified function
- Integration test for full training loop
- Compare outputs at each boundary

---

## Success Metrics

✅ **No metatensor/metatomic imports** in PET code  
✅ **Simple dict-based I/O** throughout pipeline  
✅ **All baseline tests pass** with equivalent outputs  
✅ **Training converges** to same loss values  
✅ **Checkpoints** save and load correctly  

---

## Next Steps

1. Wait for baseline tests to complete
2. Create simple_structures.py
3. Start with structures.py refactoring
4. Validate each step with tests

---

## Notes

- Keep changes incremental and testable
- Commit after each successful modification
- Document any behavioral changes
- If tests fail, revert and try different approach
