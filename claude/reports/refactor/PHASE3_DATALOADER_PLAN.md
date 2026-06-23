# Phase 3: ASELMDB Dataloader Simplification Plan

**Date**: 2026-06-23  
**Status**: Planning Phase  
**Priority**: HIGH - Critical for Phase 3 completion

---

## Executive Summary

This document provides a detailed plan for simplifying the ASELMDB dataloader from metatensor.TensorMap-based targets to simple dictionary-based targets that work directly with PyTorch tensors. This simplification removes the metatensor dependency from the data loading pipeline while preserving all necessary functionality for PET training.

---

## 1. Current Architecture Analysis

### 1.1 Current Data Flow

```
ASE DB File
    ↓
AseDBDatasetCustomized.__getitem__(idx)
    ↓
1. Load ASE Atoms object
2. Convert to metatomic.System via systems_to_torch()
3. Build TensorMap targets via build_target_tensormaps()
    - build_energy_tensormap() → TensorMap with optional gradients
    - build_non_conservative_force_tensormap() → TensorMap
    - build_non_conservative_stress_tensormap() → TensorMap
    ↓
Return namedtuple(system=System, energy=TensorMap, ...)
    ↓
Batching via AseDBCollateFn
    ↓
1. Concatenate multiple Atoms → List[System]
2. Build batched TensorMaps
3. Serialize to buffers
4. Return packed blob
    ↓
Unpacking in trainer
    ↓
1. unpack_batch() → (systems, targets_dict, extra_dict)
2. Each target is a TensorMap with metatensor structure
```

### 1.2 Current TensorMap Structure

#### Energy TensorMap (with gradients)
```python
TensorMap(
    keys=Labels(["_"], [[0]]),  # Single key
    blocks=[
        TensorBlock(
            values=[[E1], [E2], ...],  # shape [n_systems, 1]
            samples=Labels(["system"], [[0], [1], ...]),
            components=[],  # Empty for scalar
            properties=Labels("energy", [[0]]),
            gradients={
                "positions": TensorBlock(  # Forces as -gradient
                    values=[[fx1, fy1, fz1], ...],  # shape [total_atoms, 3, 1]
                    samples=Labels(["sample", "atom"], [[0, 0], [0, 1], ...]),
                    components=[Labels(["xyz"], [[0], [1], [2]])],
                    properties=Labels("energy", [[0]])
                ),
                "strain": TensorBlock(  # Stress/virial as gradient
                    values=[[[sxx, sxy, ...]], ...],  # shape [n_systems, 3, 3, 1]
                    samples=Labels(["sample"], [[0], [1], ...]),
                    components=[
                        Labels(["xyz_1"], [[0], [1], [2]]),
                        Labels(["xyz_2"], [[0], [1], [2]])
                    ],
                    properties=Labels("energy", [[0]])
                )
            }
        )
    ]
)
```

#### Non-Conservative Forces TensorMap
```python
TensorMap(
    keys=Labels(["_"], [[0]]),
    blocks=[
        TensorBlock(
            values=[[fx, fy, fz], ...],  # shape [total_atoms, 3, 1]
            samples=Labels(["system", "atom"], [[0, 0], [0, 1], [1, 0], ...]),
            components=[Labels(["xyz"], [[0], [1], [2]])],
            properties=Labels("non_conservative_forces", [[0]])
        )
    ]
)
```

#### Non-Conservative Stress TensorMap
```python
TensorMap(
    keys=Labels(["_"], [[0]]),
    blocks=[
        TensorBlock(
            values=[[[sxx, sxy, ...]], ...],  # shape [n_systems, 3, 3, 1]
            samples=Labels(["sample"], [[0], [1], ...]),
            components=[
                Labels(["xyz_1"], [[0], [1], [2]]),
                Labels(["xyz_2"], [[0], [1], [2]])
            ],
            properties=Labels("non_conservative_stress", [[0]])
        )
    ]
)
```

### 1.3 Key Observations

1. **TensorMap is overkill**: For PET, all targets use a single key "_" = 0, making the multi-key structure unnecessary
2. **Gradients as attachments**: Forces and stress are stored as gradient blocks of energy, not as standalone values
3. **Complex sample labels**: Labels encode system and atom indices, but this can be inferred from tensor shapes
4. **Component labels**: xyz labels are always the same [0, 1, 2], providing no additional information
5. **Property labels**: Single property per target, making labels redundant
6. **Sign conventions**: Forces stored as -gradient (negated), stress/virial stored differently
7. **Batching complexity**: Serialization to buffers and unpacking adds overhead

---

## 2. Simplified Architecture Design

### 2.1 New Data Flow

```
ASE DB File
    ↓
SimpleAseDBDataset.__getitem__(idx)
    ↓
1. Load ASE Atoms object
2. Extract positions, types, cell, pbc → SimpleSystem dataclass
3. Build target dict directly from atoms.calc.results
    - energy: scalar tensor
    - forces: [n_atoms, 3] tensor (if requested)
    - stress: [3, 3] tensor (if requested)
    ↓
Return dict:
{
    "system": SimpleSystem,
    "targets": {
        "energy": tensor,
        "forces": tensor,  # optional
        "stress": tensor   # optional
    },
    "metadata": {
        "structure_index": int,
        "n_atoms": int
    }
}
    ↓
Batching via simple_collate_fn()
    ↓
1. Stack/concatenate system fields
2. Concatenate target tensors
3. Build index mappings
4. Return dict of tensors
    ↓
Trainer receives dict directly
    ↓
No unpacking needed - direct tensor access
```

### 2.2 New Target Dictionary Structure

#### Per-Sample (Single Structure)
```python
{
    "energy": torch.tensor([E], dtype=torch.float64),  # shape [1]
    "forces": torch.tensor([[fx1, fy1, fz1], ...], dtype=torch.float64),  # [n_atoms, 3]
    "stress": torch.tensor([[sxx, sxy, sxz], ...], dtype=torch.float64),  # [3, 3]
}
```

#### Batched (Multiple Structures)
```python
{
    "energy": torch.tensor([E1, E2, ...], dtype=torch.float64),  # [batch_size]
    "forces": torch.tensor([[fx, fy, fz], ...], dtype=torch.float64),  # [total_atoms, 3]
    "stress": torch.tensor([[[s11, ...]], ...], dtype=torch.float64),  # [batch_size, 3, 3]
    
    # Index mappings for unpacking batched data
    "atom_to_system": torch.tensor([0, 0, 0, 1, 1, ...], dtype=torch.long),  # [total_atoms]
    "n_atoms_per_system": torch.tensor([n1, n2, ...], dtype=torch.long),  # [batch_size]
}
```

---

## 3. Implementation Plan

### 3.1 Create SimpleAseDBDataset

**File**: `src/metatrain/utils/data/simple_ase_db.py` (new file)

**Key changes from AseDBDatasetCustomized**:

1. **Remove TensorMap construction**: Direct tensor creation
2. **Remove metatensor imports**: Pure PyTorch
3. **Simplified __getitem__**: Return dict instead of namedtuple with TensorMaps
4. **Remove gradient attachment logic**: Forces/stress are separate dict entries

```python
class SimpleAseDBDataset(AseDBDataset):
    """
    Simplified ASE DB dataset that returns plain tensors instead of TensorMaps.
    """
    
    def __init__(self, conf_targets, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.conf_targets = conf_targets
        conf_energy = conf_targets["energy"]
        
        # Determine what targets to load
        self.load_energy = True
        self.load_forces = conf_energy.get("forces", False)
        self.load_stress = conf_energy.get("stress", False)
        self.load_virial = conf_energy.get("virial", False)
        
        # Check for non-conservative targets
        self.load_nc_forces = "non_conservative_forces" in conf_targets
        self.load_nc_stress = "non_conservative_stress" in conf_targets
    
    def __getitem__(self, idx: int) -> dict:
        """
        Return a sample as a dictionary.
        
        Returns:
            {
                "system": SimpleSystem with neighbor list,
                "targets": dict of tensors,
                "metadata": dict with auxiliary info
            }
        """
        atoms = self.get_atoms(idx)
        
        # Convert to SimpleSystem
        system = SimpleSystem(
            positions=torch.tensor(atoms.positions, dtype=torch.float64),
            types=torch.tensor(atoms.numbers, dtype=torch.long),
            cell=torch.tensor(atoms.cell.array, dtype=torch.float64),
            pbc=torch.tensor(atoms.pbc, dtype=torch.bool),
        )
        
        # Extract targets from ASE calculator results
        targets = {}
        results = atoms.calc.results
        
        if self.load_energy:
            targets["energy"] = torch.tensor([results["energy"]], dtype=torch.float64)
        
        if self.load_forces:
            # Forces are stored with positive sign (physical forces, not gradients)
            targets["forces"] = torch.tensor(results["forces"], dtype=torch.float64)
        
        if self.load_stress or self.load_virial:
            # Get stress in 3x3 format (not Voigt)
            stress = atoms.get_stress(voigt=False)
            if self.load_virial:
                # Convert stress to virial: virial = -stress * volume
                virial = -stress * atoms.cell.volume
                targets["stress"] = torch.tensor(virial, dtype=torch.float64)
            else:
                targets["stress"] = torch.tensor(stress, dtype=torch.float64)
        
        # Handle non-conservative targets if requested
        if self.load_nc_forces:
            targets["non_conservative_forces"] = torch.tensor(
                results["forces"], dtype=torch.float64
            )
        
        if self.load_nc_stress:
            stress = atoms.get_stress(voigt=False)
            targets["non_conservative_stress"] = torch.tensor(
                stress, dtype=torch.float64
            )
        
        metadata = {
            "structure_index": idx,
            "n_atoms": len(atoms),
        }
        
        return {
            "system": system,
            "targets": targets,
            "metadata": metadata,
        }
```

### 3.2 Create Simple Collate Function

**File**: `src/metatrain/utils/data/simple_collate.py` (new file)

**Purpose**: Batch multiple samples into a single dict of tensors

```python
def simple_collate_fn(batch: List[dict]) -> dict:
    """
    Collate a batch of samples into a single dictionary.
    
    Args:
        batch: List of dicts from SimpleAseDBDataset.__getitem__
    
    Returns:
        {
            "systems": List[SimpleSystem],  # Each with neighbor list
            "targets": {
                "energy": [batch_size] tensor,
                "forces": [total_atoms, 3] tensor,
                "stress": [batch_size, 3, 3] tensor,
                "atom_to_system": [total_atoms] index tensor,
                "n_atoms_per_system": [batch_size] tensor,
            },
            "metadata": {
                "structure_indices": [batch_size] tensor,
                "batch_size": int,
            }
        }
    """
    batch_size = len(batch)
    systems = [sample["system"] for sample in batch]
    
    # Build atom index mapping
    n_atoms_per_system = torch.tensor(
        [len(s.positions) for s in systems], dtype=torch.long
    )
    atom_to_system = torch.repeat_interleave(
        torch.arange(batch_size), n_atoms_per_system
    )
    
    # Collate targets
    targets = {}
    
    # Energy: stack across batch dimension
    if "energy" in batch[0]["targets"]:
        targets["energy"] = torch.cat(
            [sample["targets"]["energy"] for sample in batch]
        )  # [batch_size]
    
    # Forces: concatenate across atoms
    if "forces" in batch[0]["targets"]:
        targets["forces"] = torch.cat(
            [sample["targets"]["forces"] for sample in batch], dim=0
        )  # [total_atoms, 3]
    
    # Stress: stack across batch dimension
    if "stress" in batch[0]["targets"]:
        targets["stress"] = torch.stack(
            [sample["targets"]["stress"] for sample in batch], dim=0
        )  # [batch_size, 3, 3]
    
    # Add index mappings
    targets["atom_to_system"] = atom_to_system
    targets["n_atoms_per_system"] = n_atoms_per_system
    
    # Collate metadata
    metadata = {
        "structure_indices": torch.tensor(
            [sample["metadata"]["structure_index"] for sample in batch],
            dtype=torch.long
        ),
        "batch_size": batch_size,
    }
    
    return {
        "systems": systems,
        "targets": targets,
        "metadata": metadata,
    }
```

### 3.3 Update Neighbor List Computation

**Decision**: Compute neighbor lists in the collate function, not in __getitem__

**Rationale**:
- Neighbor list computation requires cutoff radius from model
- Model is not available in dataset __getitem__
- Computing during collation allows passing cutoff from trainer

**Implementation**: Add neighbor list computation step in collate function

```python
def simple_collate_fn_with_nl(
    batch: List[dict],
    cutoff: float,
    full_list: bool = True,
) -> dict:
    """
    Collate function that also computes neighbor lists.
    """
    # First do standard collation
    collated = simple_collate_fn(batch)
    
    # Compute neighbor lists for each system
    for system in collated["systems"]:
        system.compute_neighbor_list(cutoff, full_list)
    
    return collated
```

### 3.4 Update Trainer Integration

**File**: `src/metatrain/pet/trainer.py`

**Key changes**:

1. **Replace CollateFn with simple_collate_fn**
2. **Remove unpack_batch() call**
3. **Update batch iteration to use dict access**
4. **Pass cutoff to collate function**

```python
# Old code:
collate_fn = CollateFn(target_keys, callables, ...)
dataloader = DataLoader(..., collate_fn=collate_fn)
systems, targets, extra = unpack_batch(batch)

# New code:
collate_fn = lambda batch: simple_collate_fn_with_nl(
    batch, cutoff=self.model.cutoff
)
dataloader = DataLoader(..., collate_fn=collate_fn)
systems = batch["systems"]
targets = batch["targets"]
metadata = batch["metadata"]
```

---

## 4. Compatibility Mapping

### 4.1 TensorMap → Dict Mapping

| Old TensorMap Access | New Dict Access | Notes |
|---------------------|----------------|-------|
| `energy_tmap.block().values` | `targets["energy"]` | Direct tensor, shape [batch_size] |
| `energy_tmap.block().gradient("positions").values` | `targets["forces"]` | Separate dict entry, NO NEGATION |
| `energy_tmap.block().gradient("strain").values` | `targets["stress"]` | Separate dict entry, shape [batch_size, 3, 3] |
| `energy_tmap.block().samples` | `metadata["structure_indices"]` | Just indices, no Labels object |
| `force_tmap.block().values` | `targets["non_conservative_forces"]` | Direct tensor |
| `force_tmap.block().samples` | `targets["atom_to_system"]` | Index mapping for atom → system |

### 4.2 Sign Convention Changes

**CRITICAL**: Sign conventions must match PET expectations

| Quantity | ASE Convention | Old TensorMap | New Dict | PET Expects |
|----------|---------------|---------------|----------|-------------|
| Forces | +F (physical) | -F (as gradient) | +F | ? NEED TO CHECK |
| Stress | +stress | +stress*volume (as gradient) | +stress | ? NEED TO CHECK |
| Virial | -stress*V | -virial (as gradient) | -stress*V | ? NEED TO CHECK |

**Action Required**: Check PET model forward() to verify expected signs

### 4.3 Metadata Preserved

Current TensorMap metadata that **IS** used by PET:

1. **Sample indices**: System/structure indices → Keep as `metadata["structure_indices"]`
2. **Atom counts**: Implicit in shapes → Keep as `targets["n_atoms_per_system"]`
3. **Atom-to-system mapping**: Implicit in samples → Keep as `targets["atom_to_system"]`

Current TensorMap metadata that **IS NOT** used by PET:

1. **Component labels**: Always xyz [0,1,2] → Remove
2. **Property labels**: Always single property → Remove
3. **Keys**: Always single key "_"=0 → Remove
4. **Contiguity markers**: Internal metatensor detail → Remove

---

## 5. Testing Strategy

### 5.1 Unit Tests for SimpleAseDBDataset

**File**: `tests/utils/data/test_simple_ase_db.py`

Tests needed:
1. **Load single structure**: Verify all tensors have correct shapes and values
2. **Load with forces**: Check forces are present and correct sign
3. **Load with stress**: Check stress tensor shape and values
4. **Load with virial**: Verify virial = -stress * volume conversion
5. **Missing data**: Handle structures without forces/stress gracefully
6. **Non-conservative targets**: Verify separate loading

### 5.2 Unit Tests for Collate Function

**File**: `tests/utils/data/test_simple_collate.py`

Tests needed:
1. **Batch single structure**: Verify shapes are [1, ...] not [..., ]
2. **Batch multiple structures**: Verify concatenation along correct dimensions
3. **Index mappings**: Verify atom_to_system is correct
4. **Neighbor lists**: Verify NL computed correctly with specified cutoff
5. **Variable atom counts**: Test with structures of different sizes

### 5.3 Integration Test: End-to-End

**File**: `tests/pet/test_dataloader_integration.py`

Test workflow:
1. Create small ASE DB with 3-5 structures
2. Load with SimpleAseDBDataset
3. Create DataLoader with simple_collate_fn
4. Iterate one batch
5. Verify batch can be fed to PET model forward()
6. Verify loss computation works

### 5.4 Equivalence Test: Old vs New

**File**: `tests/pet/test_dataloader_equivalence.py`

Critical validation:
1. Load same structures with old and new dataloaders
2. Extract tensors from TensorMaps
3. Compare with new dict tensors element-wise
4. Verify all values match within numerical tolerance
5. Check sign conventions are consistent

**Pseudo-code**:
```python
def test_equivalence():
    # Load with old dataloader
    old_dataset = AseDBDatasetCustomized(...)
    old_sample = old_dataset[0]
    old_energy = old_sample.energy.block().values
    old_forces = -old_sample.energy.block().gradient("positions").values  # Note negation
    
    # Load with new dataloader
    new_dataset = SimpleAseDBDataset(...)
    new_sample = new_dataset[0]
    new_energy = new_sample["targets"]["energy"]
    new_forces = new_sample["targets"]["forces"]
    
    # Compare
    assert torch.allclose(old_energy, new_energy)
    assert torch.allclose(old_forces, new_forces)  # Check if signs match
```

---

## 6. Migration Checklist

### 6.1 Implementation Order

- [ ] **Step 1**: Create SimpleAseDBDataset class
- [ ] **Step 2**: Create simple_collate_fn function
- [ ] **Step 3**: Create simple_collate_fn_with_nl wrapper
- [ ] **Step 4**: Write unit tests for dataset
- [ ] **Step 5**: Write unit tests for collate function
- [ ] **Step 6**: Create equivalence test
- [ ] **Step 7**: Run equivalence test and fix any discrepancies
- [ ] **Step 8**: Update trainer to use new dataloader (optional flag at first)
- [ ] **Step 9**: Run integration test
- [ ] **Step 10**: Verify training runs with new dataloader
- [ ] **Step 11**: Remove old dataloader code
- [ ] **Step 12**: Update documentation

### 6.2 Backwards Compatibility

**Strategy**: Dual implementation during transition

1. Keep old AseDBDatasetCustomized temporarily
2. Add `use_simple_loader=True` flag to trainer
3. Switch between old and new based on flag
4. Once validated, remove old implementation

### 6.3 Risk Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Sign convention mismatch | Medium | High | Equivalence tests |
| Missing metadata | Low | Medium | Compare with old loader |
| Batching errors | Medium | High | Comprehensive unit tests |
| Performance regression | Low | Low | Benchmark both loaders |
| Neighbor list bugs | Medium | High | Test against metatomic NL |

---

## 7. Performance Considerations

### 7.1 Expected Improvements

1. **No TensorMap construction**: Saves object allocation overhead
2. **No metatensor operations**: Eliminates library call overhead
3. **Direct tensor access**: No need to extract values from TensorMap
4. **Simpler batching**: No serialization/deserialization of TensorMaps
5. **Reduced memory**: No Labels objects, component arrays, etc.

### 7.2 Profiling Plan

**Benchmark both implementations**:
1. Time __getitem__ for single sample (100 iterations)
2. Time collate_fn for batch (100 iterations)
3. Time full epoch iteration (1000 samples)
4. Measure memory usage per batch
5. Compare end-to-end training speed (10 epochs)

**Expected speedup**: 10-20% reduction in data loading time

---

## 8. Documentation Updates

### 8.1 User-Facing Changes

**None** - This is an internal refactoring. Users provide the same config files and get the same training behavior.

### 8.2 Developer Documentation

Update developer docs to explain:
1. New SimpleAseDBDataset class
2. Dict-based target format
3. How to access targets in model/trainer
4. Migration guide from old TensorMap-based code

### 8.3 Code Comments

Add comprehensive docstrings to:
1. SimpleAseDBDataset.__getitem__
2. simple_collate_fn
3. Index mapping tensor definitions
4. Sign convention explanations

---

## 9. Follow-up Tasks

After dataloader simplification is complete:

1. **Update PET model.py**: Modify forward() to accept dict targets
2. **Update trainer.py**: Remove TensorMap processing
3. **Update loss computation**: Work with dict targets
4. **Update evaluation**: Handle dict outputs
5. **Update checkpointing**: May need to update format
6. **Remove metatensor dependency**: From requirements if fully removed

---

## 10. Open Questions

### 10.1 Critical Questions Needing Answers

1. **Q**: What sign convention does PET expect for forces?  
   **A**: NEED TO CHECK model.py forward() and loss computation
   
2. **Q**: Does PET need stress or virial, and in what form?  
   **A**: NEED TO CHECK config examples and model code
   
3. **Q**: Are there any special per-atom properties PET needs from targets?  
   **A**: NEED TO CHECK if any per-atom targets exist beyond forces
   
4. **Q**: Does PET use any TensorMap metadata for bookkeeping?  
   **A**: NEED TO CHECK trainer.py evaluation and logging code
   
5. **Q**: Should neighbor lists be computed in dataset or collate?  
   **A**: RECOMMEND collate_fn (decided above, but confirm with team)

### 10.2 Investigation Needed

- [ ] Check PET model forward() signature and expected input format
- [ ] Check PET loss computation and how it accesses forces/stress
- [ ] Check evaluation code and metric computation
- [ ] Check if any code relies on TensorMap.keys or .blocks iteration
- [ ] Verify no code relies on gradient blocks being attached to energy

---

## 11. Success Criteria

This refactoring is complete when:

1. ✅ SimpleAseDBDataset loads all targets correctly
2. ✅ simple_collate_fn batches correctly with proper index mappings
3. ✅ Equivalence test passes (old vs new loaders give same tensors)
4. ✅ Integration test passes (full training loop works)
5. ✅ No metatensor imports in dataloader code
6. ✅ All unit tests pass
7. ✅ Training converges identically with new loader
8. ✅ Code is cleaner and easier to understand
9. ✅ Documentation is updated

---

## Summary

The ASELMDB dataloader simplification removes metatensor.TensorMap dependencies by:

1. **Replacing TensorMaps with dicts of tensors** for all targets
2. **Separating forces/stress from energy** instead of using gradient blocks
3. **Using simple index mappings** instead of metatensor.Labels
4. **Computing neighbor lists in collate_fn** instead of dataset
5. **Direct tensor operations** instead of metatensor library calls

This simplification maintains all functionality while making the code clearer, faster, and removing a major dependency.
