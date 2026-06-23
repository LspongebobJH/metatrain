# TensorMap → Dict Compatibility Mapping

**Date**: 2026-06-23  
**Purpose**: Document exact mapping between old TensorMap structure and new dict structure  
**Status**: Reference Document

---

## Overview

This document provides a precise mapping between the current TensorMap-based target representation and the simplified dict-based representation. It documents what metadata is actually used by PET and what can be safely removed.

---

## 1. Energy Target Mapping

### Old: TensorMap with Gradients

```python
# Energy TensorMap structure
energy_tensormap = TensorMap(
    keys=Labels(["_"], torch.tensor([[0]])),
    blocks=[
        TensorBlock(
            values=torch.tensor([[E1], [E2], ...]),  # shape [batch_size, 1]
            samples=Labels(["system"], torch.tensor([[0], [1], ...])),
            components=[],
            properties=Labels("energy", torch.tensor([[0]])),
            gradients={
                "positions": TensorBlock(
                    values=-forces,  # NEGATED! shape [total_atoms, 3, 1]
                    samples=Labels(
                        ["sample", "atom"],
                        torch.tensor([[0, 0], [0, 1], [0, 2], [1, 0], ...])
                    ),
                    components=[Labels(["xyz"], torch.tensor([[0], [1], [2]]))],
                    properties=Labels("energy", torch.tensor([[0]]))
                ),
                "strain": TensorBlock(
                    values=stress_or_virial,  # shape [batch_size, 3, 3, 1]
                    samples=Labels(["sample"], torch.tensor([[0], [1], ...])),
                    components=[
                        Labels(["xyz_1"], torch.tensor([[0], [1], [2]])),
                        Labels(["xyz_2"], torch.tensor([[0], [1], [2]]))
                    ],
                    properties=Labels("energy", torch.tensor([[0]]))
                )
            }
        )
    ]
)
```

### New: Simple Dict

```python
targets = {
    "energy": torch.tensor([E1, E2, ...], dtype=torch.float64),  # [batch_size]
    "forces": torch.tensor([[fx, fy, fz], ...], dtype=torch.float64),  # [total_atoms, 3]
    "stress": torch.tensor([[[s11, s12, s13], ...]], dtype=torch.float64),  # [batch_size, 3, 3]
}
```

### Mapping Rules

| TensorMap Field | Dict Equivalent | Notes |
|----------------|-----------------|-------|
| `keys` | None | Always single key `["_"]` = 0, removed |
| `block().values` | `targets["energy"]` | Squeezed from [N, 1] → [N] |
| `block().samples` | Implicit from batch_size | System indices 0..N-1 |
| `block().components` | None | Empty list, removed |
| `block().properties` | None | Always single property, removed |
| `gradient("positions").values` | `targets["forces"]` | **SIGN FLIPPED**: TensorMap stores -F, dict stores +F |
| `gradient("positions").samples` | `metadata["atom_to_system"]` | Atom→system mapping extracted |
| `gradient("strain").values` | `targets["stress"]` or `targets["virial"]` | Squeezed from [N, 3, 3, 1] → [N, 3, 3] |
| `gradient("strain").samples` | Implicit from batch_size | System indices 0..N-1 |

### Critical Sign Convention

**IMPORTANT**: The TensorMap stores forces as **negative gradients** of energy:
```python
# Old TensorMap
gradient("positions").values = -forces  # Negated!

# New dict
targets["forces"] = forces  # Positive, as physically measured
```

PET must flip the sign when computing energy gradients for loss:
```python
# In loss computation
predicted_forces = -torch.autograd.grad(energy.sum(), positions)[0]  # Negate!
loss = (predicted_forces - target_forces).pow(2).mean()
```

---

## 2. Non-Conservative Forces Mapping

### Old: TensorMap

```python
nc_forces_tensormap = TensorMap(
    keys=Labels(["_"], torch.tensor([[0]])),
    blocks=[
        TensorBlock(
            values=torch.tensor([[[fx], [fy], [fz]], ...]),  # [total_atoms, 3, 1]
            samples=Labels(
                ["system", "atom"],
                torch.tensor([[0, 0], [0, 1], [1, 0], ...])
            ),
            components=[Labels(["xyz"], torch.tensor([[0], [1], [2]]))],
            properties=Labels("non_conservative_forces", torch.tensor([[0]]))
        )
    ]
)
```

### New: Simple Dict

```python
targets = {
    "non_conservative_forces": torch.tensor([[fx, fy, fz], ...], dtype=torch.float64)  # [total_atoms, 3]
}
```

### Mapping Rules

| TensorMap Field | Dict Equivalent | Notes |
|----------------|-----------------|-------|
| `keys` | None | Removed |
| `block().values` | `targets["non_conservative_forces"]` | Squeezed from [N, 3, 1] → [N, 3] |
| `block().samples["system"]` | `metadata["atom_to_system"]` | System index for each atom |
| `block().samples["atom"]` | Implicit from indexing | Atom indices 0..n_atoms-1 within system |
| `block().components[0]` | None | Always xyz [0, 1, 2], removed |
| `block().properties` | None | Always single property, removed |

### Sign Convention

Non-conservative forces are stored **without negation** (as-is):
```python
# Old TensorMap
block().values = forces  # No negation

# New dict
targets["non_conservative_forces"] = forces  # Same, no negation
```

---

## 3. Non-Conservative Stress Mapping

### Old: TensorMap

```python
nc_stress_tensormap = TensorMap(
    keys=Labels(["_"], torch.tensor([[0]])),
    blocks=[
        TensorBlock(
            values=torch.tensor([[[[s11], [s12], ...]], ...]),  # [batch_size, 3, 3, 1]
            samples=Labels(["sample"], torch.tensor([[0], [1], ...])),
            components=[
                Labels(["xyz_1"], torch.tensor([[0], [1], [2]])),
                Labels(["xyz_2"], torch.tensor([[0], [1], [2]]))
            ],
            properties=Labels("non_conservative_stress", torch.tensor([[0]]))
        )
    ]
)
```

### New: Simple Dict

```python
targets = {
    "non_conservative_stress": torch.tensor([[[s11, s12, s13], ...]], dtype=torch.float64)  # [batch_size, 3, 3]
}
```

### Mapping Rules

| TensorMap Field | Dict Equivalent | Notes |
|----------------|-----------------|-------|
| `keys` | None | Removed |
| `block().values` | `targets["non_conservative_stress"]` | Squeezed from [N, 3, 3, 1] → [N, 3, 3] |
| `block().samples` | Implicit from batch_size | System indices 0..N-1 |
| `block().components[0]` | None | Always xyz [0, 1, 2], removed |
| `block().components[1]` | None | Always xyz [0, 1, 2], removed |
| `block().properties` | None | Always single property, removed |

---

## 4. Metadata Actually Used by PET

### From TensorMap Structure

Based on analysis of `src/metatrain/pet/trainer.py` and `src/metatrain/pet/model.py`:

#### Used Metadata
1. **Energy values**: `block().values` → actual energy values
2. **Force values**: `gradient("positions").values` → actual forces (negated)
3. **Stress values**: `gradient("strain").values` → actual stress/virial
4. **Atom-to-system mapping**: Derived from `gradient("positions").samples["sample"]`
5. **Batch size**: Derived from `block().samples` length
6. **Per-system atom counts**: Derived by counting samples per system index

#### Unused Metadata
1. ~~Keys~~ - Always single key "_" = 0
2. ~~Component labels~~ - Always [0, 1, 2] for xyz
3. ~~Property labels~~ - Always single property per target
4. ~~Sample label names~~ - Names "system", "atom" not used, only values
5. ~~Gradient label names~~ - Names "positions", "strain" used for lookup, but could be implicit

### Required Metadata in New Format

The new dict format must provide:

```python
{
    # Actual target data
    "targets": {
        "energy": Tensor[batch_size],
        "forces": Tensor[total_atoms, 3],  # optional
        "stress": Tensor[batch_size, 3, 3],  # optional
    },
    
    # Essential index mappings
    "metadata": {
        "atom_to_system": Tensor[total_atoms],  # which system each atom belongs to
        "n_atoms_per_system": Tensor[batch_size],  # atom count for each system
        "batch_size": int,
        "total_atoms": int,
    }
}
```

---

## 5. What Can Be Removed

### Completely Unused

1. **Labels class and all label objects**
   - `Labels(["_"], [[0]])` for keys
   - `Labels(["system"], ...)` for samples
   - `Labels(["xyz"], ...)` for components
   - `Labels("energy", ...)` for properties

2. **TensorBlock class and nested structure**
   - Wrapping in blocks adds no value for single-key case
   - Direct tensor access is simpler

3. **TensorMap class and multi-key dispatch**
   - PET never uses multiple keys
   - Dict lookup by string key is sufficient

4. **Gradient attachment mechanism**
   - Forces/stress can be stored directly as dict entries
   - No need for special "gradient" concept

5. **Component/property dimensions**
   - Always [3] for xyz or [3, 3] for tensors
   - Redundant with tensor shape

### Can Be Simplified

1. **Sample indexing**
   - Old: `Labels(["sample", "atom"], [[0, 0], [0, 1], ...])`
   - New: `atom_to_system` tensor [0, 0, 0, 1, 1, ...]

2. **Batching**
   - Old: Serialize to buffers, pack blob, unpack
   - New: Simple torch.cat() / torch.stack()

3. **Metadata storage**
   - Old: Embedded in Labels objects
   - New: Separate "metadata" dict entry

---

## 6. Conversion Functions

### 6.1 TensorMap → Dict (For Testing)

```python
def tensormap_to_dict(energy_tmap: TensorMap, 
                      nc_forces_tmap: Optional[TensorMap] = None,
                      nc_stress_tmap: Optional[TensorMap] = None) -> Dict[str, torch.Tensor]:
    """Convert TensorMap representation to dict representation."""
    block = energy_tmap.block()
    
    targets = {
        "energy": block.values.squeeze(-1),  # [batch_size, 1] → [batch_size]
    }
    
    # Extract forces from positions gradient (SIGN FLIP!)
    if block.has_gradient("positions"):
        forces_block = block.gradient("positions")
        targets["forces"] = -forces_block.values.squeeze(-1)  # [N, 3, 1] → [N, 3], NEGATE
        
        # Build atom_to_system mapping
        atom_samples = forces_block.samples.values
        atom_to_system = atom_samples[:, 0]  # First column is "sample" (system index)
    else:
        atom_to_system = None
    
    # Extract stress from strain gradient
    if block.has_gradient("strain"):
        stress_block = block.gradient("strain")
        targets["stress"] = stress_block.values.squeeze(-1)  # [batch, 3, 3, 1] → [batch, 3, 3]
    
    # Add non-conservative targets if present
    if nc_forces_tmap is not None:
        nc_block = nc_forces_tmap.block()
        targets["non_conservative_forces"] = nc_block.values.squeeze(-1)
    
    if nc_stress_tmap is not None:
        nc_block = nc_stress_tmap.block()
        targets["non_conservative_stress"] = nc_block.values.squeeze(-1)
    
    # Build metadata
    batch_size = len(block.samples)
    metadata = {
        "batch_size": batch_size,
    }
    
    if atom_to_system is not None:
        metadata["atom_to_system"] = atom_to_system
        metadata["total_atoms"] = len(atom_to_system)
        # Count atoms per system
        n_atoms = torch.bincount(atom_to_system, minlength=batch_size)
        metadata["n_atoms_per_system"] = n_atoms
    
    return {"targets": targets, "metadata": metadata}
```

### 6.2 Dict → TensorMap (For Backward Compatibility)

```python
def dict_to_tensormap_energy(targets: Dict[str, torch.Tensor],
                             metadata: Dict[str, Any]) -> TensorMap:
    """Convert dict energy target back to TensorMap format (for testing)."""
    batch_size = metadata["batch_size"]
    
    # Energy block
    energy_values = targets["energy"].unsqueeze(-1)  # [batch] → [batch, 1]
    samples = Labels(["system"], torch.arange(batch_size).reshape(-1, 1))
    properties = Labels("energy", torch.tensor([[0]]))
    
    block = TensorBlock(
        values=energy_values,
        samples=samples,
        components=[],
        properties=properties
    )
    
    # Forces as positions gradient (SIGN FLIP!)
    if "forces" in targets:
        forces = targets["forces"]
        atom_to_system = metadata["atom_to_system"]
        total_atoms = len(forces)
        
        # Build atom indices within each system
        n_atoms = metadata["n_atoms_per_system"]
        atom_indices = torch.cat([torch.arange(n) for n in n_atoms])
        
        gradient_samples = Labels(
            ["sample", "atom"],
            torch.stack([atom_to_system, atom_indices], dim=1)
        )
        
        gradient_values = -forces.unsqueeze(-1)  # NEGATE and add property dim
        
        gradient_block = TensorBlock(
            values=gradient_values,
            samples=gradient_samples,
            components=[Labels(["xyz"], torch.tensor([[0], [1], [2]]))],
            properties=properties
        )
        block.add_gradient("positions", gradient_block)
    
    # Stress as strain gradient
    if "stress" in targets:
        stress = targets["stress"]
        stress_values = stress.unsqueeze(-1)  # [batch, 3, 3] → [batch, 3, 3, 1]
        
        gradient_block = TensorBlock(
            values=stress_values,
            samples=samples,
            components=[
                Labels(["xyz_1"], torch.tensor([[0], [1], [2]])),
                Labels(["xyz_2"], torch.tensor([[0], [1], [2]]))
            ],
            properties=properties
        )
        block.add_gradient("strain", gradient_block)
    
    keys = Labels(["_"], torch.tensor([[0]]))
    return TensorMap(keys, [block])
```

---

## 7. Testing Equivalence

### 7.1 Bidirectional Conversion Test

```python
def test_tensormap_dict_conversion():
    """Test that TensorMap ↔ Dict conversion is lossless (except structure)."""
    # Create sample TensorMap
    original_tmap = create_sample_tensormap()
    
    # Convert to dict
    data_dict = tensormap_to_dict(original_tmap)
    
    # Convert back to TensorMap
    reconstructed_tmap = dict_to_tensormap_energy(
        data_dict["targets"], 
        data_dict["metadata"]
    )
    
    # Check values match (accounting for sign flip)
    original_block = original_tmap.block()
    reconstructed_block = reconstructed_tmap.block()
    
    # Energy values should match exactly
    assert torch.allclose(original_block.values, reconstructed_block.values)
    
    # Force values should match exactly (after accounting for double negation)
    if original_block.has_gradient("positions"):
        orig_forces = original_block.gradient("positions").values
        recon_forces = reconstructed_block.gradient("positions").values
        assert torch.allclose(orig_forces, recon_forces)
    
    # Stress values should match exactly
    if original_block.has_gradient("strain"):
        orig_stress = original_block.gradient("strain").values
        recon_stress = reconstructed_block.gradient("strain").values
        assert torch.allclose(orig_stress, recon_stress)
```

### 7.2 Loss Computation Equivalence Test

```python
def test_loss_equivalence():
    """Test that loss computed from TensorMap vs dict is identical."""
    # Create sample predictions and targets in both formats
    pred_tmap, target_tmap = create_sample_tensormaps()
    pred_dict = tensormap_to_dict(pred_tmap)
    target_dict = tensormap_to_dict(target_tmap)
    
    # Compute loss using old TensorMap method
    loss_old = compute_loss_tensormap(pred_tmap, target_tmap)
    
    # Compute loss using new dict method
    loss_new = compute_loss_dict(pred_dict, target_dict)
    
    assert torch.allclose(loss_old, loss_new, rtol=1e-6)
```

---

## 8. Migration Checklist

### Code Changes Required

- [ ] **Dataloader** (`ase_db_datasets.py`)
  - [ ] Replace `build_target_tensormaps()` with `build_target_dict()`
  - [ ] Remove TensorMap imports
  - [ ] Update `__getitem__()` to return dict
  - [ ] Simplify `AseDBCollateFn` to stack/cat tensors

- [ ] **Model** (`model.py`)
  - [ ] Change `forward()` return type from `Dict[str, TensorMap]` → `Dict[str, Tensor]`
  - [ ] Remove TensorMap construction in output layers
  - [ ] Update all references to `.block().values` → dict access
  - [ ] Remove Labels creation

- [ ] **Trainer** (`trainer.py`)
  - [ ] Update `unpack_batch()` to handle dict format
  - [ ] Change loss computation to use dict format
  - [ ] Update metric computation (forces MAE, energy RMSE, etc.)
  - [ ] Remove TensorMap gradient access

- [ ] **Tests**
  - [ ] Create conversion test suite
  - [ ] Add equivalence tests for loss computation
  - [ ] Test batching/unbatching
  - [ ] Verify backward pass produces same gradients

### Validation Steps

1. **Unit tests**: Each component (dataloader, collate, model output)
2. **Integration test**: Full training loop for 10 steps
3. **Numerical equivalence**: Compare old vs new on same data
4. **Checkpoint compatibility**: Document format changes

---

## 9. Risk Assessment

### High Risk

1. **Sign flip for forces**: Forgetting to negate when converting TensorMap gradient → dict
   - **Mitigation**: Explicit tests, clear documentation, use helper functions

2. **Index mapping errors**: Incorrect `atom_to_system` mapping
   - **Mitigation**: Thorough testing with various batch sizes

3. **Loss computation changes**: Subtle differences in how losses are aggregated
   - **Mitigation**: Equivalence tests comparing old vs new

### Medium Risk

1. **Batch dimension handling**: Shape mismatches when batching
   - **Mitigation**: Clear shape documentation, assertions

2. **Metadata access**: Code expecting TensorMap labels breaking
   - **Mitigation**: Grep for all `.samples`, `.gradient()`, `.block()` access

### Low Risk

1. **Performance**: Dict access slightly different from TensorMap
   - **Impact**: Negligible, may even be faster

2. **Debugging**: Less structure in dict format
   - **Mitigation**: Good shape documentation, helpful error messages

---

## 10. Summary

### What's Being Removed
- `metatensor.TensorMap` class
- `metatensor.TensorBlock` class
- `metatensor.Labels` class
- Nested gradient structure
- Multi-key dispatch (always single key)
- Component/property labels (always same)

### What's Being Added
- Simple `Dict[str, Tensor]` for targets
- Explicit `atom_to_system` mapping tensor
- `n_atoms_per_system` count tensor
- Metadata dict for batch info

### What's Being Preserved
- All actual data (energies, forces, stress)
- Batching logic (just simplified)
- Loss computation (numerically identical)
- Training workflow (same API for trainer)

### Key Benefit
**Simplicity**: Direct tensor access, no abstraction overhead, easier debugging, standard PyTorch patterns.
