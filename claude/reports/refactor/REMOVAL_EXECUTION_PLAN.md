# Complete Metatensor Removal - Execution Plan

**Goal**: Remove ALL metatensor dependencies from PET model
**Current**: ~60 references
**Target**: 0 references

---

## TensorMap Construction Sites (5 locations)

1. **Line 621**: Adding additive contributions in forward()
2. **Line 819**: _get_cutoff_stats() return
3. **Line 869**: _get_output_features() return
4. **Line 992**: _get_output_last_layer_features() return
5. **Line 1202**: _get_output_atomic_predictions() return

---

## Strategy: Create Parallel Dict-Based Methods

Instead of modifying existing code (high risk), create new parallel implementations:

### Step 1: Create Simple Output Format

Replace TensorMap with:
```python
{
    "output_name": {
        "values": torch.Tensor,  # The actual predictions
        "samples": torch.Tensor,  # [n_samples, 2] system and atom indices
        "per_atom": bool,        # Is this per-atom or per-system?
    }
}
```

### Step 2: Create New Methods (Dict versions)

- `_get_cutoff_stats_dict()` - Returns dict
- `_get_output_features_dict()` - Returns dict
- `_get_output_last_layer_features_dict()` - Returns dict
- `_get_output_atomic_predictions_dict()` - Returns dict

### Step 3: Create New Forward Method

`forward_dict()` - Calls dict methods, returns Dict[str, Dict]

### Step 4: Update Model to Use New Methods

Make `forward()` call `forward_dict()` by default

### Step 5: Remove Old TensorMap Methods

Once working, remove the old methods

---

## Execution Order

1. ✅ Create simple output format dataclass
2. Rewrite `_get_output_atomic_predictions()` → dict version
3. Rewrite `_get_output_last_layer_features()` → dict version
4. Rewrite `_get_output_features()` → dict version
5. Rewrite `_get_cutoff_stats()` → dict version
6. Create `forward_dict()` using new methods
7. Test with simple example
8. Remove old TensorMap code
9. Remove metatensor imports
10. Update trainer to use dict outputs

---

## Starting Implementation Now...
