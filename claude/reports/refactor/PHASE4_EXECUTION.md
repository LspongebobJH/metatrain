# Phase 4: Complete Metatensor Removal - Execution Log

**Start**: 2026-06-23  
**Goal**: Remove ALL metatensor dependencies (100% completion)  
**Estimated Time**: 15-20 hours  
**Status**: IN PROGRESS

---

## Strategy

### Output Format Design Decision

After analysis, using **flat dict format**:

```python
# For each output (e.g., "energy", "forces"):
{
    "energy": {
        "values": torch.Tensor,      # [n_systems] or [n_atoms, ...]
        "system_indices": torch.Tensor,  # [n_atoms] which system each atom belongs to
        "atom_indices": torch.Tensor,    # [n_atoms] within-system atom indices
        "per_atom": bool,                # True if per-atom, False if per-system
    },
    "forces": {
        "values": torch.Tensor,      # [n_atoms, 3]
        "system_indices": torch.Tensor,
        "atom_indices": torch.Tensor,
        "per_atom": True,
    }
}
```

**Rationale**: 
- Simple to understand and debug
- No complex block/key structure needed
- Easy to aggregate (sum over atoms, etc.)
- Standard PyTorch operations work directly

---

## Execution Plan

### Phase 4.1: Rewrite Output Methods (8-10 hours)

1. ✅ Create SimplePrediction dataclass
2. 🔄 Rewrite `_get_output_atomic_predictions()` → returns dict
3. Rewrite `_get_output_last_layer_features()` → returns dict
4. Rewrite `_get_output_features()` → returns dict
5. Rewrite `_get_cutoff_stats()` → returns dict
6. Handle additive contributions without TensorMap

### Phase 4.2: Update Trainer (3-4 hours)

7. Modify loss computation for dict format
8. Update metrics for dict format
9. Handle force sign convention
10. Test training loop

### Phase 4.3: Update Supporting Code (3-4 hours)

11. Update Scaler for dict format
12. Update additive models
13. Update checkpoints if needed
14. Remove metatensor imports

### Phase 4.4: Testing (3-4 hours)

15. Update all PET tests
16. Run equivalence tests
17. Debug issues
18. Final validation

---

## Progress Tracking

- [x] Phase 4.1.1: SimplePrediction created
- [ ] Phase 4.1.2: _get_output_atomic_predictions rewrite
- [ ] Phase 4.1.3: _get_output_last_layer_features rewrite
- [ ] Phase 4.1.4: _get_output_features rewrite
- [ ] Phase 4.1.5: _get_cutoff_stats rewrite
- [ ] Phase 4.1.6: Additive contributions
- [ ] Phase 4.2: Trainer updates
- [ ] Phase 4.3: Supporting code
- [ ] Phase 4.4: Testing

---

Starting with the most complex: `_get_output_atomic_predictions()`
