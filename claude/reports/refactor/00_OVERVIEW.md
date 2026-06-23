# Refactoring Overview & Progress

**Date Started**: 2026-06-23  
**Status**: Phase 1 - Analysis  
**Goal**: Simplify metatrain to contain only PET model with pure PyTorch tensors

---

## Current Codebase Statistics

### Directory Sizes
- **Total experimental models**: 11M (to be removed)
- **GAP model**: 1.1M (to be removed)
- **LLPR model**: 1.8M (to be removed)
- **SOAP-BPNN model**: 3.6M (to be removed)
- **Utils directory**: 7.2M (to be heavily simplified)
- **PET model**: 5.7M (to be kept and simplified)

**Estimated removal**: ~17.5M of ~30M total (58% reduction from removals alone)

### PET Code Structure
- **model.py**: 1,523 lines (core model)
- **trainer.py**: 939 lines (training loop)
- **modules/structures.py**: 321 lines (data transformations - KEY FILE)
- **modules/transformer.py**: 552 lines (attention mechanism)
- **modules/adaptive_cutoff.py**: 395 lines
- **modules/nef.py**: 223 lines (Neighbor Embedding Function)
- **checkpoints.py**: 545 lines
- **Tests**: ~2,576 lines total

### Utils Dependencies
- **68 Python files** in src/metatrain/utils/
- Need to identify which are PET-critical vs removable

---

## Active Analysis Tasks

### Agent 1: PET Dependency Analysis (Running)
Analyzing:
- Model architecture and imports
- Trainer dependencies
- Metatensor/metatomic usage locations
- Data flow pipeline

Output: `claude/reports/refactor/01_DEPENDENCY_ANALYSIS.md`

### Agent 2: Dataloader Analysis (Running)
Analyzing:
- ASELMDB dataloader structure
- Data format transformations
- Conversion pipeline
- Simplification strategy

Output: `claude/reports/refactor/02_DATALOADER_ANALYSIS.md`

---

## Refactoring Phases

### Phase 1: Analysis & Baseline ⏳ IN PROGRESS
- [ ] Dependency analysis (Agent 1 running)
- [ ] Dataloader analysis (Agent 2 running)
- [ ] Create baseline tests
- [ ] Setup git branch

### Phase 2: Remove Non-PET Code ⏸️ PENDING
- [ ] Remove other models (GAP, LLPR, SOAP-BPNN, experimental)
- [ ] Remove non-PET tests
- [ ] Clean up imports
- **Estimated LOC removal**: ~50,000+ lines

### Phase 3: Simplify Data Structures ⏸️ PENDING
- [ ] Replace metatomic.System with plain dict/dataclass
- [ ] Replace metatensor.TensorMap with plain dict of tensors
- [ ] Simplify structures.py
- [ ] Update dataloader output format

### Phase 4: Simplify Model Interface ⏸️ PENDING
- [ ] Remove ModelInterface abstraction
- [ ] Simplify model output format
- [ ] Update checkpoint handling
- [ ] Remove unused abstractions

### Phase 5: Simplify Trainer ⏸️ PENDING
- [ ] Streamline training loop
- [ ] Remove multi-model support
- [ ] Simplify loss computation
- [ ] Keep essential DDP/FSDP code

### Phase 6: Simplify Utils ⏸️ PENDING
- [ ] Identify PET-critical utils
- [ ] Remove unused utilities
- [ ] Inline simple functions
- [ ] Clean up neighbor list code

### Phase 7: Testing & Validation ⏸️ PENDING
- [ ] Run all baseline tests
- [ ] Verify output equivalence
- [ ] Integration testing
- [ ] Performance comparison

### Phase 8: Documentation & Cleanup ⏸️ PENDING
- [ ] Document all changes
- [ ] Remove dead code
- [ ] Update documentation
- [ ] Final git cleanup

---

## Key Files to Modify (Priority Order)

### Critical (Must preserve correctness)
1. `src/metatrain/pet/modules/structures.py` - Data transformations
2. `src/metatrain/pet/model.py` - Core model
3. `src/metatrain/pet/trainer.py` - Training loop
4. `src/metatrain/utils/data/ase_db_datasets.py` - ASELMDB dataloader
5. `src/metatrain/utils/neighbor_lists.py` - Neighbor list computation

### Important (Simplify carefully)
6. `src/metatrain/pet/checkpoints.py` - Checkpoint save/load
7. `src/metatrain/pet/modules/transformer.py` - Attention layers
8. `src/metatrain/pet/modules/nef.py` - Neighbor embeddings
9. `src/metatrain/utils/additive/` - Additive models
10. `src/metatrain/utils/scaler/` - Target scaling

### Supporting (Simplify aggressively)
11. `src/metatrain/__init__.py` - Package initialization
12. `src/metatrain/__main__.py` - Entry point
13. `src/metatrain/utils/*` - Various utilities

---

## Metatensor/Metatomic Usage Points (To Be Mapped)

These need to be identified and replaced:

### Metatensor.TensorMap
- Model output format
- Loss computation input
- Batch data structure

### Metatomic.System
- Structure representation
- Neighbor list storage
- Atom properties

### Strategy
- Replace with `Dict[str, torch.Tensor]` or simple dataclasses
- Ensure tensor shapes and meanings preserved
- Test equivalence at each boundary

---

## Success Criteria Checklist

### Correctness ✓
- [ ] Model forward pass produces identical outputs
- [ ] Dataloader produces equivalent batches
- [ ] Training step produces same losses
- [ ] Checkpoint save/load works correctly
- [ ] Inference results match baseline

### Simplicity ✓
- [ ] No metatensor dependencies
- [ ] No metatomic dependencies
- [ ] No non-PET models remain
- [ ] Code reduced by >50%
- [ ] Easy to debug and understand

### Documentation ✓
- [ ] All changes documented with reasoning
- [ ] Test results recorded
- [ ] Efficiency impacts noted
- [ ] Git history is clean

---

## Risk Items

### High Risk
- Data structure changes (structures.py) - affects all I/O
- Model output format - affects training loop
- Checkpoint format - affects model loading

### Medium Risk
- Trainer simplification - must preserve DDP/FSDP
- Utility function removal - may have hidden dependencies
- Test removal - may lose coverage

### Low Risk
- Removing other models - completely separate
- Documentation updates
- Dead code removal

---

## Next Steps

1. **Wait for analysis agents** to complete dependency and dataloader analysis
2. **Review analysis results** and refine simplification strategy
3. **Create baseline tests** to capture current behavior
4. **Setup git branch** for systematic commits
5. **Begin Phase 2** - remove non-PET code

---

## Notes

- Keep detailed logs of every change
- Test frequently after each modification
- Commit atomically (one logical change per commit)
- Don't optimize prematurely - correctness first
- Document any efficiency trade-offs made

---

## Timeline Estimate

- Phase 1 (Analysis): 2-3 hours
- Phase 2 (Removals): 1-2 hours  
- Phase 3 (Data structures): 4-6 hours (CRITICAL)
- Phase 4 (Model interface): 3-4 hours
- Phase 5 (Trainer): 2-3 hours
- Phase 6 (Utils): 2-3 hours
- Phase 7 (Testing): 3-4 hours
- Phase 8 (Cleanup): 1-2 hours

**Total estimated time**: 18-27 hours of focused work

Current ultracode mode with multi-agent orchestration should significantly accelerate this.
