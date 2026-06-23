# Refactoring Status Update

**Date**: 2026-06-23 22:58 UTC  
**Branch**: refactor-simplify-pet  
**Overall Status**: Phase 3 In Progress (40% complete)

---

## Completed Phases ✅

### Phase 1: Analysis & Baseline (DONE)
- Created comprehensive refactoring plan
- Analyzed codebase statistics  
- Baseline tests infrastructure created
- Git branch setup complete

### Phase 2: Remove Non-PET Code (DONE)
- ✅ Removed 17.5M of non-PET models (GAP, LLPR, SOAP-BPNN, experimental)
- ✅ Reduced codebase from 30M to 14M (53% reduction)
- ✅ Removed non-PET tests  
- ✅ Updated src/metatrain/__init__.py to export only PET
- ✅ Clean git commit history

**Result**: Only PET model, trainer, and utils remain

---

## Current Phase 🔄

### Phase 3: Simplify Data Structures (IN PROGRESS - 40%)

#### Completed:
1. ✅ Created `SimpleSystem` dataclass in `simple_structures.py`
2. ✅ Designed `prepare_batch()` function signature
3. ✅ Launched 6 parallel analysis/implementation agents

#### In Progress (Agents Working):
1. **Agent a38606094e82411f1**: PET dependency analysis  
   - Mapping all metatensor/metatomic usage in PET code
   - Output: `01_DEPENDENCY_ANALYSIS.md`

2. **Agent a65988d545a51c3e0**: Dataloader analysis
   - Analyzing ASELMDB dataloader structure
   - Output: `02_DATALOADER_ANALYSIS.md`

3. **Agent a7cf88d88f28a1aa9**: Baseline tests (COMPLETED)
   - Created `test_pet_model_baseline.py`
   - Created `tensor_utils.py`
   - ✅ Test infrastructure ready

4. **Agent a86fe9f19958c07f9**: Model.py refactoring plan
   - Analyzing PET model structure
   - Planning TensorMap removal
   - Output: `PHASE3_MODEL_REFACTORING_PLAN.md`

5. **Agent af6f14f5e9d539d73**: Dataloader simplification plan
   - Planning ASE → SimpleSystem conversion
   - Planning target dict structure
   - Output: `PHASE3_DATALOADER_PLAN.md`

6. **Agent a17d2166b3814d383**: structures.py rewrite (CRITICAL)
   - Rewriting `systems_to_batch()` for pure PyTorch
   - Creating equivalence tests
   - This is the MOST CRITICAL component

#### Pending:
- [ ] Complete prepare_batch() implementation
- [ ] Test structures.py equivalence
- [ ] Modify PET model.py forward()
- [ ] Simplify dataloader
- [ ] Update trainer to handle dicts

---

## Upcoming Phases ⏸️

### Phase 4: Simplify Model Interface (NEXT)
- Remove ModelInterface inheritance → torch.nn.Module
- Change forward() to accept/return dicts
- Remove TensorMap construction
- Update checkpoint handling

### Phase 5: Simplify Trainer (PENDING)
- Update for dict I/O
- Remove TensorMap processing
- Keep DDP/FSDP functionality
- Simplify loss computation

### Phase 6: Clean Up Utils (PENDING)
- Remove unused utilities
- Keep neighbor lists, DDP, essential components
- Inline simple functions

### Phase 7: Testing & Validation (PENDING)
- Run all baseline tests
- Verify tensor equivalence
- Integration testing
- Performance comparison

---

## Key Metrics

### Code Reduction
- **Before**: 30M total
- **After Phase 2**: 14M (53% reduction)
- **Target after Phase 7**: < 10M (67% reduction)

### Dependencies to Remove
- ❌ metatensor (all TensorMap/TensorBlock references)
- ❌ metatomic (all System references)
- ✅ Keep: torch, ASE, rascaline (for descriptors)

### Critical Files Status

| File | Lines | Status | Priority |
|------|-------|--------|----------|
| pet/modules/structures.py | 321 | 🔄 Agent rewriting | CRITICAL |
| pet/model.py | 1523 | 🔄 Agent planning | HIGH |
| pet/trainer.py | 939 | 📋 Pending | HIGH |
| utils/data/ase_db_datasets.py | 17KB | 🔄 Agent planning | MEDIUM |
| pet/checkpoints.py | 545 | 📋 Pending | MEDIUM |

---

## Risks & Mitigations

### High Risk Items
1. **structures.py rewrite** - Core data transformation
   - Mitigation: Comprehensive equivalence tests, agent creating tests alongside

2. **Model output format** - Training depends on exact format
   - Mitigation: Analysis agents mapping exact requirements first

3. **Checkpoint compatibility** - May break loading old checkpoints
   - Mitigation: Document format changes, consider converter tool

### Medium Risk Items
1. **Neighbor list logic** - Complex edge case handling
   - Mitigation: Preserve all existing logic, test thoroughly

2. **DDP/FSDP compatibility** - Distributed training must still work
   - Mitigation: Keep all distributed code, test if possible

---

## Git Commit History

```
2cc0ef3 Phase 3 start: Create simplified data structures
5fd6b9d Clean up remaining non-PET tests
52e501c Phase 2: Remove all non-PET models and tests
980b5eb Add detailed simplification strategy and inventory
665fd25 Initialize refactoring: add planning documents and workflow
3a86f10 support restart lr (pre-refactor baseline)
```

---

## Next Actions (Automated)

1. **Wait for agents to complete** (1-5 minutes per agent)
2. **Review agent outputs** - understand plans and implementations
3. **Test structures.py rewrite** - run equivalence tests
4. **Integrate changes** - if tests pass, integrate new structures.py
5. **Continue to model.py** - apply planned refactoring
6. **Iterate** - test after each major change

---

## Decision Log

### Why SimpleSystem dataclass over dict?
- Type hints for clarity
- IDE support
- Validation in __post_init__
- Still simple (no complex metadata)

### Why Dict[str, Tensor] output over custom class?
- Maximum simplicity
- Standard PyTorch pattern
- Easy to inspect and debug
- No learning curve

### Why parallel agents?
- Different components are independent
- Faster overall progress
- Multiple perspectives on complex problems
- Can work while waiting for analysis

---

## Communication

**To user**: Full autonomy granted. Making all decisions independently.

**Philosophy**: 
- Correctness > Simplicity > Efficiency
- Test frequently
- Commit atomically
- Document everything
- Be aggressive but safe (tests catch problems)

---

## Estimated Completion

- **Phase 3**: 2-4 hours (agent work + integration + testing)
- **Phase 4**: 1-2 hours (model.py refactoring)
- **Phase 5**: 1-2 hours (trainer simplification)
- **Phase 6**: 1 hour (utils cleanup)
- **Phase 7**: 2-3 hours (comprehensive testing)

**Total**: 7-12 hours of agent + integration work

**Current progress**: ~40% through Phase 3, ~30% overall
