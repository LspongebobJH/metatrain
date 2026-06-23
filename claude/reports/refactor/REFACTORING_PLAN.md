# Metatrain Refactoring Plan

**Date**: 2026-06-23  
**Goal**: Simplify metatrain codebase to contain only PET model with plain PyTorch tensors  
**Priority**: Correctness > Simplicity > Efficiency

---

## Overview

This refactoring aims to:
1. **Remove all non-PET models** (GAP, LLPR, SOAP-BPNN, experimental models)
2. **Remove metatensor/metatomic dependencies** - use plain PyTorch tensors
3. **Keep only ASELMDB dataloader** - remove other data sources
4. **Simplify training framework** - keep only PET trainer essentials
5. **Ensure correctness** - verify module I/O unchanged via tests
6. **Document everything** - track all changes and reasoning

---

## Phase 1: Analysis & Baseline (Current Phase)

### 1.1 Understand Current Architecture
- [x] Read EXTRACTION.md report
- [ ] Map PET model dependencies
- [ ] Map trainer dependencies  
- [ ] Map dataloader dependencies
- [ ] Identify metatensor/metatomic usage points

### 1.2 Create Baseline Tests
- [ ] Write tests for PET model forward pass (capture current I/O)
- [ ] Write tests for dataloader output format
- [ ] Write tests for trainer step behavior
- [ ] Save baseline outputs for comparison

### 1.3 Git Strategy
- [ ] Create feature branch `refactor-simplify-pet`
- [ ] Plan commit granularity (per-phase commits)

---

## Phase 2: Remove Non-PET Code

### 2.1 Remove Other Models
- [ ] Remove `src/metatrain/gap/`
- [ ] Remove `src/metatrain/llpr/`
- [ ] Remove `src/metatrain/soap_bpnn/`
- [ ] Remove `src/metatrain/experimental/`
- [ ] Update `src/metatrain/__init__.py` to remove references

### 2.2 Remove Non-PET Tests
- [ ] Remove `tests/` directory except PET-related tests
- [ ] Clean up `src/metatrain/pet/tests/` to keep only essential tests

### 2.3 Git Commit
- [ ] Commit: "Remove non-PET models and tests"

---

## Phase 3: Simplify Data Pipeline

### 3.1 Identify Current Flow
Current: `ASE → metatomic.System → batched tensors → metatensor.TensorMap`
Target: `ASE → PyTorch tensors (dict/simple structure)`

### 3.2 Replace metatomic.System
- [ ] Create `simple_structures.py` with plain PyTorch data structures
- [ ] Replace `src/metatrain/pet/modules/structures.py`
- [ ] Write conversion tests

### 3.3 Replace metatensor.TensorMap Outputs
- [ ] Modify PET model output to return simple dicts of PyTorch tensors
- [ ] Update trainer to handle new output format
- [ ] Test output equivalence

### 3.4 Simplify ASELMDB Dataloader
- [ ] Modify `src/metatrain/utils/data/ase_db_datasets.py` to output PyTorch tensors directly
- [ ] Remove metatensor conversion layers
- [ ] Test dataloader outputs

### 3.5 Git Commit
- [ ] Commit: "Replace metatensor/metatomic with PyTorch tensors"

---

## Phase 4: Simplify Model Interface

### 4.1 Remove ModelInterface Abstraction
- [ ] Create simple `PETModel` class without interface inheritance
- [ ] Remove `ModelCapabilities`, `ModelOutput` abstractions
- [ ] Direct PyTorch nn.Module with simple forward() → dict

### 4.2 Simplify Additive Models
- [ ] Keep essential additive components (if used by PET)
- [ ] Remove unused composition models
- [ ] Simplify scaler logic

### 4.3 Update Checkpoints
- [ ] Modify checkpoint save/load to work with simplified model
- [ ] Write checkpoint compatibility tests
- [ ] Consider checkpoint converter if needed

### 4.4 Git Commit
- [ ] Commit: "Simplify model interface and remove abstractions"

---

## Phase 5: Simplify Trainer

### 5.1 Reduce Trainer Complexity
- [ ] Keep only essential training loop
- [ ] Remove multi-model support
- [ ] Simplify loss computation
- [ ] Keep DDP/FSDP if used in upet training

### 5.2 Simplify Utilities
- [ ] Keep only PET-relevant utils
- [ ] Remove unused metrics, logging, schedulers
- [ ] Simplify neighbor list code (keep optimizations)

### 5.3 Git Commit
- [ ] Commit: "Simplify trainer and utilities"

---

## Phase 6: Testing & Validation

### 6.1 Correctness Tests
- [ ] Run all baseline tests - verify outputs match
- [ ] Test training loop - verify loss progression
- [ ] Test inference - verify predictions match
- [ ] Test checkpoint save/load cycle

### 6.2 Integration Tests
- [ ] Run mini training with ASELMDB data
- [ ] Verify convergence behavior
- [ ] Compare metrics with baseline

### 6.3 Document Results
- [ ] Write test results in `TEST_RESULTS.md`
- [ ] Document any behavioral differences
- [ ] Document efficiency impacts (if any)

---

## Phase 7: Cleanup & Documentation

### 7.1 Remove Dead Code
- [ ] Remove unused imports
- [ ] Remove unused utility functions
- [ ] Remove empty directories

### 7.2 Update Documentation
- [ ] Update README if exists
- [ ] Update model documentation
- [ ] Document new simplified architecture

### 7.3 Final Git Cleanup
- [ ] Merge commits if needed
- [ ] Write comprehensive commit message
- [ ] Tag the refactored version

---

## Success Criteria

✅ **Correctness**: All module I/O tests pass with identical outputs  
✅ **Simplicity**: Codebase reduced by >50%, no metatensor dependencies  
✅ **Documentation**: Complete change log with reasoning  
✅ **Git**: Clean commit history tracking changes  
⚠️ **Efficiency**: Document if any loss, but not blocking

---

## Risk Mitigation

1. **Test Early**: Write baseline tests before any changes
2. **Incremental**: One phase at a time, commit frequently
3. **Reversible**: Git allows rollback at any point
4. **Document**: Track everything in refactor/ directory
5. **Validate**: Run tests after each major change

---

## Next Steps

1. Complete Phase 1 analysis
2. Write comprehensive baseline tests
3. Start Phase 2 deletions
4. Proceed systematically through phases

---

## Notes

- Efficiency is not the priority - correctness is
- If unsure, keep code rather than delete
- Document reasoning for every major decision
- Test frequently, commit frequently
