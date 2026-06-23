#!/usr/bin/env workflow
# Metatrain Refactoring Workflow
# Systematically refactor codebase to simplify PET model

name: refactor_metatrain
description: Large-scale refactoring to simplify PET model by removing metatensor dependencies

# ============================================================================
# PHASE 1: Analysis & Baseline
# ============================================================================

step analyze_dependencies:
  agent: general-purpose
  model: opus
  prompt: |
    Analyze PET model dependencies comprehensively:

    1. Read src/metatrain/pet/model.py and map all imports
    2. Read src/metatrain/pet/trainer.py and map all imports
    3. Read src/metatrain/pet/modules/structures.py - this is key for data format
    4. Identify ALL usage of:
       - metatensor.TensorMap
       - metatensor.TensorBlock
       - metatomic.System
       - metatrain.utils abstractions

    5. Map the complete data pipeline flow:
       ASE Atoms → ? → model input → model output → loss

    Create claude/reports/refactor/DEPENDENCY_MAP.md with:
    - Full import dependency tree
    - All metatensor/metatomic usage locations (file:line)
    - Critical vs removable dependencies
    - Data structure transformations at each stage

# ============================================================================

step create_baseline_tests:
  agent: general-purpose
  model: opus
  depends_on: [analyze_dependencies]
  prompt: |
    Create comprehensive baseline tests for correctness validation:

    1. Create directory: tests/refactor_baseline/

    2. Write test_pet_forward_baseline.py:
       - Initialize a simple PET model
       - Create minimal valid input (positions, cell, species, etc.)
       - Run forward() and capture ALL outputs
       - Save tensors with torch.save() to baseline_outputs/
       - Test both train and eval mode

    3. Write test_structures_baseline.py:
       - Test systems_to_batch() from pet/modules/structures.py
       - Save input structures and output batch format
       - Document the exact tensor shapes and meanings

    4. Write tensor_comparison.py utility:
       - Function to compare tensors with relative/absolute tolerance
       - Function to generate comparison reports
       - Handle shape mismatches gracefully

    5. RUN all baseline tests and save outputs:
       pytest tests/refactor_baseline/ -v
       Save outputs to claude/reports/refactor/baseline_outputs/

    Document what each test validates in:
    claude/reports/refactor/BASELINE_TESTS.md

# ============================================================================

step git_setup:
  agent: general-purpose
  model: sonnet
  depends_on: [create_baseline_tests]
  prompt: |
    Setup git for refactoring:

    1. Create and switch to new branch:
       git checkout -b refactor-simplify-pet

    2. Add and commit baseline tests:
       git add tests/refactor_baseline/ claude/reports/refactor/
       git commit -m "Add baseline tests for PET refactoring

       - Created comprehensive baseline tests
       - Saved reference outputs for validation
       - See claude/reports/refactor/BASELINE_TESTS.md"

    3. Document git strategy in claude/reports/refactor/GIT_STRATEGY.md:
       - Commit granularity (per phase)
       - Revert strategy if tests fail
       - Branch merge plan

# ============================================================================
# PHASE 2: Remove Non-PET Code
# ============================================================================

step remove_other_models:
  agent: general-purpose
  model: sonnet
  depends_on: [git_setup]
  prompt: |
    Remove all non-PET models systematically:

    1. Remove model directories:
       rm -rf src/metatrain/gap/
       rm -rf src/metatrain/llpr/
       rm -rf src/metatrain/soap_bpnn/
       rm -rf src/metatrain/experimental/
       rm -rf src/metatrain/deprecated/

    2. Update src/metatrain/__init__.py:
       - Read current file
       - Remove all imports/references to deleted models
       - Keep only PET-related code

    3. Check src/metatrain/cli/ for model-specific CLI code:
       - Remove or update as needed

    4. Document removals in claude/reports/refactor/PHASE2_REMOVALS.md:
       - List all removed directories
       - Estimate lines of code removed
       - Note any shared utilities that might break

    5. Commit:
       git add -A
       git commit -m "Phase 2: Remove non-PET models (GAP, LLPR, SOAP-BPNN, experimental)"

    Do NOT remove anything in src/metatrain/utils/ yet - that comes later.

# ============================================================================

step remove_non_pet_tests:
  agent: general-purpose
  model: sonnet
  depends_on: [remove_other_models]
  prompt: |
    Clean up test directories:

    1. Check tests/ directory structure:
       find tests/ -type f -name "*.py" | head -50

    2. Remove non-PET test files/directories:
       - Keep tests/refactor_baseline/
       - Keep any PET-specific tests if they exist
       - Remove all other model tests

    3. Clean up tests/utils/ :
       - Scan for PET-only utility tests
       - Keep neighbor list tests (used by PET)
       - Remove tests for unused utilities

    4. Update tests/__init__.py if needed

    5. Document in claude/reports/refactor/PHASE2_REMOVALS.md:
       - Append test removal summary
       - List kept vs removed test files

    6. Commit:
       git add -A
       git commit -m "Phase 2: Remove non-PET tests"

# ============================================================================
# PHASE 3: Simplify Data Structures
# ============================================================================

step analyze_data_flow:
  agent: general-purpose
  model: opus
  depends_on: [remove_non_pet_tests]
  prompt: |
    Deep dive into current data structures to plan simplification:

    1. Read and analyze:
       - src/metatrain/pet/modules/structures.py (CRITICAL)
       - src/metatrain/utils/data/ase_db_datasets.py
       - src/metatrain/utils/data/dataset.py

    2. Trace the exact data flow:
       - What does dataloader return?
       - What does systems_to_batch() do?
       - What tensor format does PET model.forward() expect?
       - What does model.forward() return?
       - What does trainer expect?

    3. Identify all metatensor.TensorMap operations:
       - Where are TensorMaps created?
       - What methods are called on them (.keys(), .block(), etc.)?
       - Where are they converted to plain tensors?

    4. Design simplified data structures in:
       claude/reports/refactor/DATA_STRUCTURE_DESIGN.md

       For each structure, specify:
       - Current format (with metatensor)
       - Target format (plain PyTorch dicts/tensors)
       - Conversion strategy
       - What must stay identical (for correctness)
       - What can be simplified

    5. Create a conversion plan with specific steps and test points

# ============================================================================

step create_simple_structures:
  agent: general-purpose
  model: opus
  depends_on: [analyze_data_flow]
  prompt: |
    Create simplified structure handling without metatensor:

    1. Create src/metatrain/pet/modules/simple_structures.py:
       - Define simple data classes or dicts for atomic structures
       - Implement systems_to_batch() that returns plain PyTorch tensors
       - Use simple nested dicts instead of TensorMap
       - Preserve ALL information (positions, cells, edges, species, etc.)

    2. Design output format as dict[str, torch.Tensor]:
       {
         'energy': tensor,
         'forces': tensor,
         'stress': tensor (if applicable),
         ...
       }

    3. Write tests/refactor_baseline/test_simple_structures.py:
       - Compare old vs new systems_to_batch() outputs
       - Verify all data is preserved
       - Verify tensor values are identical

    4. Document the new structures in:
       claude/reports/refactor/SIMPLE_STRUCTURES.md
       - Show old vs new format side-by-side
       - Document any assumptions
       - List test results

    Do NOT modify existing files yet - this is the new implementation.

# ============================================================================

step replace_structures_in_model:
  agent: general-purpose
  model: opus
  depends_on: [create_simple_structures]
  prompt: |
    Replace metatensor structures in PET model:

    1. Read src/metatrain/pet/model.py completely

    2. Update forward() method:
       - Change input handling to use simple structures
       - Replace TensorMap output with plain dict
       - Keep all computation logic identical
       - Update type hints

    3. Update any helper methods that use metatensor

    4. Create test_model_equivalence.py:
       - Load same inputs with old and new format
       - Run forward() with both
       - Compare ALL outputs tensor-by-tensor
       - Save comparison report

    5. RUN equivalence tests:
       pytest tests/refactor_baseline/test_model_equivalence.py -v
       Save output to claude/reports/refactor/model_equivalence_results.txt

    6. If tests PASS:
       - Document changes in claude/reports/refactor/PHASE3_MODEL.md
       - Commit:
         git add -A
         git commit -m "Phase 3: Replace metatensor in PET model with simple dicts"

    7. If tests FAIL:
       - Document failures in detail
       - Do NOT commit
       - Report failures for debugging

# ============================================================================

step replace_structures_in_dataloader:
  agent: general-purpose
  model: opus
  depends_on: [replace_structures_in_model]
  prompt: |
    Simplify dataloader to output plain PyTorch tensors:

    1. Read src/metatrain/utils/data/ase_db_datasets.py

    2. Modify to directly output simple structures:
       - Skip metatomic.System conversion
       - Build simple dicts/tensors directly from ASE Atoms
       - Use simple_structures.systems_to_batch() for batching

    3. Write test_dataloader_equivalence.py:
       - Compare old vs new dataloader outputs
       - Verify all fields present
       - Verify tensor values match

    4. Test with small batch:
       pytest tests/refactor_baseline/test_dataloader_equivalence.py -v

    5. Document in claude/reports/refactor/PHASE3_DATALOADER.md

    6. If tests pass, commit:
       git add -A
       git commit -m "Phase 3: Simplify dataloader to output plain PyTorch tensors"

# ============================================================================

step update_trainer_for_simple_structures:
  agent: general-purpose
  model: opus
  depends_on: [replace_structures_in_dataloader]
  prompt: |
    Update trainer to work with simplified structures:

    1. Read src/metatrain/pet/trainer.py

    2. Update training loop:
       - Handle dict outputs from model instead of TensorMap
       - Simplify loss computation (no .block() calls)
       - Update metrics computation
       - Keep DDP/FSDP logic if present

    3. Simplify evaluation loop similarly

    4. Write test_trainer_equivalence.py:
       - Run 10 training steps with old and new code
       - Compare loss values
       - Compare gradient norms
       - Verify optimizer states match

    5. RUN tests:
       pytest tests/refactor_baseline/test_trainer_equivalence.py -v
       Save to claude/reports/refactor/trainer_equivalence_results.txt

    6. Document in claude/reports/refactor/PHASE3_TRAINER.md:
       - Changes made
       - Test results
       - Any behavior differences

    7. If tests pass, commit:
       git add -A
       git commit -m "Phase 3: Update trainer for simplified structures"

# ============================================================================
# PHASE 4: Remove Metatensor Dependencies
# ============================================================================

step remove_metatensor_imports:
  agent: general-purpose
  model: sonnet
  depends_on: [update_trainer_for_simple_structures]
  prompt: |
    Remove all metatensor/metatomic imports and dependencies:

    1. Search for all metatensor imports:
       grep -r "import metatensor" src/metatrain/pet/
       grep -r "from metatensor" src/metatrain/pet/

    2. Search for all metatomic imports:
       grep -r "import metatomic" src/metatrain/pet/
       grep -r "from metatomic" src/metatrain/pet/

    3. Remove these imports from all PET files

    4. Remove from setup.py/pyproject.toml dependencies if present

    5. Try importing PET module to verify no metatensor deps:
       python -c "from metatrain.pet import PET; print('Success')"

    6. Document in claude/reports/refactor/PHASE4_DEPENDENCIES.md:
       - List all removed imports
       - Verify no metatensor/metatomic left

    7. Commit:
       git add -A
       git commit -m "Phase 4: Remove all metatensor/metatomic dependencies"

# ============================================================================
# PHASE 5: Simplify Utilities
# ============================================================================

step identify_used_utilities:
  agent: general-purpose
  model: opus
  depends_on: [remove_metatensor_imports]
  prompt: |
    Identify which utilities are actually used by PET:

    1. Analyze imports in all PET files:
       grep -r "from metatrain.utils" src/metatrain/pet/

    2. For each imported utility, categorize:
       - CRITICAL: Must keep (neighbor lists, core functions)
       - USEFUL: Nice to have but can simplify
       - UNUSED: Can remove

    3. Check src/metatrain/utils/ subdirectories:
       - additive/: Check if PET uses additive models
       - data/: Keep only ASELMDB-related code
       - distributed/: Keep if PET uses DDP/FSDP
       - scaler/: Check if used for normalization

    4. Create detailed inventory in:
       claude/reports/refactor/UTILITY_INVENTORY.md
       - List each utility module
       - Mark as KEEP / SIMPLIFY / REMOVE
       - Explain reasoning for each

    5. Create removal plan with priorities

# ============================================================================

step remove_unused_utilities:
  agent: general-purpose
  model: sonnet
  depends_on: [identify_used_utilities]
  prompt: |
    Remove unused utilities systematically:

    1. Based on UTILITY_INVENTORY.md, remove directories marked REMOVE:
       - Be conservative - when unsure, keep it

    2. For utilities marked SIMPLIFY:
       - Keep the file but remove unused functions
       - Remove complex abstractions
       - Add comments for what was kept

    3. Clean up src/metatrain/utils/__init__.py:
       - Remove exports for deleted modules

    4. Verify PET still imports correctly:
       python -c "from metatrain.pet import PET"
       pytest tests/refactor_baseline/test_pet_forward_baseline.py

    5. Document in claude/reports/refactor/PHASE5_UTILITIES.md:
       - What was removed
       - What was kept and why
       - Estimated code reduction

    6. Commit:
       git add -A
       git commit -m "Phase 5: Remove unused utilities and simplify kept ones"

# ============================================================================
# PHASE 6: Comprehensive Testing
# ============================================================================

step run_all_baseline_tests:
  agent: general-purpose
  model: opus
  depends_on: [remove_unused_utilities]
  prompt: |
    Run ALL baseline tests to verify correctness:

    1. Run complete baseline test suite:
       pytest tests/refactor_baseline/ -v --tb=short
       Save output to claude/reports/refactor/FINAL_TEST_RESULTS.txt

    2. For each test:
       - Compare outputs with original baseline
       - Document pass/fail
       - If fail, analyze differences (numerical precision? logic error?)

    3. Compare tensor values with tolerances:
       - Absolute tolerance: 1e-6
       - Relative tolerance: 1e-5
       - Document any values outside tolerance

    4. Create comprehensive test report:
       claude/reports/refactor/TEST_REPORT.md
       - Summary: X/Y tests passed
       - Detailed results for each test
       - Analysis of any failures
       - Numerical difference statistics

    5. If ANY test fails:
       - Do NOT proceed
       - Document failure for debugging
       - Mark as needing attention

# ============================================================================

step integration_test_training:
  agent: general-purpose
  model: opus
  depends_on: [run_all_baseline_tests]
  prompt: |
    Run mini integration training test:

    1. Create tests/refactor_baseline/test_mini_training.py:
       - Initialize PET model
       - Create minimal ASELMDB dataset (10-20 samples)
       - Train for 10 steps
       - Verify:
         * Loss decreases or stays reasonable
         * No NaNs in outputs
         * Gradients are finite
         * Can save/load checkpoint

    2. RUN training test:
       pytest tests/refactor_baseline/test_mini_training.py -v -s

    3. Compare with original training behavior:
       - Loss progression similar?
       - Same order of magnitude?
       - Similar convergence pattern?

    4. Document in claude/reports/refactor/INTEGRATION_TEST.md:
       - Training test results
       - Loss curves
       - Any behavioral differences
       - Checkpoint compatibility

    5. If successful, commit:
       git add -A
       git commit -m "Phase 6: Add integration training test - all tests pass"

# ============================================================================
# PHASE 7: Cleanup & Documentation
# ============================================================================

step final_cleanup:
  agent: general-purpose
  model: sonnet
  depends_on: [integration_test_training]
  prompt: |
    Final cleanup pass:

    1. Remove dead code:
       - Search for unused imports: python -m pylint src/metatrain/pet/ --disable=all --enable=unused-import
       - Remove empty __init__.py files in deleted directories
       - Remove commented-out code blocks

    2. Clean up directory structure:
       - Remove empty directories: find src/metatrain/ -type d -empty -delete
       - Verify clean structure: tree src/metatrain/ -L 2

    3. Update any remaining documentation:
       - Check for README files in src/metatrain/pet/
       - Update if they reference removed features

    4. Document in claude/reports/refactor/CLEANUP.md:
       - What was cleaned up
       - Final directory structure
       - Lines of code removed

    5. Commit:
       git add -A
       git commit -m "Phase 7: Final cleanup - remove dead code and empty directories"

# ============================================================================

step create_final_report:
  agent: general-purpose
  model: opus
  depends_on: [final_cleanup]
  prompt: |
    Create comprehensive final refactoring report:

    1. Analyze git changes:
       git diff --stat refactor...refactor-simplify-pet
       git log --oneline refactor..HEAD

    2. Calculate metrics:
       - Files removed
       - Lines of code removed
       - Test pass rate
       - Dependencies removed

    3. Create claude/reports/refactor/FINAL_REPORT.md:

       Include:
       - Executive summary
       - Goals achieved (checklist)
       - Metrics (code reduction, dependencies removed)
       - Architecture changes (before/after diagrams)
       - Test results summary
       - Known differences from original
       - Efficiency impact (if measured)
       - Recommendations for future work
       - Git commit history summary

    4. Create a summary of all phase reports:
       - Link to each phase document
       - One-line summary of each phase

    5. Final commit:
       git add -A
       git commit -m "Phase 7: Complete refactoring documentation"

    6. Tag the refactored version:
       git tag -a v1.0-refactored -m "Simplified PET: removed metatensor, plain PyTorch only"

# ============================================================================

step validate_against_upet:
  agent: general-purpose
  model: opus
  depends_on: [create_final_report]
  prompt: |
    Validate refactored code works with upet training script:

    1. Check /mnt/shared-storage-gpfs2/lijiahang1/jobs/upet/main.py:
       - What does it import from metatrain?
       - What APIs does it use?

    2. Try importing refactored metatrain from upet:
       cd /mnt/shared-storage-gpfs2/lijiahang1/jobs/upet/
       python -c "from metatrain.pet import PET; print('Import successful')"

    3. Document any compatibility issues in:
       claude/reports/refactor/UPET_COMPATIBILITY.md

    4. If issues found:
       - List each issue
       - Propose fixes
       - Implement fixes if straightforward

    5. Document validation results

# ============================================================================
# Summary Step
# ============================================================================

step summary:
  agent: general-purpose
  model: opus
  depends_on: [validate_against_upet]
  prompt: |
    Create final summary for user:

    1. Read all refactor reports:
       - FINAL_REPORT.md
       - TEST_REPORT.md
       - UPET_COMPATIBILITY.md

    2. Summarize:
       - What was accomplished
       - Code size reduction
       - Test results (all pass?)
       - Any remaining issues
       - Next steps if any

    3. Display git log:
       git log --oneline --graph refactor..HEAD

    4. Show final directory structure:
       tree src/metatrain/ -L 2

    5. Provide clear summary to user about:
       - Success status
       - Where to find detailed reports
       - How to use the refactored code
       - Any caveats or known issues
