"""
Workflow for systematic refactoring of metatrain codebase to simplify PET model.

This workflow coordinates multiple agents to:
1. Analyze dependencies and create baseline tests
2. Remove non-PET code systematically
3. Replace metatensor with plain PyTorch tensors
4. Simplify model interfaces and trainer
5. Validate correctness at each step
6. Document all changes
"""

from workflow import Agent, Workflow, Step


def refactor_metatrain_workflow():
    """Main workflow for metatrain refactoring."""

    wf = Workflow("refactor_metatrain")

    # ============================================================================
    # PHASE 1: Analysis & Baseline
    # ============================================================================

    step1_analyze = wf.add_step(
        Step(
            name="analyze_dependencies",
            agent=Agent(
                prompt="""
                Analyze the PET model dependencies comprehensively:

                1. Read and map all imports in src/metatrain/pet/model.py
                2. Read and map all imports in src/metatrain/pet/trainer.py
                3. Identify all metatensor and metatomic usage points in PET code
                4. Identify all dependencies on src/metatrain/utils/
                5. Map the data pipeline: dataloader → structures → model → trainer

                Create a detailed dependency map document at:
                claude/reports/refactor/DEPENDENCY_MAP.md

                Include:
                - Import tree for PET model
                - Import tree for PET trainer
                - All metatensor.TensorMap usage locations
                - All metatomic.System usage locations
                - Critical utility functions that must be preserved
                - Non-critical utilities that can be simplified/removed
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Analyze PET dependencies and create dependency map"
        )
    )

    step2_baseline_tests = wf.add_step(
        Step(
            name="create_baseline_tests",
            agent=Agent(
                prompt="""
                Create comprehensive baseline tests to ensure correctness after refactoring:

                1. Create tests/refactor_baseline/ directory
                2. Write test_pet_model_baseline.py:
                   - Load a PET model checkpoint
                   - Run forward pass with sample input
                   - Save input/output tensors to disk
                   - Test both training and eval modes

                3. Write test_dataloader_baseline.py:
                   - Initialize ASELMDB dataloader
                   - Fetch a batch
                   - Save all batch components (positions, cells, edges, etc.)

                4. Write test_trainer_step_baseline.py:
                   - Run a single training step
                   - Save loss values, gradients norms
                   - Save optimizer state

                5. Write utilities to compare tensors with tolerances

                Run all tests and save outputs to claude/reports/refactor/baseline_outputs/

                These tests will be re-run after refactoring to verify correctness.
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Create baseline tests for correctness validation",
            depends_on=[step1_analyze]
        )
    )

    step3_git_setup = wf.add_step(
        Step(
            name="setup_git_branch",
            agent=Agent(
                prompt="""
                Set up git for the refactoring:

                1. Create new branch: git checkout -b refactor-simplify-pet
                2. Commit the baseline tests: git add tests/refactor_baseline/ && git commit -m "Add baseline tests for refactoring"
                3. Document git strategy in claude/reports/refactor/GIT_STRATEGY.md

                Strategy:
                - Commit after each major phase
                - Use descriptive commit messages
                - Keep commits atomic and reversible
                """,
                agent_type="general-purpose",
                model="sonnet"
            ),
            description="Setup git branch and strategy",
            depends_on=[step2_baseline_tests]
        )
    )

    # ============================================================================
    # PHASE 2: Remove Non-PET Code
    # ============================================================================

    step4_remove_models = wf.add_step(
        Step(
            name="remove_non_pet_models",
            agent=Agent(
                prompt="""
                Remove all non-PET models from the codebase:

                1. Remove directories:
                   - src/metatrain/gap/
                   - src/metatrain/llpr/
                   - src/metatrain/soap_bpnn/
                   - src/metatrain/experimental/
                   - src/metatrain/deprecated/

                2. Update src/metatrain/__init__.py:
                   - Remove imports of deleted models
                   - Keep only PET-related exports

                3. Remove CLI commands for non-PET models:
                   - Check src/metatrain/cli/ and remove non-PET commands

                4. Document what was removed in:
                   claude/reports/refactor/REMOVED_MODELS.md

                5. Commit changes:
                   git commit -am "Remove non-PET models: GAP, LLPR, SOAP-BPNN, experimental"
                """,
                agent_type="general-purpose",
                model="sonnet"
            ),
            description="Remove all non-PET model directories",
            depends_on=[step3_git_setup]
        )
    )

    step5_remove_tests = wf.add_step(
        Step(
            name="remove_non_pet_tests",
            agent=Agent(
                prompt="""
                Clean up tests directory:

                1. Keep:
                   - tests/refactor_baseline/ (our new tests)
                   - Any tests that will be useful for validating PET

                2. Remove:
                   - All model-specific tests except PET
                   - Tests for removed utilities
                   - Tests for removed data sources

                3. Review src/metatrain/pet/tests/:
                   - Keep essential functionality tests
                   - Remove tests for features we'll remove (e.g., multi-model support)

                4. Document in claude/reports/refactor/REMOVED_TESTS.md

                5. Commit:
                   git commit -am "Remove non-PET tests"
                """,
                agent_type="general-purpose",
                model="sonnet"
            ),
            description="Remove non-PET tests",
            depends_on=[step4_remove_models]
        )
    )

    # ============================================================================
    # PHASE 3: Replace Metatensor/Metatomic with PyTorch Tensors
    # ============================================================================

    step6_analyze_tensors = wf.add_step(
        Step(
            name="analyze_tensor_usage",
            agent=Agent(
                prompt="""
                Analyze how metatensor and metatomic are used in PET:

                1. Search for all metatensor.TensorMap usage in src/metatrain/pet/
                2. Search for all metatomic.System usage
                3. Understand the data structures:
                   - What information is stored in TensorMap?
                   - What are the keys, blocks, samples?
                   - What information is stored in metatomic.System?

                4. Design replacement PyTorch data structures:
                   - Simple dicts or dataclasses
                   - Plain PyTorch tensors
                   - Minimal structure for clarity

                5. Document the replacement strategy:
                   claude/reports/refactor/TENSOR_REPLACEMENT_STRATEGY.md

                Include:
                - Current data flow diagram
                - Proposed data flow diagram
                - Mapping of TensorMap fields to dict keys
                - Mapping of metatomic.System to PyTorch tensors
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Analyze tensor usage and design replacement",
            depends_on=[step5_remove_tests]
        )
    )

    step7_replace_structures = wf.add_step(
        Step(
            name="replace_structures_module",
            agent=Agent(
                prompt="""
                Replace src/metatrain/pet/modules/structures.py with simplified version:

                1. Read current structures.py to understand functionality
                2. Create new structures_pytorch.py with:
                   - Simple batch data structure (dict or dataclass)
                   - Functions to convert ASE → PyTorch tensors
                   - No metatomic dependencies

                3. Key data to preserve:
                   - Atomic positions (N_atoms, 3)
                   - Atomic numbers (N_atoms,)
                   - Cell (3, 3)
                   - Neighbor lists (edges)
                   - Neighbor vectors
                   - Batch indices

                4. Write tests comparing old vs new structures

                5. Update imports in model.py to use new structures

                6. Document in:
                   claude/reports/refactor/STRUCTURES_REPLACEMENT.md

                7. Commit:
                   git commit -am "Replace structures module with PyTorch-only version"
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Replace structures module with PyTorch version",
            depends_on=[step6_analyze_tensors]
        )
    )

    step8_replace_model_output = wf.add_step(
        Step(
            name="replace_model_output",
            agent=Agent(
                prompt="""
                Replace metatensor TensorMap model outputs with simple dicts:

                1. Read src/metatrain/pet/model.py forward() method
                2. Understand current ModelOutput return type
                3. Replace with simple dict:
                   {
                       "energy": tensor of shape (batch_size, 1),
                       "forces": tensor of shape (n_atoms, 3),
                       # other outputs as needed
                   }

                4. Update all places that consume model output:
                   - trainer.py loss computation
                   - evaluation code
                   - inference code

                5. Write tests verifying output equivalence

                6. Document in:
                   claude/reports/refactor/MODEL_OUTPUT_REPLACEMENT.md

                7. Commit:
                   git commit -am "Replace ModelOutput with simple dict"
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Replace model output format",
            depends_on=[step7_replace_structures]
        )
    )

    step9_update_dataloader = wf.add_step(
        Step(
            name="update_dataloader",
            agent=Agent(
                prompt="""
                Update ASELMDB dataloader to output PyTorch tensors directly:

                1. Read src/metatrain/utils/data/ase_db_datasets.py
                2. Find ASEDataset class for ASELMDB
                3. Modify __getitem__ to return dict of PyTorch tensors
                4. Remove metatomic.System conversion
                5. Use the new structures module for batching

                6. Test dataloader:
                   - Fetch batches
                   - Verify data format
                   - Compare with baseline outputs

                7. Document in:
                   claude/reports/refactor/DATALOADER_UPDATE.md

                8. Commit:
                   git commit -am "Update ASELMDB dataloader to output PyTorch tensors"
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Update dataloader to use PyTorch tensors",
            depends_on=[step8_replace_model_output]
        )
    )

    # ============================================================================
    # PHASE 4: Simplify Model Interface
    # ============================================================================

    step10_simplify_model = wf.add_step(
        Step(
            name="simplify_model_interface",
            agent=Agent(
                prompt="""
                Simplify PET model interface:

                1. Read src/metatrain/pet/model.py
                2. Remove ModelInterface inheritance
                3. Make PET a simple nn.Module:
                   - __init__ with configuration
                   - forward() returning dict
                   - No capabilities, metadata, etc.

                4. Simplify or remove:
                   - additive_models (keep only if essential)
                   - scaler (simplify or remove)
                   - long_range (keep only if used)

                5. Update model initialization in trainer

                6. Test model:
                   - Forward pass
                   - Backward pass
                   - Compare outputs with baseline

                7. Document in:
                   claude/reports/refactor/MODEL_SIMPLIFICATION.md

                8. Commit:
                   git commit -am "Simplify PET model interface"
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Simplify model interface",
            depends_on=[step9_update_dataloader]
        )
    )

    step11_update_checkpoints = wf.add_step(
        Step(
            name="update_checkpoint_logic",
            agent=Agent(
                prompt="""
                Update checkpoint save/load for simplified model:

                1. Read src/metatrain/pet/checkpoints.py
                2. Simplify checkpoint format:
                   - model_state_dict
                   - optimizer_state_dict
                   - scheduler_state_dict (if used)
                   - epoch, step counters
                   - Remove metatrain-specific metadata

                3. Write checkpoint converter if needed:
                   - Convert old checkpoints to new format
                   - Save as convert_checkpoint.py utility

                4. Test checkpoint cycle:
                   - Save checkpoint
                   - Load checkpoint
                   - Verify model state

                5. Document in:
                   claude/reports/refactor/CHECKPOINT_UPDATE.md

                6. Commit:
                   git commit -am "Update checkpoint save/load logic"
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Update checkpoint handling",
            depends_on=[step10_simplify_model]
        )
    )

    # ============================================================================
    # PHASE 5: Simplify Trainer
    # ============================================================================

    step12_simplify_trainer = wf.add_step(
        Step(
            name="simplify_trainer",
            agent=Agent(
                prompt="""
                Simplify src/metatrain/pet/trainer.py:

                1. Keep essential training loop:
                   - Forward pass
                   - Loss computation
                   - Backward pass
                   - Optimizer step
                   - Logging
                   - Checkpointing

                2. Keep DDP/FSDP if used in upet training

                3. Remove or simplify:
                   - Multi-model support
                   - Complex metric tracking
                   - Unused schedulers
                   - Metatrain-specific abstractions

                4. Update loss computation for new output format

                5. Test training:
                   - Run a few training steps
                   - Verify loss decreases
                   - Compare with baseline

                6. Document in:
                   claude/reports/refactor/TRAINER_SIMPLIFICATION.md

                7. Commit:
                   git commit -am "Simplify trainer logic"
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Simplify trainer",
            depends_on=[step11_update_checkpoints]
        )
    )

    step13_clean_utils = wf.add_step(
        Step(
            name="clean_utility_modules",
            agent=Agent(
                prompt="""
                Clean up src/metatrain/utils/:

                1. Identify which utils are still used by PET:
                   - Run grep/search for imports
                   - Check dependency map from step 1

                2. Keep essential utils:
                   - neighbor_lists.py (with optimizations)
                   - Relevant data utilities
                   - Essential metrics

                3. Remove unused utils:
                   - Multi-model support code
                   - Unused metrics
                   - External integrations not needed

                4. Simplify kept utils:
                   - Remove metatensor dependencies
                   - Use PyTorch tensors throughout

                5. Document in:
                   claude/reports/refactor/UTILS_CLEANUP.md

                6. Commit:
                   git commit -am "Clean up utility modules"
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Clean up utilities",
            depends_on=[step12_simplify_trainer]
        )
    )

    # ============================================================================
    # PHASE 6: Testing & Validation
    # ============================================================================

    step14_correctness_tests = wf.add_step(
        Step(
            name="run_correctness_tests",
            agent=Agent(
                prompt="""
                Run comprehensive correctness tests:

                1. Re-run all baseline tests from step 2:
                   - test_pet_model_baseline.py
                   - test_dataloader_baseline.py
                   - test_trainer_step_baseline.py

                2. Compare outputs with saved baselines:
                   - Check tensor values match (within tolerance)
                   - Check shapes match
                   - Check loss values match

                3. Run PET's existing tests:
                   - src/metatrain/pet/tests/test_basic.py
                   - Other essential tests

                4. Document results in:
                   claude/reports/refactor/CORRECTNESS_TEST_RESULTS.md

                Include:
                - Which tests passed
                - Which tests failed (if any)
                - Numerical differences observed
                - Explanations for any differences
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Run correctness tests",
            depends_on=[step13_clean_utils]
        )
    )

    step15_integration_tests = wf.add_step(
        Step(
            name="run_integration_tests",
            agent=Agent(
                prompt="""
                Run integration tests:

                1. Create a mini training run:
                   - Small dataset (few samples)
                   - Train for 10 steps
                   - Verify loss decreases
                   - Verify gradients flow

                2. Test checkpoint cycle:
                   - Train for 5 steps
                   - Save checkpoint
                   - Load checkpoint
                   - Continue training
                   - Verify continuity

                3. Test inference:
                   - Load trained model
                   - Run inference on test samples
                   - Verify output format

                4. Compare with baseline:
                   - Same hyperparameters
                   - Same data
                   - Check loss curves match

                5. Document in:
                   claude/reports/refactor/INTEGRATION_TEST_RESULTS.md
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Run integration tests",
            depends_on=[step14_correctness_tests]
        )
    )

    step16_efficiency_analysis = wf.add_step(
        Step(
            name="analyze_efficiency",
            agent=Agent(
                prompt="""
                Analyze efficiency impacts (optional, for documentation):

                1. Profile training step:
                   - Before refactoring (baseline)
                   - After refactoring
                   - Compare time per step

                2. Profile memory usage:
                   - Peak memory during training
                   - Memory per batch

                3. Note any changes:
                   - If faster: document why
                   - If slower: document why and by how much
                   - If same: great!

                4. Document in:
                   claude/reports/refactor/EFFICIENCY_ANALYSIS.md

                Remember: efficiency is not the goal, but good to document.
                """,
                agent_type="general-purpose",
                model="sonnet"
            ),
            description="Analyze efficiency (optional)",
            depends_on=[step15_integration_tests]
        )
    )

    # ============================================================================
    # PHASE 7: Cleanup & Documentation
    # ============================================================================

    step17_remove_dead_code = wf.add_step(
        Step(
            name="remove_dead_code",
            agent=Agent(
                prompt="""
                Final cleanup:

                1. Find and remove unused imports:
                   - Run through all .py files
                   - Remove imports that are no longer needed

                2. Remove empty or unnecessary files:
                   - Check for empty __init__.py files
                   - Remove unused module files

                3. Remove unused directories:
                   - Check for empty directories
                   - Remove them

                4. Update setup.py or pyproject.toml:
                   - Update dependencies
                   - Remove metatensor, metatomic if fully removed

                5. Document in:
                   claude/reports/refactor/FINAL_CLEANUP.md

                6. Commit:
                   git commit -am "Final cleanup: remove dead code"
                """,
                agent_type="general-purpose",
                model="sonnet"
            ),
            description="Remove dead code",
            depends_on=[step16_efficiency_analysis]
        )
    )

    step18_final_documentation = wf.add_step(
        Step(
            name="write_final_documentation",
            agent=Agent(
                prompt="""
                Write comprehensive final documentation:

                1. Create claude/reports/refactor/REFACTORING_SUMMARY.md:
                   - Executive summary
                   - What was changed
                   - What was removed
                   - What was kept
                   - Test results summary
                   - Efficiency impact summary
                   - Migration guide for users

                2. Create claude/reports/refactor/ARCHITECTURE.md:
                   - New simplified architecture diagram
                   - Data flow diagram
                   - Module dependencies
                   - Key components and their roles

                3. Update README (if exists) with new structure

                4. Create MIGRATION.md:
                   - How to migrate from old metatrain
                   - How to convert checkpoints
                   - API changes

                5. Commit:
                   git commit -am "Add comprehensive refactoring documentation"
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Write final documentation",
            depends_on=[step17_remove_dead_code]
        )
    )

    step19_git_finalization = wf.add_step(
        Step(
            name="finalize_git",
            agent=Agent(
                prompt="""
                Finalize git history:

                1. Review commit history:
                   git log --oneline

                2. Consider squashing commits if too many:
                   - Keep major phase commits separate
                   - Squash minor fixes within phases

                3. Write comprehensive final commit message if squashing:
                   - Summary of entire refactoring
                   - Key changes
                   - Test results

                4. Tag the refactored version:
                   git tag -a v0.1.0-simplified -m "Simplified PET-only version"

                5. Document git history in:
                   claude/reports/refactor/GIT_HISTORY.md

                6. Create PR or merge strategy document if needed
                """,
                agent_type="general-purpose",
                model="sonnet"
            ),
            description="Finalize git history",
            depends_on=[step18_final_documentation]
        )
    )

    # ============================================================================
    # FINAL REPORT
    # ============================================================================

    step20_final_report = wf.add_step(
        Step(
            name="generate_final_report",
            agent=Agent(
                prompt="""
                Generate final summary report:

                1. Review all documents in claude/reports/refactor/
                2. Create FINAL_REPORT.md with:
                   - Executive summary (1 page)
                   - Metrics: lines of code before/after
                   - Metrics: files before/after
                   - Metrics: dependencies before/after
                   - Test results: pass/fail summary
                   - Efficiency: before/after comparison
                   - Recommendations for next steps
                   - Known issues or limitations

                3. Create visual summary if helpful:
                   - Architecture before/after diagram
                   - Data flow before/after diagram

                4. Output to console a summary of the refactoring
                """,
                agent_type="general-purpose",
                model="opus"
            ),
            description="Generate final summary report",
            depends_on=[step19_git_finalization]
        )
    )

    return wf


if __name__ == "__main__":
    wf = refactor_metatrain_workflow()
    wf.run()
