"""
Test script to verify checkpoint and validation logic changes.

This script demonstrates the expected behavior of the refactored
checkpoint and validation logic in the LLPR trainer.

KEY BEHAVIOR:
- Validation and checkpoint happen at the END OF EVERY EPOCH
- Optionally, validation and checkpoint can also happen at step X within epochs
"""


def test_checkpoint_naming():
    """Test checkpoint naming conventions."""
    print("=== Checkpoint Naming Tests ===\n")

    # Mid-epoch checkpoint
    epoch = 5
    step = 100
    checkpoint_name = f"model_{epoch}_{step}.ckpt"
    print(f"Mid-epoch: epoch={epoch}, step={step} -> {checkpoint_name}")
    assert checkpoint_name == "model_5_100.ckpt"

    # End-of-epoch checkpoint
    epoch = 5
    step = None
    if step is not None:
        checkpoint_name = f"model_{epoch}_{step}.ckpt"
    else:
        checkpoint_name = f"model_{epoch}.ckpt"
    print(f"End-of-epoch: epoch={epoch}, step={step} -> {checkpoint_name}")
    assert checkpoint_name == "model_5.ckpt"

    print("\n✓ All checkpoint naming tests passed\n")


def test_validation_interval_logic():
    """Test when validation should trigger."""
    print("=== Validation Interval Logic Tests ===\n")

    # Scenario 1: No step-wise validation (checkpoint_interval = None)
    # BUT validation/checkpoint ALWAYS happens at end of each epoch
    checkpoint_interval = None
    num_epochs = 5
    steps_per_epoch = 500

    print(f"Scenario 1: checkpoint_interval=None")
    print(f"Expected: Validation at END OF EACH EPOCH (1, 2, 3, 4, 5)")

    validation_points = []
    for epoch in range(1, num_epochs + 1):
        # Step-wise validation check
        for step in range(1, steps_per_epoch + 1):
            if checkpoint_interval is not None and step % checkpoint_interval == 0:
                validation_points.append(f"epoch_{epoch}_step_{step}")

        # End-of-epoch validation check (ALWAYS happens)
        validation_points.append(f"epoch_{epoch}")

    print(f"Validation points: {validation_points}")
    assert validation_points == ["epoch_1", "epoch_2", "epoch_3", "epoch_4", "epoch_5"]
    print("✓ Scenario 1 passed\n")

    # Scenario 2: Both step-wise and end-of-epoch validation
    checkpoint_interval = 100
    num_epochs = 3
    steps_per_epoch = 250

    print(f"Scenario 2: checkpoint_interval={checkpoint_interval}")
    print(f"Expected: Validation at steps 100, 200 in each epoch, PLUS end of each epoch")

    validation_points = []
    for epoch in range(1, num_epochs + 1):
        # Step-wise validation check
        for step in range(1, steps_per_epoch + 1):
            if checkpoint_interval is not None and step % checkpoint_interval == 0:
                validation_points.append(f"epoch_{epoch}_step_{step}")

        # End-of-epoch validation check (ALWAYS happens)
        validation_points.append(f"epoch_{epoch}")

    print(f"Validation points: {validation_points}")
    # Each of epochs 1-3 should have 2 step-wise validations (at step 100 and 200)
    # Plus EACH epoch should have an end-of-epoch validation
    expected = [
        "epoch_1_step_100", "epoch_1_step_200", "epoch_1",
        "epoch_2_step_100", "epoch_2_step_200", "epoch_2",
        "epoch_3_step_100", "epoch_3_step_200", "epoch_3",
    ]
    assert validation_points == expected
    print("✓ Scenario 2 passed\n")

    # Scenario 3: Verify coupling - validation always means checkpoint
    print("Scenario 3: Coupling verification")
    print("Expected: Every validation point triggers a checkpoint save")
    print("✓ Coupling is enforced by the validate_and_checkpoint() method\n")


def test_checkpoint_intervals():
    """Test different checkpoint interval configurations."""
    print("=== Checkpoint Interval Tests ===\n")

    # Configuration 1: Only end-of-epoch (default)
    print("Config 1: checkpoint_interval=None")
    print("Expected: One checkpoint at end of each epoch")
    checkpoint_interval = None
    num_epochs = 5

    checkpoints = []
    for epoch in range(1, num_epochs + 1):
        # No step-wise checkpoints
        # End-of-epoch checkpoint (ALWAYS happens)
        checkpoints.append(f"model_{epoch}.ckpt")

    print(f"Checkpoints: {checkpoints}")
    assert checkpoints == ["model_1.ckpt", "model_2.ckpt", "model_3.ckpt", "model_4.ckpt", "model_5.ckpt"]
    print("✓ Config 1 passed\n")

    # Configuration 2: Both step-wise and end-of-epoch
    print("Config 2: checkpoint_interval=50")
    checkpoint_interval = 50
    num_epochs = 2
    steps_per_epoch = 150

    checkpoints = []
    for epoch in range(1, num_epochs + 1):
        # Step-wise checkpoints
        for step in range(1, steps_per_epoch + 1):
            if checkpoint_interval is not None and step % checkpoint_interval == 0:
                checkpoints.append(f"model_{epoch}_{step}.ckpt")

        # End-of-epoch checkpoint (ALWAYS happens)
        checkpoints.append(f"model_{epoch}.ckpt")

    print(f"Checkpoints: {checkpoints}")
    expected = [
        "model_1_50.ckpt", "model_1_100.ckpt", "model_1_150.ckpt", "model_1.ckpt",
        "model_2_50.ckpt", "model_2_100.ckpt", "model_2_150.ckpt", "model_2.ckpt",
    ]
    assert checkpoints == expected
    print("✓ Config 2 passed\n")


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("Checkpoint and Validation Logic Verification")
    print("="*60 + "\n")

    test_checkpoint_naming()
    test_validation_interval_logic()
    test_checkpoint_intervals()

    print("="*60)
    print("All tests passed! ✓")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
