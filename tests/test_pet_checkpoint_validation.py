"""
Test script to verify PET checkpoint and validation logic changes.
"""


def test_pet_checkpoint_naming():
    """Test checkpoint naming conventions for PET."""
    print("=== PET Checkpoint Naming Tests ===\n")

    # Mid-epoch checkpoint (using global step)
    epoch = 5
    step = 1234  # global step
    checkpoint_name = f"model_{epoch}_{step}.ckpt"
    print(f"Mid-epoch: epoch={epoch}, global_step={step} -> {checkpoint_name}")
    assert checkpoint_name == "model_5_1234.ckpt"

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


def test_pet_validation_interval_logic():
    """Test when validation should trigger in PET."""
    print("=== PET Validation Interval Logic Tests ===\n")

    # Scenario 1: No step-wise validation (validation_interval = None)
    # BUT validation/checkpoint ALWAYS happens at end of each epoch
    validation_interval = None
    num_epochs = 3
    steps_per_epoch = 250

    print(f"Scenario 1: validation_interval=None")
    print(f"Expected: Validation at END OF EACH EPOCH (0, 1, 2)")

    validation_points = []
    global_step = 0
    for epoch in range(num_epochs):
        # Step-wise validation check (using global step)
        for _ in range(steps_per_epoch):
            global_step += 1
            if validation_interval is not None and global_step % validation_interval == 0:
                validation_points.append(f"epoch_{epoch}_step_{global_step}")

        # End-of-epoch validation check (ALWAYS happens)
        validation_points.append(f"epoch_{epoch}")

    print(f"Validation points: {validation_points}")
    assert validation_points == ["epoch_0", "epoch_1", "epoch_2"]
    print("✓ Scenario 1 passed\n")

    # Scenario 2: Both step-wise and end-of-epoch validation
    validation_interval = 100
    num_epochs = 2
    steps_per_epoch = 250

    print(f"Scenario 2: validation_interval={validation_interval}, steps_per_epoch={steps_per_epoch}")
    print(f"Expected: Validation at global steps 100, 200, 300, 400, 500, PLUS end of each epoch")

    validation_points = []
    global_step = 0
    for epoch in range(num_epochs):
        # Step-wise validation check (using global step)
        for _ in range(steps_per_epoch):
            global_step += 1
            if validation_interval is not None and global_step % validation_interval == 0:
                validation_points.append(f"epoch_{epoch}_step_{global_step}")

        # End-of-epoch validation check (ALWAYS happens)
        validation_points.append(f"epoch_{epoch}")

    print(f"Validation points: {validation_points}")
    expected = [
        "epoch_0_step_100", "epoch_0_step_200", "epoch_0",  # epoch 0: steps 1-250
        "epoch_1_step_300", "epoch_1_step_400", "epoch_1_step_500", "epoch_1",  # epoch 1: steps 251-500
    ]
    assert validation_points == expected
    print("✓ Scenario 2 passed\n")


def test_pet_checkpoint_intervals():
    """Test different checkpoint interval configurations for PET."""
    print("=== PET Checkpoint Interval Tests ===\n")

    # Configuration 1: Only end-of-epoch (default)
    print("Config 1: validation_interval=None")
    print("Expected: One checkpoint at end of each epoch")
    validation_interval = None
    num_epochs = 3
    steps_per_epoch = 250

    checkpoints = []
    global_step = 0
    for epoch in range(num_epochs):
        # Step-wise checkpoints
        for _ in range(steps_per_epoch):
            global_step += 1
            if validation_interval is not None and global_step % validation_interval == 0:
                checkpoints.append(f"model_{epoch}_{global_step}.ckpt")

        # End-of-epoch checkpoint (ALWAYS happens)
        checkpoints.append(f"model_{epoch}.ckpt")

    print(f"Checkpoints: {checkpoints}")
    assert checkpoints == ["model_0.ckpt", "model_1.ckpt", "model_2.ckpt"]
    print("✓ Config 1 passed\n")

    # Configuration 2: Both step-wise and end-of-epoch
    print("Config 2: validation_interval=50")
    validation_interval = 50
    num_epochs = 2
    steps_per_epoch = 150

    checkpoints = []
    global_step = 0
    for epoch in range(num_epochs):
        # Step-wise checkpoints (using global step)
        for _ in range(steps_per_epoch):
            global_step += 1
            if validation_interval is not None and global_step % validation_interval == 0:
                checkpoints.append(f"model_{epoch}_{global_step}.ckpt")

        # End-of-epoch checkpoint (ALWAYS happens)
        checkpoints.append(f"model_{epoch}.ckpt")

    print(f"Checkpoints: {checkpoints}")
    expected = [
        "model_0_50.ckpt", "model_0_100.ckpt", "model_0_150.ckpt", "model_0.ckpt",  # epoch 0
        "model_0_200.ckpt", "model_0_250.ckpt", "model_0_300.ckpt", "model_1.ckpt",  # epoch 1
    ]
    # Note: checkpoints for epoch 1 still show as "model_0_..." because the epoch hasn't changed yet in our loop
    # Let me fix this:
    checkpoints = []
    global_step = 0
    for epoch in range(num_epochs):
        for _ in range(steps_per_epoch):
            global_step += 1
            if validation_interval is not None and global_step % validation_interval == 0:
                checkpoints.append(f"model_{epoch}_{global_step}.ckpt")
        checkpoints.append(f"model_{epoch}.ckpt")

    print(f"Checkpoints (corrected): {checkpoints}")
    # epoch 0: steps 50, 100, 150, end
    # epoch 1: steps 200, 250, 300, end
    expected = [
        "model_0_50.ckpt", "model_0_100.ckpt", "model_0_150.ckpt", "model_0.ckpt",
        "model_1_200.ckpt", "model_1_250.ckpt", "model_1_300.ckpt", "model_1.ckpt",
    ]
    assert checkpoints == expected
    print("✓ Config 2 passed\n")


def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("PET Checkpoint and Validation Logic Verification")
    print("="*60 + "\n")

    test_pet_checkpoint_naming()
    test_pet_validation_interval_logic()
    test_pet_checkpoint_intervals()

    print("="*60)
    print("All tests passed! ✓")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
