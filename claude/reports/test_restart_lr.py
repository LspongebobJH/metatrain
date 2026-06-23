#!/usr/bin/env python3
"""
Test script to verify restart_lr functionality.
Tests that:
1. Normal training continues with the saved LR schedule
2. With restart_lr, the scheduler is reset for remaining epochs
"""

import torch
from metatrain.pet.trainer import get_scheduler


class MockHypers(dict):
    """Mock hyperparameters object that behaves like both dict and object."""

    def __getitem__(self, key):
        return dict.__getitem__(self, key)

    def get(self, key, default=None):
        return dict.get(self, key, default)


def test_scheduler_no_restart():
    """Test scheduler with full schedule (no restart)."""
    print("=" * 80)
    print("Test 1: Full schedule (no restart)")
    print("=" * 80)

    hypers = MockHypers({
        "num_epochs": 10,
        "warmup_fraction": 0.1,
        "learning_rate": 1e-3,
    })

    steps_per_epoch = 100
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=hypers["learning_rate"])

    scheduler = get_scheduler(optimizer, hypers, steps_per_epoch, restart_epoch=None)

    print(f"\nSchedule for {hypers['num_epochs']} epochs, {steps_per_epoch} steps/epoch")
    print(f"Total steps: {hypers['num_epochs'] * steps_per_epoch}")
    print(f"Warmup steps: {int(hypers['warmup_fraction'] * hypers['num_epochs'] * steps_per_epoch)}")
    print("\nLearning rates at key steps:")

    for step in [0, 10, 50, 100, 500, 900, 950, 999]:
        for _ in range(step - scheduler.last_epoch):
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        print(f"  Step {step:4d}: LR = {lr:.6e}")


def test_scheduler_with_restart():
    """Test scheduler with restart from epoch 3."""
    print("\n" + "=" * 80)
    print("Test 2: Restart from epoch 3 (remaining 7 epochs)")
    print("=" * 80)

    hypers = MockHypers({
        "num_epochs": 10,
        "warmup_fraction": 0.1,
        "learning_rate": 1e-3,
    })

    steps_per_epoch = 100
    restart_epoch = 3  # Already completed epochs 0, 1, 2
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=hypers["learning_rate"])

    scheduler = get_scheduler(optimizer, hypers, steps_per_epoch, restart_epoch=restart_epoch)

    remaining_epochs = hypers["num_epochs"] - restart_epoch
    total_steps = remaining_epochs * steps_per_epoch
    warmup_steps = int(hypers["warmup_fraction"] * total_steps)

    print(f"\nRestart from epoch {restart_epoch}")
    print(f"Remaining epochs: {remaining_epochs}")
    print(f"Total steps (from restart): {total_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print("\nLearning rates at key steps (relative to restart):")

    for step in [0, 10, 35, 70, 100, 350, 650, 699]:
        for _ in range(step - scheduler.last_epoch):
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        epoch = restart_epoch + step // steps_per_epoch
        print(f"  Step {step:4d} (epoch {epoch}): LR = {lr:.6e}")


def test_comparison():
    """Compare the schedules to verify restart behavior."""
    print("\n" + "=" * 80)
    print("Test 3: Comparison - Step 0 should have the same LR")
    print("=" * 80)

    hypers = MockHypers({
        "num_epochs": 10,
        "warmup_fraction": 0.1,
        "learning_rate": 1e-3,
    })

    steps_per_epoch = 100

    # Full schedule
    optimizer1 = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=hypers["learning_rate"])
    scheduler1 = get_scheduler(optimizer1, hypers, steps_per_epoch, restart_epoch=None)

    # Restart schedule
    optimizer2 = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=hypers["learning_rate"])
    scheduler2 = get_scheduler(optimizer2, hypers, steps_per_epoch, restart_epoch=3)

    lr1_step0 = optimizer1.param_groups[0]["lr"]
    lr2_step0 = optimizer2.param_groups[0]["lr"]

    print(f"\nFull schedule - Step 0 LR: {lr1_step0:.6e}")
    print(f"Restart schedule - Step 0 LR: {lr2_step0:.6e}")
    print(f"Both start at the same base LR: {lr1_step0 == lr2_step0}")


if __name__ == "__main__":
    test_scheduler_no_restart()
    test_scheduler_with_restart()
    test_comparison()
    print("\n" + "=" * 80)
    print("All tests completed!")
    print("=" * 80)
