"""
Standalone test script for dict-based training - no pytest required.

Run this to verify the dict trainer works end-to-end.
"""

import torch
import sys

from metatrain.pet import PET
from metatrain.pet.modules.simple_structures import prepare_batch_full, SimpleSystem
from metatrain.pet.dict_trainer_utils import (
    compute_loss_dict,
    RMSEAccumulatorDict,
    MAEAccumulatorDict,
)


def create_simple_system(n_atoms=5):
    """Create a simple molecular system for testing."""
    positions = torch.randn(n_atoms, 3, dtype=torch.float64) * 2.0
    types = torch.randint(1, 9, (n_atoms,), dtype=torch.int32)
    cell = torch.eye(3, dtype=torch.float64) * 10.0
    pbc = torch.tensor([True, True, True], dtype=torch.bool)

    return SimpleSystem(positions, types, cell, pbc)


def test_dict_forward_pass():
    """Test that forward_dict() runs without errors."""
    print("Test 1: Dict forward pass...")

    # Create model
    model_hypers = {
        "cutoff_radius": 5.0,
        "num_gnn_layers": 2,
        "num_channels": 32,
        "max_radial": 4,
        "max_angular": 3,
        "num_per_atom_outputs": {"energy": 1},
        "featurizer_type": "feedforward",
    }

    model = PET(model_hypers, dataset_info=None)
    model.eval()

    # Create batch
    systems = [create_simple_system(5) for _ in range(3)]
    batch = prepare_batch_full(
        systems,
        model=model,
        cutoff_radius=5.0,
    )

    # Forward pass
    with torch.no_grad():
        predictions = model.forward_dict(batch, output_list=["energy"])

    # Check output format
    assert "energy" in predictions, "Missing 'energy' in predictions"
    assert "values" in predictions["energy"], "Missing 'values' in predictions['energy']"
    assert "samples" in predictions["energy"], "Missing 'samples' in predictions['energy']"
    assert predictions["energy"]["values"].shape[0] == 3, f"Expected 3 systems, got {predictions['energy']['values'].shape[0]}"

    print("✅ Test 1 passed: forward_dict() works")


def test_dict_loss_computation():
    """Test loss computation with dict format."""
    print("\nTest 2: Dict loss computation...")

    # Create fake predictions and targets
    predictions = {
        "energy": {
            "values": torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32),
            "samples": torch.tensor([0, 1, 2]),
        }
    }

    targets = {
        "energy": {
            "values": torch.tensor([[1.5], [2.5], [3.5]], dtype=torch.float32),
            "samples": torch.tensor([0, 1, 2]),
        }
    }

    # Compute loss
    loss, loss_dict = compute_loss_dict(predictions, targets)

    # Check loss is computed
    assert isinstance(loss, torch.Tensor), "Loss should be a tensor"
    assert loss.item() > 0, "Loss should be positive"
    assert "energy" in loss_dict, "Missing 'energy' in loss_dict"

    print(f"✅ Test 2 passed: loss = {loss.item():.6f}")


def test_dict_metrics():
    """Test RMSE and MAE accumulators."""
    print("\nTest 3: Dict metrics (RMSE and MAE)...")

    # Create fake predictions and targets
    predictions = {
        "energy": {
            "values": torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float32),
            "samples": torch.tensor([0, 1, 2]),
        }
    }

    targets = {
        "energy": {
            "values": torch.tensor([[1.5], [2.5], [3.5]], dtype=torch.float32),
            "samples": torch.tensor([0, 1, 2]),
        }
    }

    # Test RMSE
    rmse = RMSEAccumulatorDict()
    rmse.update(predictions, targets)
    metrics_rmse = rmse.finalize()

    assert "energy RMSE" in metrics_rmse, "Missing 'energy RMSE' in metrics"
    assert abs(metrics_rmse["energy RMSE"] - 0.5) < 1e-5, f"Expected RMSE=0.5, got {metrics_rmse['energy RMSE']}"

    # Test MAE
    mae = MAEAccumulatorDict()
    mae.update(predictions, targets)
    metrics_mae = mae.finalize()

    assert "energy MAE" in metrics_mae, "Missing 'energy MAE' in metrics"
    assert abs(metrics_mae["energy MAE"] - 0.5) < 1e-5, f"Expected MAE=0.5, got {metrics_mae['energy MAE']}"

    print(f"✅ Test 3 passed: RMSE={metrics_rmse['energy RMSE']:.6f}, MAE={metrics_mae['energy MAE']:.6f}")


def test_dict_batch_preparation():
    """Test prepare_batch_full creates correct format."""
    print("\nTest 4: Dict batch preparation...")

    # Create systems
    systems = [create_simple_system(5) for _ in range(3)]

    # Create minimal model
    model_hypers = {
        "cutoff_radius": 5.0,
        "num_gnn_layers": 2,
        "num_channels": 32,
        "max_radial": 4,
        "max_angular": 3,
        "num_per_atom_outputs": {"energy": 1},
        "featurizer_type": "feedforward",
    }

    model = PET(model_hypers, dataset_info=None)

    # Prepare batch
    batch = prepare_batch_full(systems, model=model, cutoff_radius=5.0)

    # Check batch format
    assert isinstance(batch, dict), "Batch should be a dict"
    assert "element_indices_nodes" in batch, "Missing 'element_indices_nodes'"
    assert "element_indices_neighbors" in batch, "Missing 'element_indices_neighbors'"
    assert "edge_vectors" in batch, "Missing 'edge_vectors'"
    assert "padding_mask" in batch, "Missing 'padding_mask'"
    assert "system_indices" in batch, "Missing 'system_indices'"

    # Check shapes
    n_atoms = sum(len(s.positions) for s in systems)
    assert batch["element_indices_nodes"].shape[0] == n_atoms, \
        f"Expected {n_atoms} atoms, got {batch['element_indices_nodes'].shape[0]}"
    assert batch["system_indices"].shape[0] == n_atoms, \
        f"Expected {n_atoms} atoms in system_indices, got {batch['system_indices'].shape[0]}"

    print(f"✅ Test 4 passed: batch prepared for {n_atoms} atoms across 3 systems")


def test_backward_pass():
    """Test that gradients flow correctly through dict-based forward."""
    print("\nTest 5: Backward pass (gradient flow)...")

    # Create model
    model_hypers = {
        "cutoff_radius": 5.0,
        "num_gnn_layers": 2,
        "num_channels": 32,
        "max_radial": 4,
        "max_angular": 3,
        "num_per_atom_outputs": {"energy": 1},
        "featurizer_type": "feedforward",
    }

    model = PET(model_hypers, dataset_info=None)
    model.train()

    # Create batch
    systems = [create_simple_system(5) for _ in range(2)]
    batch = prepare_batch_full(systems, model=model, cutoff_radius=5.0)

    # Forward pass
    predictions = model.forward_dict(batch, output_list=["energy"])

    # Create fake targets
    targets = {
        "energy": {
            "values": torch.randn_like(predictions["energy"]["values"]),
            "samples": predictions["energy"]["samples"],
        }
    }

    # Compute loss and backprop
    loss, _ = compute_loss_dict(predictions, targets)
    loss.backward()

    # Check that gradients exist
    has_grad = False
    grad_count = 0
    for param in model.parameters():
        if param.grad is not None:
            has_grad = True
            grad_count += 1

    assert has_grad, "No gradients found - backprop failed"

    print(f"✅ Test 5 passed: gradients computed for {grad_count} parameters")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Testing Dict-Based Training Infrastructure")
    print("=" * 60)

    try:
        test_dict_forward_pass()
        test_dict_loss_computation()
        test_dict_metrics()
        test_dict_batch_preparation()
        test_backward_pass()

        print("\n" + "=" * 60)
        print("🎉 All tests passed!")
        print("=" * 60)
        print("\nDict-based training infrastructure is working correctly.")
        print("See DICT_TRAINING_GUIDE.md for usage instructions.")

        return 0

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"❌ Test failed with error:")
        print("=" * 60)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
