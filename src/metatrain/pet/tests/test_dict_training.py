"""
Simple test for dict-based training to verify it works end-to-end.

This creates a minimal training scenario and verifies the dict trainer can:
1. Load data
2. Run forward pass
3. Compute loss
4. Backpropagate
5. Track metrics
"""

import pytest
import torch
import tempfile
from pathlib import Path

from metatrain.pet import PET
from metatrain.pet.dict_trainer import DictTrainer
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


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dict_forward_pass(device):
    """Test that forward_dict() runs without errors."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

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
    model = model.to(device)
    model.eval()

    # Create batch
    systems = [create_simple_system(5).to(device) for _ in range(3)]
    batch = prepare_batch_full(
        systems,
        model=model,
        cutoff_radius=5.0,
    )

    # Forward pass
    with torch.no_grad():
        predictions = model.forward_dict(batch, output_list=["energy"])

    # Check output format
    assert "energy" in predictions
    assert "values" in predictions["energy"]
    assert "samples" in predictions["energy"]
    assert predictions["energy"]["values"].shape[0] == 3  # 3 systems


def test_dict_loss_computation():
    """Test loss computation with dict format."""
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
    assert isinstance(loss, torch.Tensor)
    assert loss.item() > 0
    assert "energy" in loss_dict


def test_dict_metrics():
    """Test RMSE and MAE accumulators."""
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
    metrics = rmse.finalize()

    assert "energy RMSE" in metrics
    assert metrics["energy RMSE"] == pytest.approx(0.5, abs=1e-6)

    # Test MAE
    mae = MAEAccumulatorDict()
    mae.update(predictions, targets)
    metrics = mae.finalize()

    assert "energy MAE" in metrics
    assert metrics["energy MAE"] == pytest.approx(0.5, abs=1e-6)


def test_dict_batch_preparation():
    """Test prepare_batch_full creates correct format."""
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
    assert isinstance(batch, dict)
    assert "element_indices_nodes" in batch
    assert "element_indices_neighbors" in batch
    assert "edge_vectors" in batch
    assert "padding_mask" in batch
    assert "system_indices" in batch

    # Check shapes
    n_atoms = sum(len(s.positions) for s in systems)
    assert batch["element_indices_nodes"].shape[0] == n_atoms
    assert batch["system_indices"].shape[0] == n_atoms


def test_backward_pass():
    """Test that gradients flow correctly through dict-based forward."""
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
    for param in model.parameters():
        if param.grad is not None:
            has_grad = True
            break

    assert has_grad, "No gradients computed"


if __name__ == "__main__":
    # Run tests manually
    print("Testing forward pass...")
    test_dict_forward_pass("cpu")
    print("✓ Forward pass works")

    print("Testing loss computation...")
    test_dict_loss_computation()
    print("✓ Loss computation works")

    print("Testing metrics...")
    test_dict_metrics()
    print("✓ Metrics work")

    print("Testing batch preparation...")
    test_dict_batch_preparation()
    print("✓ Batch preparation works")

    print("Testing backward pass...")
    test_backward_pass()
    print("✓ Backward pass works")

    print("\n✅ All dict-based tests passed!")
