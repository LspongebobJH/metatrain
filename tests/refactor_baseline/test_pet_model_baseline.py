"""
Baseline test for PET model forward pass.

This test creates a minimal PET model, runs forward passes in both train and eval modes,
and saves all input/output tensors for future comparison after refactoring.
"""

import os
from pathlib import Path

try:
    import pytest
    PYTEST_AVAILABLE = True
except ImportError:
    PYTEST_AVAILABLE = False

import torch
from metatomic.torch import ModelOutput, System

from metatrain.pet import PET
from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.target_info import get_energy_target_info
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists

from .tensor_utils import save_tensor_dict


# Define baseline output directory
BASELINE_DIR = Path(__file__).parent / "baseline_outputs"


def get_minimal_hypers():
    """Get minimal hyperparameters for a small, fast PET model."""
    return {
        "cutoff": 4.5,
        "cutoff_width": 0.5,
        "cutoff_function": "ShiftedCosine",
        "num_neighbors_adaptive": None,
        "adaptive_cutoff_method": "global",
        "d_pet": 8,
        "d_node": 8,
        "d_head": 4,
        "d_feedforward": 16,
        "num_heads": 2,
        "num_attention_layers": 1,
        "num_gnn_layers": 1,
        "featurizer_type": "gnn",
        "long_range": None,
        "composition_model": None,
        "zbl": None,
        "fixed_scaler_weights": None,
        "target_aggregation": "mean",
    }


def create_test_system():
    """Create a minimal test system with two carbon atoms."""
    system = System(
        types=torch.tensor([6, 6], dtype=torch.long),
        positions=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]], dtype=torch.float32),
        cell=torch.zeros(3, 3, dtype=torch.float32),
        pbc=torch.tensor([False, False, False]),
    )
    return system


def create_multi_atom_system():
    """Create a more complex test system with multiple atoms of different types."""
    # Create a small molecule-like structure: CH4 (methane)
    system = System(
        types=torch.tensor([6, 1, 1, 1, 1], dtype=torch.long),  # C and 4 H atoms
        positions=torch.tensor(
            [
                [0.0, 0.0, 0.0],  # C at origin
                [1.0, 0.0, 0.0],  # H
                [0.0, 1.0, 0.0],  # H
                [0.0, 0.0, 1.0],  # H
                [0.0, 0.0, -1.0],  # H
            ],
            dtype=torch.float32,
        ),
        cell=torch.zeros(3, 3, dtype=torch.float32),
        pbc=torch.tensor([False, False, False]),
    )
    return system


def create_dataset_info():
    """Create minimal DatasetInfo for PET model."""
    return DatasetInfo(
        length_unit="Angstrom",
        atomic_types=[1, 6, 7, 8],  # H, C, N, O
        targets={
            "energy": get_energy_target_info(
                "energy", {"quantity": "energy", "unit": "eV"}
            )
        },
    )


def extract_tensor_data(outputs, prefix=""):
    """
    Recursively extract tensor data from model outputs.

    Args:
        outputs: Model output (can be dict, TensorMap, TensorBlock, or Tensor)
        prefix: Prefix for tensor names in the output dictionary

    Returns:
        Dictionary mapping tensor names to tensors
    """
    tensor_dict = {}

    if isinstance(outputs, dict):
        for key, value in outputs.items():
            sub_dict = extract_tensor_data(value, prefix=f"{prefix}{key}.")
            tensor_dict.update(sub_dict)
    elif hasattr(outputs, "block"):  # TensorMap
        try:
            block = outputs.block()
            tensor_dict[f"{prefix}values"] = block.values
            if hasattr(block, "gradients_list"):
                for grad_name in block.gradients_list():
                    grad = block.gradient(grad_name)
                    tensor_dict[f"{prefix}gradient.{grad_name}.values"] = grad.values
        except Exception as e:
            # If extraction fails, just store what we can
            pass
    elif isinstance(outputs, torch.Tensor):
        tensor_dict[prefix.rstrip(".")] = outputs

    return tensor_dict


def save_system_data(system, prefix=""):
    """Extract and save tensors from a System object."""
    tensor_dict = {
        f"{prefix}types": system.types,
        f"{prefix}positions": system.positions,
        f"{prefix}cell": system.cell,
    }

    # Save neighbor list data if present
    if hasattr(system, "known_neighbor_lists") and system.known_neighbor_lists():
        for i, nl_options in enumerate(system.known_neighbor_lists()):
            nl = system.get_neighbor_list(nl_options)
            tensor_dict[f"{prefix}nl_{i}.samples"] = nl.samples.values
            tensor_dict[f"{prefix}nl_{i}.values"] = nl.values

    return tensor_dict


@pytest.fixture if PYTEST_AVAILABLE else lambda f: f
def model_and_system():
    """Fixture providing a PET model and test system."""
    hypers = get_minimal_hypers()
    dataset_info = create_dataset_info()

    # Create model
    model = PET(hypers, dataset_info)

    # Create system with neighbor lists
    system = create_test_system()
    system = get_system_with_neighbor_lists(system, model.requested_neighbor_lists())

    return model, system


def test_pet_forward_train_mode(model_and_system):
    """
    Test PET model forward pass in training mode and save baseline outputs.
    """
    model, system = model_and_system

    # Set to training mode
    model.train()

    # Define outputs
    outputs = {"energy": ModelOutput(per_atom=False)}

    # Run forward pass
    result = model([system], outputs)

    # Extract tensors from inputs
    input_tensors = save_system_data(system, prefix="input.")
    input_tensors["input.mode"] = torch.tensor([1.0])  # 1.0 for train mode

    # Extract tensors from outputs
    output_tensors = extract_tensor_data(result, prefix="output.")

    # Combine all tensors
    all_tensors = {**input_tensors, **output_tensors}

    # Save to file
    output_file = BASELINE_DIR / "train_mode_baseline.pt"
    save_tensor_dict(all_tensors, str(output_file))

    # Assertions to ensure data is valid
    assert "output.energy.values" in all_tensors
    assert all_tensors["output.energy.values"].shape[0] == 1  # One system
    print(f"Saved {len(all_tensors)} tensors from training mode forward pass")


def test_pet_forward_eval_mode(model_and_system):
    """
    Test PET model forward pass in evaluation mode and save baseline outputs.
    """
    model, system = model_and_system

    # Set to evaluation mode
    model.eval()

    # Define outputs
    outputs = {"energy": ModelOutput(per_atom=False)}

    # Run forward pass with no_grad
    with torch.no_grad():
        result = model([system], outputs)

    # Extract tensors from inputs
    input_tensors = save_system_data(system, prefix="input.")
    input_tensors["input.mode"] = torch.tensor([0.0])  # 0.0 for eval mode

    # Extract tensors from outputs
    output_tensors = extract_tensor_data(result, prefix="output.")

    # Combine all tensors
    all_tensors = {**input_tensors, **output_tensors}

    # Save to file
    output_file = BASELINE_DIR / "eval_mode_baseline.pt"
    save_tensor_dict(all_tensors, str(output_file))

    # Assertions to ensure data is valid
    assert "output.energy.values" in all_tensors
    assert all_tensors["output.energy.values"].shape[0] == 1  # One system
    print(f"Saved {len(all_tensors)} tensors from evaluation mode forward pass")


def test_pet_forward_multi_system(model_and_system):
    """
    Test PET model forward pass with multiple systems in a batch.
    """
    model, _ = model_and_system

    # Create multiple systems
    system1 = create_test_system()
    system2 = create_multi_atom_system()

    # Add neighbor lists
    system1 = get_system_with_neighbor_lists(system1, model.requested_neighbor_lists())
    system2 = get_system_with_neighbor_lists(system2, model.requested_neighbor_lists())

    # Set to evaluation mode
    model.eval()

    # Define outputs
    outputs = {"energy": ModelOutput(per_atom=False)}

    # Run forward pass
    with torch.no_grad():
        result = model([system1, system2], outputs)

    # Extract tensors from inputs
    input_tensors = {}
    input_tensors.update(save_system_data(system1, prefix="input.sys0."))
    input_tensors.update(save_system_data(system2, prefix="input.sys1."))
    input_tensors["input.num_systems"] = torch.tensor([2])

    # Extract tensors from outputs
    output_tensors = extract_tensor_data(result, prefix="output.")

    # Combine all tensors
    all_tensors = {**input_tensors, **output_tensors}

    # Save to file
    output_file = BASELINE_DIR / "multi_system_baseline.pt"
    save_tensor_dict(all_tensors, str(output_file))

    # Assertions
    assert "output.energy.values" in all_tensors
    assert all_tensors["output.energy.values"].shape[0] == 2  # Two systems
    print(f"Saved {len(all_tensors)} tensors from multi-system forward pass")


def test_pet_forward_with_gradients():
    """
    Test PET model forward pass with energy and forces (gradients).
    """
    hypers = get_minimal_hypers()
    dataset_info = create_dataset_info()

    # Modify dataset_info to include forces
    dataset_info.targets["energy"].gradients = ["positions"]

    # Create model
    model = PET(hypers, dataset_info)
    model.eval()

    # Create system
    system = create_multi_atom_system()
    system = get_system_with_neighbor_lists(system, model.requested_neighbor_lists())

    # Define outputs with forces
    outputs = {"energy": ModelOutput(per_atom=False, explicit_gradients=["positions"])}

    # Run forward pass
    with torch.no_grad():
        result = model([system], outputs)

    # Extract tensors
    input_tensors = save_system_data(system, prefix="input.")
    output_tensors = extract_tensor_data(result, prefix="output.")

    all_tensors = {**input_tensors, **output_tensors}

    # Save to file
    output_file = BASELINE_DIR / "with_forces_baseline.pt"
    save_tensor_dict(all_tensors, str(output_file))

    # Assertions
    assert "output.energy.values" in all_tensors
    print(f"Saved {len(all_tensors)} tensors from forward pass with forces")


if __name__ == "__main__":
    """Run baseline tests and generate outputs when executed directly."""
    print("=" * 80)
    print("Running PET Model Baseline Tests")
    print("=" * 80)

    # Ensure output directory exists
    BASELINE_DIR.mkdir(parents=True, exist_ok=True)

    # Run tests manually
    print("\n1. Testing training mode...")
    hypers = get_minimal_hypers()
    dataset_info = create_dataset_info()
    model = PET(hypers, dataset_info)
    system = create_test_system()
    system = get_system_with_neighbor_lists(system, model.requested_neighbor_lists())

    model.train()
    outputs = {"energy": ModelOutput(per_atom=False)}
    result = model([system], outputs)

    input_tensors = save_system_data(system, prefix="input.")
    input_tensors["input.mode"] = torch.tensor([1.0])
    output_tensors = extract_tensor_data(result, prefix="output.")
    all_tensors = {**input_tensors, **output_tensors}
    save_tensor_dict(all_tensors, str(BASELINE_DIR / "train_mode_baseline.pt"))

    print("\n2. Testing evaluation mode...")
    model.eval()
    with torch.no_grad():
        result = model([system], outputs)
    input_tensors = save_system_data(system, prefix="input.")
    input_tensors["input.mode"] = torch.tensor([0.0])
    output_tensors = extract_tensor_data(result, prefix="output.")
    all_tensors = {**input_tensors, **output_tensors}
    save_tensor_dict(all_tensors, str(BASELINE_DIR / "eval_mode_baseline.pt"))

    print("\n" + "=" * 80)
    print("Baseline tests completed successfully!")
    print(f"Outputs saved to: {BASELINE_DIR}")
    print("=" * 80)
