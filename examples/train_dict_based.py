"""
Example training script using dict-based trainer - NO metatensor dependencies.

This demonstrates how to train a PET model using only PyTorch tensors and dicts.
"""

import torch
from pathlib import Path
from torch.utils.data import DataLoader

from metatrain.pet import PET
from metatrain.pet.dict_trainer import DictTrainer
from metatrain.utils.data.simple_ase_dataloader import (
    SimpleAseDBDataset,
    simple_collate_fn,
)
from metatrain.utils.data import TargetInfo


def train_pet_dict_based():
    """Train PET model using dict-based trainer."""

    # 1. Define training targets
    targets = {
        "energy": TargetInfo(quantity="energy", unit="eV"),
        "forces": TargetInfo(quantity="forces", unit="eV/Angstrom"),
    }

    # 2. Create datasets
    train_dataset = SimpleAseDBDataset(
        path="path/to/train.db",
        target_config=targets,
    )

    val_dataset = SimpleAseDBDataset(
        path="path/to/val.db",
        target_config=targets,
    )

    # 3. Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        collate_fn=simple_collate_fn,
        num_workers=4,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=simple_collate_fn,
        num_workers=4,
    )

    # 4. Create model
    model_hypers = {
        "cutoff_radius": 5.0,
        "num_layers": 3,
        "num_channels": 128,
        "max_radial": 8,
        "max_angular": 6,
        # ... other PET hyperparameters
    }

    model = PET(model_hypers, dataset_info=None)

    # 5. Create trainer
    trainer_hypers = {
        "num_epochs": 100,
        "learning_rate": 1e-3,
        "warmup_fraction": 0.1,
        "loss_weights": {
            "energy": 1.0,
            "forces": 10.0,
        },
        "log_interval": 10,
        "checkpoint_interval": 10,
        "checkpoint_dir": "checkpoints",
    }

    trainer = DictTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device="cuda" if torch.cuda.is_available() else "cpu",
        hypers=trainer_hypers,
    )

    # 6. Train
    trainer.train()

    print("Training complete!")
    print(f"Best validation loss: {trainer.best_val_loss:.6f}")


def inference_example():
    """Example of using trained model for inference."""

    # Load trained model
    model = PET.load_checkpoint("checkpoints/best_model.pt")
    model.eval()
    model.to("cuda")

    # Create simple systems
    from metatrain.utils.data.simple_ase_dataloader import atoms_to_simple_system
    from ase.build import bulk
    from metatrain.pet.modules.simple_structures import prepare_batch_full

    # Create a simple system
    atoms = bulk("Cu", "fcc", a=3.6)
    system = atoms_to_simple_system(atoms)
    systems = [system]

    # Prepare batch
    batch = prepare_batch_full(
        systems,
        model=model,
        cutoff_radius=model.hypers["cutoff_radius"],
    )

    # Forward pass
    with torch.no_grad():
        predictions = model.forward_dict(
            batch,
            output_list=["energy", "forces"],
        )

    # Extract results
    energy = predictions["energy"]["values"].item()
    forces = predictions["forces"]["values"]

    print(f"Energy: {energy:.6f} eV")
    print(f"Forces shape: {forces.shape}")
    print(f"Forces:\n{forces}")


if __name__ == "__main__":
    # Example 1: Training
    train_pet_dict_based()

    # Example 2: Inference
    inference_example()
