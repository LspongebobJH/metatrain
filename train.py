"""
Training entry point for PET models using dict_trainer.

Requirements:
    - torch
    - yaml (PyYAML)
    - metatrain package installed
    - ASE (ase)
    - fairchem

Usage:
    python train.py --config configs/pet-omat-xs-v1.0.0-lr-1e-3.yaml

Note: Make sure you have activated the appropriate conda/virtual environment
      with all dependencies installed before running this script.
"""

import argparse
import logging
import sys
import yaml
import os
from pathlib import Path
from typing import Dict
import torch
from torch.utils.data import DataLoader, DistributedSampler
from omegaconf import OmegaConf

from metatrain.pet import PET
from metatrain.pet.trainer import Trainer
from metatrain.pet.ase_dataloader import AseDBDatasetCustomized, simple_collate_fn

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('training.log')
    ]
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def init_nccl_group() -> tuple[torch.device, int, int]:
    """
    Initialize the default NCCL process group for a Slurm-launched run.

    The device mapping follows the current metatrain convention: use the local rank
    modulo the number of visible CUDA devices so the setup works both when ranks see
    all GPUs on the node and when each rank only sees a single GPU.

    :param port: The port to use for communication in the distributed environment.
    :return: The local CUDA device, world size, and global rank.
    """
    local_rank = int(os.environ["LOCAL_RANK"])
    device_number = local_rank % torch.cuda.device_count()
    device = torch.device("cuda", device_number)
    torch.cuda.set_device(device)
    torch.distributed.init_process_group(backend="nccl", device_id=device)
    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()

    logging.info(
        f"Distributed environment set up with "
        f"MASTER_ADDR={os.environ['MASTER_ADDR']}, "
        f"MASTER_PORT={os.environ['MASTER_PORT']}, "
        f"WORLD_SIZE={os.environ['WORLD_SIZE']}, "
        f"RANK={os.environ['RANK']}, LOCAL_RANK={os.environ['LOCAL_RANK']}"
    )

    return world_size, rank

def create_model(config: dict) -> PET:
    """Create PET model from config."""
    model_config = config['architecture']['model']
    atomic_types = config['architecture']['atomic_types']

    # Build model hypers
    model_hypers = {
        'cutoff_radius': model_config['cutoff'],
        'num_gnn_layers': model_config['num_gnn_layers'],
        'num_attention_layers': model_config['num_attention_layers'],
        'd_pet': model_config['d_pet'],
        'd_node': model_config['d_node'],
        'd_head': model_config['d_head'],
        'd_feedforward': model_config['d_feedforward'],
        'num_heads': model_config['num_heads'],
        'normalization': model_config['normalization'],
        'activation': model_config['activation'],
        'attention_temperature': model_config['attention_temperature'],
        'transformer_type': model_config['transformer_type'],
        'featurizer_type': model_config['featurizer_type'],
        'num_neighbors_adaptive': model_config['num_neighbors_adaptive'],
        'adaptive_cutoff_method': model_config['adaptive_cutoff_method'],
        'cutoff_function': model_config['cutoff_function'],
        'cutoff_width': model_config['cutoff_width'],
    }    

    logger.info(f"Creating PET model with {len(atomic_types)} atomic types")

    model = PET(model_hypers)
    return model


def create_dataloader(config: dict) -> tuple:
    """Create dataloader from config using get_dataset."""
    # Convert to OmegaConf for compatibility
    dataset_config = config['training_set']
    training_config = config['architecture']['training']
    batch_size = training_config['batch_size']
    num_workers = training_config['num_workers']
    is_distributed = training_config['is_distributed']

    logger.info(f"Loading dataset from {dataset_config['systems']['read_from']}")

    # Use get_dataset to load the data
    dataset = AseDBDatasetCustomized(
        config={"src": dataset_config['systems']['read_from']},
    )

    logger.info(f"Dataset loaded: {len(dataset)} samples")

    

    sampler = None
    if is_distributed:
        world_size, rank = init_nccl_group()
        sampler = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=True,
            )

    # Create dataloader
    dataloader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            drop_last=(sampler is None),
            collate_fn=simple_collate_fn,
            num_workers=num_workers,
        )

    logger.info(f"Created dataloader: batch_size={batch_size}, num_workers={num_workers}")
    return dataloader


def create_trainer(model: PET, train_loader: DataLoader, config: dict) -> Trainer:
    """Create Trainer from config."""
    training_config = config['architecture']['training']

    # Build hyperparameters dict
    hypers = {
        'num_epochs': training_config['num_epochs'],
        'learning_rate': training_config['learning_rate'],
        'warmup_fraction': training_config.get('warmup_fraction', 0.1),
        'checkpoint_interval': 1,
        'checkpoint_dir': 'checkpoints',
        'log_interval': 10,
    }

    # Add loss weights if specified
    if 'loss' in training_config:
        loss_weights = {}
        for target_name, loss_spec in training_config['loss'].items():
            if isinstance(loss_spec, dict) and 'weight' in loss_spec:
                loss_weights[target_name] = loss_spec['weight']
        hypers['loss_weights'] = loss_weights

    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")

    # Create trainer
    logger.info(f"Creating trainer: epochs={hypers['num_epochs']}, lr={hypers['learning_rate']}")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        device=device,
        hypers=hypers,
    )

    return trainer


def main():
    parser = argparse.ArgumentParser(description='Train PET model using dict_trainer')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()

    # Load config
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Create dataloader first to get target_info
    logger.info("Creating dataloader...")
    train_loader = create_dataloader(config)

    # Create model
    logger.info("Creating model...")
    model = create_model(config)

    # Create trainer
    logger.info("Creating trainer...")
    trainer = create_trainer(model, train_loader, config)

    # Train
    logger.info("Starting training...")
    history = trainer.train()

    logger.info("Training complete!")
    logger.info(f"Final train loss: {history['train_loss'][-1]:.6f}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
