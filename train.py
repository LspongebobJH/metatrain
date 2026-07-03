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
from torch.utils.data import DistributedSampler
from torch_geometric.loader import DataLoader

from omegaconf import OmegaConf
import numpy as np
import random

from metatrain.pet import PET
from metatrain.pet.trainer import Trainer
from metatrain.pet.ase_dataloader import AseDBDatasetCustomized
from metatrain.pet.hypers import trainer_hypers, model_hypers, data_hypers, envs
from metatrain.pet.utils import merge_dict
import os

DEBUG = os.environ.get("DEBUG", False)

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


def load_config(
        config_path: str,
        model_hypers: Dict,
        trainer_hypers: Dict,
        data_hypers: Dict
    ) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    model_hypers = merge_dict(config['model_hypers'], model_hypers)
    trainer_hypers = merge_dict(config['trainer_hypers'], trainer_hypers)
    data_hypers = merge_dict(config['data_hypers'], data_hypers)

    # hack
    trainer_hypers['learning_rate'] = float(trainer_hypers['learning_rate'])

    return model_hypers, trainer_hypers, data_hypers

def setup_distributed_training(trainer_hypers: dict, envs: dict) -> None:
    """Setup distributed training environment if specified in trainer_hypers."""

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
    
    if trainer_hypers['distributed']:
        world_size, rank = init_nccl_group()
        envs['world_size'] = world_size
        envs['rank'] = rank
        logger.info(f"Distributed training initialized: world_size={world_size}, rank={rank}")
    return envs

def setup_random_seed() -> None:
    seed=42
    logging.info(f"Random seed of this run is seed")
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

def create_model(config: dict) -> PET:
    """Create PET model from config."""
    logger.info(f"Creating PET model")

    model = PET(config)
    return model


def create_dataloader(envs: dict, data_hypers: dict, trainer_hypers: dict, model_hypers: dict) -> tuple:
    """Create dataloader from config using get_dataset."""
    # Convert to OmegaConf for compatibility
    
    batch_size = trainer_hypers['batch_size']
    num_workers = trainer_hypers['num_workers']
    distributed = trainer_hypers['distributed']
    cutoff = model_hypers['cutoff']

    logger.info(f"Loading dataset from {data_hypers['read_from']}")

    # Use get_dataset to load the data
    dataset = AseDBDatasetCustomized(
        cutoff=cutoff,
        config={"src": data_hypers['read_from']},
    )

    logger.info(f"Dataset loaded: {len(dataset)} samples")

    sampler = None
    if distributed:
        sampler = DistributedSampler(
                dataset,
                num_replicas=envs['world_size'],
                rank=envs['rank'],
                shuffle=True,
                drop_last=True,
            )

    # Create dataloader
    dataloader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=(sampler is None and DEBUG is False),
            drop_last=(sampler is None),
            num_workers=num_workers,
        )

    logger.info(f"Created dataloader: batch_size={batch_size}, num_workers={num_workers}")
    return dataloader


def create_trainer(model: PET, train_loader: DataLoader, config: dict) -> Trainer:
    """Create Trainer from config."""
    train_config = config

    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")

    # Create trainer
    logger.info(f"Creating trainer: epochs={train_config['num_epochs']}, lr={train_config['learning_rate']}")

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        device=device,
        hypers=train_config,
    )

    return trainer


def main(
    model_hypers,
    trainer_hypers,
    data_hypers,
    envs
):
    torch.set_default_dtype(torch.float64)
    model_hypers = model_hypers.copy()
    trainer_hypers = trainer_hypers.copy()
    data_hypers = data_hypers.copy()
    envs = envs.copy()

    parser = argparse.ArgumentParser(description='Train PET model using dict_trainer')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config file')
    args = parser.parse_args()

    # Load config
    logger.info(f"Loading config from {args.config}")
    model_hypers, trainer_hypers, data_hypers = load_config(
        args.config,
        model_hypers,
        trainer_hypers,
        data_hypers
    )
    
    # Set random seed
    setup_random_seed()

    # Setup distributed training if specified
    envs = setup_distributed_training(trainer_hypers, envs)

    # Create dataloader first to get target_info
    logger.info("Creating dataloader...")
    train_loader = create_dataloader(envs, data_hypers, trainer_hypers, model_hypers)

    # Create model
    logger.info("Creating model...")
    model = create_model(model_hypers)

    # Create trainer
    logger.info("Creating trainer...")
    trainer = create_trainer(model, train_loader, trainer_hypers)

    # Train
    logger.info("Starting training...")
    history = trainer.train()

    logger.info("Training complete!")
    logger.info(f"Final train loss: {history['train_loss'][-1]:.6f}")

    return 0


if __name__ == '__main__':
    sys.exit(main(
        model_hypers,
        trainer_hypers,
        data_hypers,
        envs
    ))
