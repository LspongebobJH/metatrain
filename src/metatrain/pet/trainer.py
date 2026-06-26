"""
Dict-based trainer for PET model - completely removes metatensor dependencies.

This is a simplified trainer that works with:
- AseDBDatasetCustomized for data loading
- prepare_batch_full() for batch preparation
- forward() for model forward pass
- Dict[str, torch.Tensor] format throughout

No TensorMap, no TensorBlock, no Labels - pure PyTorch.
"""

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import LambdaLR

from .modules.batch import prepare_batch_full
from .utils import (
    RMSEAccumulatorDict,
    MAEAccumulatorDict,
    merge_dict,
    dict_to
)
from .model import PET
from .hypers import trainer_hypers

logger = logging.getLogger(__name__)


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
) -> LambdaLR:
    """
    Cosine annealing scheduler with linear warmup.

    Args:
        optimizer: The optimizer
        num_warmup_steps: Number of warmup steps
        num_training_steps: Total number of training steps

    Returns:
        Learning rate scheduler
    """

    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))
        # Cosine decay
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265359)).item()))

    return LambdaLR(optimizer, lr_lambda)


class Trainer:
    """
    Simplified dict-based trainer for PET model.

    This trainer works entirely with dictionaries and PyTorch tensors,
    removing all metatensor dependencies.
    """

    def __init__(
        self,
        model: PET,
        train_loader: DataLoader,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[LambdaLR] = None,
        device: str = "cuda",
        hypers: Optional[Dict[str, Any]] = {},
    ):
        """
        Initialize the trainer.

        Args:
            model: PET model with forward() method
            train_loader: Training data loader
            optimizer: Optimizer (if None, creates Adam)
            scheduler: Learning rate scheduler (optional)
            device: Device to train on
            hypers: Training hyperparameters
        """
        self.model: PET = model.to(device)
        self.train_loader = train_loader
        self.device = device

        # Set default hyperparameters
        self.hypers = trainer_hypers.copy()
        self.hypers = merge_dict(hypers, self.hypers)
        self.num_epochs = self.hypers["num_epochs"]
        self.learning_rate = self.hypers["learning_rate"]
        self.warmup_fraction = self.hypers["warmup_fraction"]
        self.loss_hypers = self.hypers["loss"]
        self.log_interval = self.hypers["log_interval"]
        self.checkpoint_interval = self.hypers["checkpoint_interval"]
        self.checkpoint_dir = Path(self.hypers["checkpoint_dir"])

        for name, loss_spec in self.loss_hypers.items():
            self.loss_fn_dict = {
                name: torch.nn.HuberLoss(delta=loss_spec["delta"]),
                f"{name}_w": loss_spec["weight"]
            }

        # Create optimizer if not provided
        if optimizer is None:
            self.optimizer = torch.optim.Adam(
                self.model.parameters(),
                lr=self.learning_rate,
            )
        else:
            self.optimizer = optimizer

        # Create scheduler if not provided
        if scheduler is None:
            total_steps = self.num_epochs * len(self.train_loader)
            warmup_steps = int(self.warmup_fraction * total_steps)
            self.scheduler = get_cosine_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=warmup_steps,
                num_training_steps=total_steps,
            )
        else:
            self.scheduler = scheduler

        # Training state
        self.epoch = 0
        self.step = 0

        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Trainer initialized on {device}")
        logger.info(f"Training for {self.num_epochs} epochs")
        logger.info(f"Learning rate: {self.learning_rate}")

    def compute_loss_dict(
        self,
        predictions: Dict[str, Dict[str, torch.Tensor]],
        targets: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """
        Simple MSE loss for dict-based predictions.

        :param predictions: Dict of prediction dicts
        :param targets: Dict of target tensors
        :param loss_weights: Optional weights per target
        :return: Scalar loss
        """
        total_loss = 0.0
        for name in predictions.keys():
            if name not in targets:
                continue

            pred_values = predictions[name]["values"]
            target_values = targets[name]

            loss = self.loss_fn_dict[name](pred_values, target_values)
            weighted_loss = self.loss_fn_dict[f"{name}_w"] * loss
            total_loss += weighted_loss

        return total_loss


    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary with training metrics
        """
        self.model.train()

        total_loss = 0.0
        loss_components = {}
        n_batches = 0

        train_rmse = RMSEAccumulatorDict()
        train_mae = MAEAccumulatorDict()

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")

        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            systems = [dict_to(sys, self.device) for sys in batch["systems"]]
            targets = dict_to(batch["targets"], self.device)

            # Prepare batch for model
            batch_dict = prepare_batch_full(
                systems,
                cutoff=self.model.hypers["cutoff"],
                cutoff_width=self.model.hypers["cutoff_width"],
                cutoff_function=self.model.hypers["cutoff_function"],
                num_neighbors_adaptive=self.model.hypers["num_neighbors_adaptive"],
                adaptive_cutoff_method=self.model.hypers["adaptive_cutoff_method"],
            )

            # Forward pass
            predictions = self.model.forward(
                batch_dict,
                output_list=list(targets.keys()),
            )

            # Compute loss
            loss, loss_dict = self.compute_loss_dict(
                predictions,
                targets,
            )

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            # Accumulate metrics
            total_loss += loss.item()
            n_batches += 1

            for key, value in loss_dict.items():
                if key not in loss_components:
                    loss_components[key] = 0.0
                loss_components[key] += value.item()

            # Update accumulators
            train_rmse.update(predictions, targets)
            train_mae.update(predictions, targets)

            # Update progress bar
            if batch_idx % self.log_interval == 0:
                pbar.set_postfix({"loss": loss.item()})

            self.step += 1

        # Compute final metrics
        avg_loss = total_loss / n_batches
        avg_loss_components = {key: val / n_batches for key, val in loss_components.items()}

        rmse_metrics = train_rmse.finalize()
        mae_metrics = train_mae.finalize()

        metrics = {
            "loss": avg_loss,
            **avg_loss_components,
            **rmse_metrics,
            **mae_metrics,
        }

        return metrics

    def train(self) -> Dict[str, List[float]]:
        """
        Run full training loop.

        Returns:
            Dictionary with training history
        """
        history = {
            "train_loss": [],
        }

        logger.info("Starting training...")

        for epoch in range(self.num_epochs):
            self.epoch = epoch

            # Training
            epoch_start = time.time()
            train_metrics = self.train_epoch()
            epoch_time = time.time() - epoch_start

            # Log metrics
            logger.info(f"\nEpoch {epoch}/{self.num_epochs}")
            logger.info(f"Time: {epoch_time:.2f}s")
            logger.info(f"Train loss: {train_metrics['loss']:.6f}")

            # Log detailed metrics
            for key, value in train_metrics.items():
                if key != "loss":
                    logger.info(f"  Train {key}: {value:.6f}")

            # Save history
            history["train_loss"].append(train_metrics["loss"])

            # Save checkpoint
            if (epoch + 1) % self.checkpoint_interval == 0:
                self.save_checkpoint(train_metrics["loss"])

        logger.info("Training complete!")
        return history

    def save_checkpoint(self):
        """
        Save model checkpoint.

        Args:
            train_loss: Training loss
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            "epoch": self.epoch,
            "step": self.step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
        }

        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"model_{self.epoch}_{self.step}.ckpt"
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Saved checkpoint to {checkpoint_path}")

    def load_checkpoint(self, checkpoint_path: Union[str, Path]):
        """
        Load model checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]

        logger.info(f"Loaded checkpoint from {checkpoint_path}")
        logger.info(f"Resuming from epoch {self.epoch}, step {self.step}")
