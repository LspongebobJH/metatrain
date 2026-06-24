"""
Dict-based trainer for PET model - completely removes metatensor dependencies.

This is a simplified trainer that works with:
- SimpleAseDBDataset for data loading
- prepare_batch_full() for batch preparation
- forward_dict() for model forward pass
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

from metatrain.utils.data import TargetInfo
from metatrain.pet.modules.simple_structures import prepare_batch_full
from metatrain.pet.dict_trainer_utils import (
    evaluate_model_dict,
    compute_loss_dict,
    RMSEAccumulatorDict,
    MAEAccumulatorDict,
)

ROOT_LOGGER = logging.getLogger(__name__)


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


class DictTrainer:
    """
    Simplified dict-based trainer for PET model.

    This trainer works entirely with dictionaries and PyTorch tensors,
    removing all metatensor dependencies.
    """

    def __init__(
        self,
        model,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[LambdaLR] = None,
        device: str = "cuda",
        hypers: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the trainer.

        Args:
            model: PET model with forward_dict() method
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            optimizer: Optimizer (if None, creates Adam)
            scheduler: Learning rate scheduler (optional)
            device: Device to train on
            hypers: Training hyperparameters
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        # Set default hyperparameters
        self.hypers = hypers or {}
        self.num_epochs = self.hypers.get("num_epochs", 100)
        self.learning_rate = self.hypers.get("learning_rate", 1e-3)
        self.warmup_fraction = self.hypers.get("warmup_fraction", 0.1)
        self.loss_weights = self.hypers.get("loss_weights", {})
        self.log_interval = self.hypers.get("log_interval", 10)
        self.checkpoint_interval = self.hypers.get("checkpoint_interval", 10)
        self.checkpoint_dir = Path(self.hypers.get("checkpoint_dir", "checkpoints"))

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
        self.best_val_loss = float("inf")

        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        ROOT_LOGGER.info(f"DictTrainer initialized on {device}")
        ROOT_LOGGER.info(f"Training for {self.num_epochs} epochs")
        ROOT_LOGGER.info(f"Learning rate: {self.learning_rate}")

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
            systems = [sys.to(self.device) for sys in batch["systems"]]
            targets = {
                key: {k: v.to(self.device) for k, v in val.items()}
                for key, val in batch["targets"].items()
            }

            # Prepare batch for model
            batch_dict = prepare_batch_full(
                systems,
                model=self.model,
                cutoff_radius=self.model.hypers["cutoff_radius"],
            )

            # Forward pass
            predictions = self.model.forward_dict(
                batch_dict,
                output_list=list(targets.keys()),
            )

            # Compute loss
            loss, loss_dict = compute_loss_dict(
                predictions,
                targets,
                self.loss_weights,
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

    def validate(self) -> Dict[str, float]:
        """
        Validate the model.

        Returns:
            Dictionary with validation metrics
        """
        if self.val_loader is None:
            return {}

        self.model.eval()

        total_loss = 0.0
        loss_components = {}
        n_batches = 0

        val_rmse = RMSEAccumulatorDict()
        val_mae = MAEAccumulatorDict()

        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move batch to device
                systems = [sys.to(self.device) for sys in batch["systems"]]
                targets = {
                    key: {k: v.to(self.device) for k, v in val.items()}
                    for key, val in batch["targets"].items()
                }

                # Prepare batch for model
                batch_dict = prepare_batch_full(
                    systems,
                    model=self.model,
                    cutoff_radius=self.model.hypers["cutoff_radius"],
                )

                # Forward pass
                predictions = self.model.forward_dict(
                    batch_dict,
                    output_list=list(targets.keys()),
                )

                # Compute loss
                loss, loss_dict = compute_loss_dict(
                    predictions,
                    targets,
                    self.loss_weights,
                )

                # Accumulate metrics
                total_loss += loss.item()
                n_batches += 1

                for key, value in loss_dict.items():
                    if key not in loss_components:
                        loss_components[key] = 0.0
                    loss_components[key] += value.item()

                # Update accumulators
                val_rmse.update(predictions, targets)
                val_mae.update(predictions, targets)

        # Compute final metrics
        avg_loss = total_loss / n_batches
        avg_loss_components = {key: val / n_batches for key, val in loss_components.items()}

        rmse_metrics = val_rmse.finalize()
        mae_metrics = val_mae.finalize()

        metrics = {
            "val_loss": avg_loss,
            **{f"val_{k}": v for k, v in avg_loss_components.items()},
            **{f"val_{k}": v for k, v in rmse_metrics.items()},
            **{f"val_{k}": v for k, v in mae_metrics.items()},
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
            "val_loss": [],
        }

        ROOT_LOGGER.info("Starting training...")

        for epoch in range(self.num_epochs):
            self.epoch = epoch

            # Training
            epoch_start = time.time()
            train_metrics = self.train_epoch()
            epoch_time = time.time() - epoch_start

            # Validation
            val_metrics = self.validate()

            # Log metrics
            ROOT_LOGGER.info(f"\nEpoch {epoch}/{self.num_epochs}")
            ROOT_LOGGER.info(f"Time: {epoch_time:.2f}s")
            ROOT_LOGGER.info(f"Train loss: {train_metrics['loss']:.6f}")
            if val_metrics:
                ROOT_LOGGER.info(f"Val loss: {val_metrics['val_loss']:.6f}")

            # Log detailed metrics
            for key, value in train_metrics.items():
                if key != "loss":
                    ROOT_LOGGER.info(f"  Train {key}: {value:.6f}")
            for key, value in val_metrics.items():
                if key != "val_loss":
                    ROOT_LOGGER.info(f"  {key}: {value:.6f}")

            # Save history
            history["train_loss"].append(train_metrics["loss"])
            if val_metrics:
                history["val_loss"].append(val_metrics["val_loss"])

            # Save checkpoint
            if (epoch + 1) % self.checkpoint_interval == 0:
                self.save_checkpoint(val_metrics.get("val_loss", train_metrics["loss"]))

            # Early stopping check
            if val_metrics and val_metrics["val_loss"] < self.best_val_loss:
                self.best_val_loss = val_metrics["val_loss"]
                self.save_checkpoint(val_metrics["val_loss"], is_best=True)

        ROOT_LOGGER.info("Training complete!")
        return history

    def save_checkpoint(self, val_loss: float, is_best: bool = False):
        """
        Save model checkpoint.

        Args:
            val_loss: Validation loss
            is_best: Whether this is the best model so far
        """
        checkpoint = {
            "epoch": self.epoch,
            "step": self.step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_loss": val_loss,
            "best_val_loss": self.best_val_loss,
        }

        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{self.epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        ROOT_LOGGER.info(f"Saved checkpoint to {checkpoint_path}")

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            ROOT_LOGGER.info(f"Saved best model to {best_path}")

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
        self.best_val_loss = checkpoint["best_val_loss"]

        ROOT_LOGGER.info(f"Loaded checkpoint from {checkpoint_path}")
        ROOT_LOGGER.info(f"Resuming from epoch {self.epoch}, step {self.step}")
