"""
Dict-based training utilities for PET model - removes all metatensor dependencies.

This module provides pure PyTorch/dict implementations of:
- Model evaluation
- Loss computation
- Metric accumulators (RMSE, MAE)
- Scalers

All functions work with Dict[str, Dict[str, torch.Tensor]] instead of Dict[str, TensorMap].
"""

import torch
from typing import Dict, List, Optional, Tuple
from ase.units import GPa


def evaluate_model_dict(
    model,
    batch: Dict[str, torch.Tensor],
    targets: Dict[str, Dict[str, torch.Tensor]],
    is_training: bool = True,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    Evaluate model using dict-based forward pass.

    Args:
        model: PET model with forward_dict() method
        batch: Batch dictionary from prepare_batch_full()
        targets: Dict of target tensors with gradient info
        is_training: Whether in training mode

    Returns:
        Dict[str, Dict[str, torch.Tensor]] with predictions
    """
    # Determine which outputs to compute based on targets
    output_list = []
    for target_name in targets.keys():
        # Extract base target name (remove gradient suffix)
        if "_positions_gradients" in target_name:
            base_name = target_name.replace("_positions_gradients", "")
            if base_name not in output_list:
                output_list.append(base_name)
        elif "_strain_gradients" in target_name:
            base_name = target_name.replace("_strain_gradients", "")
            if base_name not in output_list:
                output_list.append(base_name)
        else:
            if target_name not in output_list:
                output_list.append(target_name)

    # Forward pass
    predictions = model.forward_dict(batch, output_list)

    return predictions


def compute_loss_dict(
    predictions: Dict[str, Dict[str, torch.Tensor]],
    targets: Dict[str, Dict[str, torch.Tensor]],
    loss_weights: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Compute MSE loss between predictions and targets.

    Args:
        predictions: Model predictions
        targets: Ground truth targets
        loss_weights: Optional weights for each target

    Returns:
        (total_loss, loss_dict) where loss_dict contains per-target losses
    """
    if loss_weights is None:
        loss_weights = {key: 1.0 for key in targets.keys()}

    total_loss = torch.tensor(0.0, device=next(iter(predictions.values()))["values"].device)
    loss_dict = {}

    for target_name, target_data in targets.items():
        if target_name not in predictions:
            continue

        pred_data = predictions[target_name]

        # Compute MSE
        diff = pred_data["values"] - target_data["values"]
        mse = torch.mean(diff ** 2)

        weight = loss_weights.get(target_name, 1.0)
        weighted_loss = weight * mse

        total_loss = total_loss + weighted_loss
        loss_dict[target_name] = weighted_loss.detach()

    return total_loss, loss_dict


class RMSEAccumulatorDict:
    """
    Accumulates RMSE for dict-based predictions and targets.

    Works with Dict[str, Dict[str, torch.Tensor]] format.
    """

    def __init__(self):
        self.information: Dict[str, Tuple[float, int]] = {}

    def update(
        self,
        predictions: Dict[str, Dict[str, torch.Tensor]],
        targets: Dict[str, Dict[str, torch.Tensor]],
        extra_data: Optional[Dict] = None,
    ) -> None:
        """
        Update accumulator with new predictions and targets.

        Args:
            predictions: Model predictions
            targets: Ground truth targets
            extra_data: Optional extra data (masks, etc.)
        """
        for key, target_data in targets.items():
            if key not in predictions:
                continue

            pred_data = predictions[key]

            # Get values
            target_values = target_data["values"]
            pred_values = pred_data["values"]

            # Compute squared errors
            squared_errors = (pred_values - target_values) ** 2
            sum_squared = squared_errors.sum().item()
            n_elements = squared_errors.numel()

            # Accumulate
            if key not in self.information:
                self.information[key] = (sum_squared, n_elements)
            else:
                old_sum, old_count = self.information[key]
                self.information[key] = (old_sum + sum_squared, old_count + n_elements)

    def finalize(self, not_per_atom: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Compute final RMSE values.

        Args:
            not_per_atom: List of targets that should not be normalized per-atom

        Returns:
            Dict mapping target names to RMSE values
        """
        if not_per_atom is None:
            not_per_atom = []

        finalized = {}
        for key, (sum_squared, n_elements) in self.information.items():
            rmse = (sum_squared / n_elements) ** 0.5

            # Convert stress to GPa
            if "stress" in key:
                rmse /= GPa

            finalized[f"{key} RMSE"] = rmse

        return finalized


class MAEAccumulatorDict:
    """
    Accumulates MAE for dict-based predictions and targets.

    Works with Dict[str, Dict[str, torch.Tensor]] format.
    """

    def __init__(self):
        self.information: Dict[str, Tuple[float, int]] = {}

    def update(
        self,
        predictions: Dict[str, Dict[str, torch.Tensor]],
        targets: Dict[str, Dict[str, torch.Tensor]],
        extra_data: Optional[Dict] = None,
    ) -> None:
        """
        Update accumulator with new predictions and targets.

        Args:
            predictions: Model predictions
            targets: Ground truth targets
            extra_data: Optional extra data (masks, etc.)
        """
        for key, target_data in targets.items():
            if key not in predictions:
                continue

            pred_data = predictions[key]

            # Get values
            target_values = target_data["values"]
            pred_values = pred_data["values"]

            # Compute absolute errors
            abs_errors = torch.abs(pred_values - target_values)
            sum_abs = abs_errors.sum().item()
            n_elements = abs_errors.numel()

            # Accumulate
            if key not in self.information:
                self.information[key] = (sum_abs, n_elements)
            else:
                old_sum, old_count = self.information[key]
                self.information[key] = (old_sum + sum_abs, old_count + n_elements)

    def finalize(self, not_per_atom: Optional[List[str]] = None) -> Dict[str, float]:
        """
        Compute final MAE values.

        Args:
            not_per_atom: List of targets that should not be normalized per-atom

        Returns:
            Dict mapping target names to MAE values
        """
        if not_per_atom is None:
            not_per_atom = []

        finalized = {}
        for key, (sum_abs, n_elements) in self.information.items():
            mae = sum_abs / n_elements

            # Convert stress to GPa
            if "stress" in key:
                mae /= GPa

            finalized[f"{key} MAE"] = mae

        return finalized


class ScalerDict:
    """
    Simple scaler for dict-based data.

    Stores mean and std for each target and applies/removes scaling.
    """

    def __init__(self):
        self.scale_factors: Dict[str, Dict[str, torch.Tensor]] = {}

    def fit(
        self,
        data: Dict[str, Dict[str, torch.Tensor]],
    ) -> None:
        """
        Compute scaling factors from data.

        Args:
            data: Dict of target tensors
        """
        for key, target_data in data.items():
            values = target_data["values"]
            mean = values.mean()
            std = values.std()

            # Avoid division by zero
            if std < 1e-8:
                std = torch.tensor(1.0, device=std.device)

            self.scale_factors[key] = {
                "mean": mean,
                "std": std,
            }

    def transform(
        self,
        data: Dict[str, Dict[str, torch.Tensor]],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Apply scaling to data.

        Args:
            data: Dict of target tensors

        Returns:
            Scaled data
        """
        scaled = {}
        for key, target_data in data.items():
            if key not in self.scale_factors:
                scaled[key] = target_data
                continue

            values = target_data["values"]
            mean = self.scale_factors[key]["mean"]
            std = self.scale_factors[key]["std"]

            scaled_values = (values - mean) / std

            scaled[key] = {
                "values": scaled_values,
                **{k: v for k, v in target_data.items() if k != "values"}
            }

        return scaled

    def inverse_transform(
        self,
        data: Dict[str, Dict[str, torch.Tensor]],
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        Remove scaling from data.

        Args:
            data: Scaled dict of target tensors

        Returns:
            Unscaled data
        """
        unscaled = {}
        for key, target_data in data.items():
            if key not in self.scale_factors:
                unscaled[key] = target_data
                continue

            values = target_data["values"]
            mean = self.scale_factors[key]["mean"]
            std = self.scale_factors[key]["std"]

            unscaled_values = values * std + mean

            unscaled[key] = {
                "values": unscaled_values,
                **{k: v for k, v in target_data.items() if k != "values"}
            }

        return unscaled
