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
    systems,
    targets: Dict[str, TargetInfo],
    is_training: bool,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    Dict-based version of evaluate_model.

    Uses model.forward() instead of model.forward().

    :param model: Model with forward() method
    :param systems: List of systems or pre-batched dict
    :param targets: Target info dict
    :param is_training: Whether in training mode
    :return: Dict mapping target names to prediction dicts
    """
    # Convert TargetInfo dict to ModelOutput dict
    from metatomic.torch import ModelOutput

    outputs = {}
    for name, target_info in targets.items():
        # Create ModelOutput from TargetInfo
        outputs[name] = ModelOutput(
            quantity=name,
            unit=target_info.unit,
            per_atom=target_info.per_atom,
        )

    # Set model mode
    if is_training:
        model.train()
    else:
        model.eval()

    # Call forward
    with torch.set_grad_enabled(is_training):
        predictions = model.forward(
            systems=systems,
            outputs=outputs,
            selected_atoms=None,
        )

    return predictions


def compute_loss_dict(
    predictions: Dict[str, Dict[str, torch.Tensor]],
    targets: Dict[str, torch.Tensor],
    loss_weights: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """
    Simple MSE loss for dict-based predictions.

    :param predictions: Dict of prediction dicts
    :param targets: Dict of target tensors
    :param loss_weights: Optional weights per target
    :return: Scalar loss
    """
    if loss_weights is None:
        loss_weights = {k: 1.0 for k in predictions.keys()}

    total_loss = 0.0
    for name in predictions.keys():
        if name not in targets:
            continue

        pred_values = predictions[name]["values"]
        target_values = targets[name]

        # Simple MSE
        loss = ((pred_values - target_values) ** 2).mean()
        total_loss = total_loss + loss_weights.get(name, 1.0) * loss

    return total_loss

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
