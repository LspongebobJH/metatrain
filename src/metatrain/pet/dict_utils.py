"""
Dict-based evaluation utilities to replace TensorMap-based evaluate_model.
"""

from typing import Dict, List, Optional
import torch

from metatrain.utils.data import TargetInfo


def evaluate_model_dict(
    model,
    systems,
    targets: Dict[str, TargetInfo],
    is_training: bool,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    Dict-based version of evaluate_model.

    Uses model.forward_dict() instead of model.forward().

    :param model: Model with forward_dict() method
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

    # Call forward_dict
    with torch.set_grad_enabled(is_training):
        predictions = model.forward_dict(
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
