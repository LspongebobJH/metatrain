"""
Simple output format for PET model - replaces metatensor.TensorMap
"""

from dataclasses import dataclass
from typing import Dict, Optional
import torch


@dataclass
class SimplePrediction:
    """
    Simple prediction format replacing TensorMap.

    This is a lightweight structure that contains just the essential information
    needed for training and evaluation, without the complex metadata overhead
    of TensorMap.

    Attributes:
        values: The actual prediction values
        system_indices: Which system each prediction belongs to
        atom_indices: Which atom each prediction belongs to (for per-atom outputs)
        per_atom: Whether this is a per-atom or per-system prediction
        components: Optional component dimension info (e.g., xyz for forces)
    """
    values: torch.Tensor
    system_indices: torch.Tensor
    atom_indices: Optional[torch.Tensor] = None
    per_atom: bool = False
    components: Optional[int] = None  # Number of component dimensions (1, 2, or 3)


def prediction_to_dict(pred: SimplePrediction) -> Dict[str, torch.Tensor]:
    """Convert SimplePrediction to plain dict."""
    result = {
        "values": pred.values,
        "system_indices": pred.system_indices,
        "per_atom": torch.tensor([pred.per_atom]),
    }
    if pred.atom_indices is not None:
        result["atom_indices"] = pred.atom_indices
    if pred.components is not None:
        result["components"] = torch.tensor([pred.components])
    return result


def dict_to_prediction(d: Dict[str, torch.Tensor]) -> SimplePrediction:
    """Convert plain dict to SimplePrediction."""
    return SimplePrediction(
        values=d["values"],
        system_indices=d["system_indices"],
        atom_indices=d.get("atom_indices"),
        per_atom=bool(d["per_atom"].item()),
        components=int(d["components"].item()) if "components" in d else None,
    )
