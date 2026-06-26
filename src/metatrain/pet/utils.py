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
from typing import Any, Dict, List, Optional, Tuple, Union
from ase.units import GPa
from pathlib import Path
from glob import glob

def _dir_has_aselmdb(path: Union[str, Path]) -> bool:
    """Return ``True`` if ``path`` is a directory containing ``*.aselmdb`` files."""
    path = Path(path)
    return path.is_dir() and bool(glob(str(path / "*.aselmdb")))

def _resolve_aselmdb_src(
    read_from: object,
) -> Optional[Union[str, List[str]]]:
    """Resolve ``read_from`` to a fairchem ``src`` for an aselmdb dataset.

    Three forms are supported:

    * a single ``*.aselmdb`` file (returned verbatim);
    * a directory holding ``*.aselmdb`` files (returned verbatim);
    * a glob pattern (e.g. ``.../omat24/*/*``) expanding to one or more leaf
      directories that each hold ``*.aselmdb`` files. The matching directories
      are returned as a sorted list.

    Passing the leaf *directories* (rather than the individual ``.aselmdb``
    files) is deliberate: fairchem loads one ``metadata.npz`` per directory in
    the same ``sorted`` order it uses to assign global sample indices, so the
    per-structure ``natoms`` metadata stays aligned with the data. Globbing the
    files directly would make fairchem reload a parent's ``metadata.npz`` once
    per file and break that alignment.

    :param read_from: The ``read_from`` value from the dataset config.
    :return: The fairchem ``src`` (a path string or a list of directory paths),
        or ``None`` if ``read_from`` is not an aselmdb source.
    """
    if not isinstance(read_from, str):
        return None

    # Single aselmdb file.
    if read_from.endswith(".aselmdb"):
        return read_from

    # Single directory of aselmdb files.
    if _dir_has_aselmdb(read_from):
        return read_from

    # Glob pattern -> collect leaf directories that hold aselmdb files.
    if any(ch in read_from for ch in "*?["):
        dirs = sorted(m for m in glob(read_from) if _dir_has_aselmdb(m))
        if dirs:
            return dirs

    return None

output_shapes = {
    "energy": 1,
    "forces": 3,
    "stress": 9,
    "non_conservative_forces": 3,
    "non_conservative_stress": 9
}

def merge_dict(
    dict_src: Dict[str, Any],
    dict_dst: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Merge dict_src into dict_dst, requiring that keys in dict_src must be
    in dict_dst. If a key not in dict_dst is found, raise an error.
    """
    merged = {}
    for key in set(dict_src.keys()).union(dict_dst.keys()):
        if key not in dict_dst:
            raise KeyError(f"Key '{key}' not found in destination dict")
        if key not in dict_src:
            merged[key] = dict_dst[key]
        else:
            merged[key] = dict_src[key]
    return merged

def dict_to(
    dict_src: Dict[str, torch.Tensor],
    device,
    dtype = None
) -> Dict[str, Any]:
    dict_src = dict_src.copy()
    for key, val in dict_src.items():
        val = val.to(device)
        if dtype is not None:
            val = val.to(dtype = dtype)
        dict_src[key] = val
    return dict_src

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


class Scaler:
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
    
def is_main_process() -> bool:
    """Check if this is the main process in distributed training."""
    if not torch.distributed.is_available():
        return True
    if not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0