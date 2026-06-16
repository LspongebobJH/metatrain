from typing import Dict, List, Optional, Tuple
import os

import torch
from metatensor.torch import TensorMap
from metatomic.torch import System

from . import torch_jit_script_unless_coverage


def _zero_neighbor_list_distances(systems: List[System]) -> None:
    """
    P3 optimization (Finding A): Zero unused NL distance values before GPU transfer.

    PET never reads the stored neighbor-list distance vectors (verified in
    claude/analysis/verify_finding_a_nl_distances_unused.py) — it recomputes
    edge vectors from positions on GPU. Zeroing removes ~50% of float payload
    from PCIe with zero numerical impact.

    Set METATRAIN_ZERO_NL_DISTANCES=0 to disable this optimization.
    """
    for system in systems:
        for opts in system.known_neighbor_lists():
            nl = system.get_neighbor_list(opts)
            if nl.values.numel() > 0:
                nl.values[:] = 0.0


@torch_jit_script_unless_coverage
def _batch_to_impl(
    systems: List[System],
    targets: Dict[str, TensorMap],
    extra_data: Optional[Dict[str, TensorMap]],
    dtype: Optional[torch.dtype],
    device: Optional[torch.device],
) -> Tuple[List[System], Dict[str, TensorMap], Optional[Dict[str, TensorMap]]]:
    """TorchScript-compatible implementation of batch_to."""
    # non-blocking transfers can cause bugs in other cases
    non_blocking = (device.type == "cuda") if (device is not None) else False

    systems = [
        system.to(dtype=dtype, device=device, non_blocking=non_blocking)
        for system in systems
    ]
    targets = {
        key: value.to(dtype=dtype, device=device, non_blocking=non_blocking)
        for key, value in targets.items()
    }
    if extra_data is not None:
        new_dtypes: List[Optional[int]] = []
        for key in extra_data.keys():
            if key.endswith("_mask"):  # masks should always be boolean
                new_dtypes.append(torch.bool)
            else:
                new_dtypes.append(dtype)
        extra_data = {
            key: value.to(dtype=_dtype, device=device, non_blocking=non_blocking)
            for (key, value), _dtype in zip(extra_data.items(), new_dtypes, strict=True)
        }

    return systems, targets, extra_data


def batch_to(
    systems: List[System],
    targets: Dict[str, TensorMap],
    extra_data: Optional[Dict[str, TensorMap]] = None,
    dtype: Optional[torch.dtype] = None,
    device: Optional[torch.device] = None,
) -> Tuple[List[System], Dict[str, TensorMap], Optional[Dict[str, TensorMap]]]:
    """
    Changes the systems and targets to the specified floating point data type.

    :param systems: List of systems.
    :param targets: Dictionary of targets.
    :param extra_data: Optional dictionary of extra data.
    :param dtype: Desired floating point data type.
    :param device: Device to move the data to.

    :return: The systems, targets, and extra data with moved to the specified device
        and with the desired data type.
    """
    # P3 optimization: zero unused NL distance values before GPU transfer
    if os.getenv("METATRAIN_ZERO_NL_DISTANCES", "1") == "1":
        _zero_neighbor_list_distances(systems)

    return _batch_to_impl(systems, targets, extra_data, dtype, device)
