"""
Simplified ASE DB dataloader for PET model.

This replaces the metatensor.TensorMap-based dataloader with a simple
dict-based dataloader that works directly with PyTorch tensors.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import torch
from fairchem.core.datasets import AseDBDataset
from ase import Atoms
from ase.db import connect

from .minimal_utils import DatasetInfo, TargetInfo


class System:
    """Simple wrapper for atomic system data."""

    def __init__(
        self,
        positions: torch.Tensor,
        types: torch.Tensor,
        cell: torch.Tensor,
        pbc: torch.Tensor,
    ):
        self.positions = positions
        self.types = types
        self.cell = cell
        self.pbc = pbc

    def to(self, device):
        return System(
            self.positions.to(device),
            self.types.to(device),
            self.cell.to(device),
            self.pbc.to(device),
        )


def atoms_to_simple_system(atoms: Atoms) -> System:
    """Convert ASE Atoms to System."""
    positions = torch.tensor(atoms.positions, dtype=torch.float64)
    types = torch.tensor(atoms.numbers, dtype=torch.int32)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float64)
    pbc = torch.tensor(atoms.pbc, dtype=torch.bool)

    return System(positions, types, cell, pbc)


def extract_targets_from_atoms(
    atoms: Atoms,
) -> Dict[str, torch.Tensor]:
    """
    Extract training targets from ASE Atoms calculator results.

    Args:
        atoms: ASE Atoms object with attached calculator
        target_config: Dictionary mapping target names to TargetInfo

    Returns:
        Dictionary of target tensors

    Notes:
        - Forces are stored as POSITIVE values (physical convention)
        - TensorMap stored forces as NEGATIVE gradients
        - This is the CORRECT physical representation
    """
    targets = {}

    if atoms.calc is None:
        return targets

    results = atoms.calc.results

    # Energy
    if "energy" in results:
        energy = results["energy"]
        targets["energy"] = torch.tensor([energy], dtype=torch.float64)

    # Forces (POSITIVE, physical convention)
    if "forces" in results:
        forces = results["forces"]
        targets["forces"] = torch.tensor(forces, dtype=torch.float64)

    # Stress (full 3x3 tensor)
    if "stress" in results:
        stress = results["stress"]
        # ASE stores stress as [xx, yy, zz, yz, xz, xy] (Voigt notation)
        # Convert to full 3x3 tensor
        if len(stress) == 6:
            stress_3x3 = torch.zeros(3, 3, dtype=torch.float64)
            stress_3x3[0, 0] = stress[0]  # xx
            stress_3x3[1, 1] = stress[1]  # yy
            stress_3x3[2, 2] = stress[2]  # zz
            stress_3x3[1, 2] = stress_3x3[2, 1] = stress[3]  # yz
            stress_3x3[0, 2] = stress_3x3[2, 0] = stress[4]  # xz
            stress_3x3[0, 1] = stress_3x3[1, 0] = stress[5]  # xy
            targets["stress"] = stress_3x3
        else:
            targets["stress"] = torch.tensor(stress, dtype=torch.float64).reshape(3, 3)

    return targets


class AseDBDatasetCustomized(AseDBDataset):
    """
    Simplified ASE DB dataset that returns dicts instead of TensorMaps.

    This is a drop-in replacement for AseDBDatasetCustomizedCustomized that:
    - Returns System instead of metatomic.System
    - Returns dict of tensors instead of TensorMap targets
    - Preserves all necessary functionality for PET training
    """

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single structure and its targets.

        Returns:
            Dictionary with keys:
                - "system": System object
                - "targets": Dict[str, torch.Tensor] of training targets
        """
        atoms = self.get_atoms(idx)

        # Convert to System
        system = atoms_to_simple_system(atoms)

        # Extract targets
        targets = extract_targets_from_atoms(atoms)

        return {
            "system": system,
            "targets": targets,
        }


def simple_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for AseDBDatasetCustomized.

    Concatenates multiple samples into a batched format.

    Args:
        batch: List of samples from __getitem__

    Returns:
        Dictionary with batched tensors:
            - "systems": List[System] (not concatenated yet)
            - "targets": Dict[str, torch.Tensor] (concatenated appropriately)
            - "metadata": Dict with batch information
    """
    systems = [sample["system"] for sample in batch]

    # Collect all target names
    target_names = set()
    for sample in batch:
        target_names.update(sample["targets"].keys())

    # Batch targets
    batched_targets = {}

    for target_name in target_names:
        target_list = [sample["targets"][target_name] for sample in batch
                       if target_name in sample["targets"]]

        if not target_list:
            continue

        if target_name == "energy":
            # Stack energies: [batch_size]
            batched_targets["energy"] = torch.cat(target_list)

        elif target_name == "forces":
            # Concatenate forces: [total_atoms, 3]
            batched_targets["forces"] = torch.cat(target_list, dim=0)

        elif target_name == "stress":
            # Stack stress: [batch_size, 3, 3]
            batched_targets["stress"] = torch.stack(target_list, dim=0)


    metadata = {
        "batch_size": len(batch),
    }

    return {
        "systems": systems,
        "targets": batched_targets,
        "metadata": metadata,
    }
