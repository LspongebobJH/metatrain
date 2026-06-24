"""
Simplified ASE DB dataloader for PET model.

This replaces the metatensor.TensorMap-based dataloader with a simple
dict-based dataloader that works directly with PyTorch tensors.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import torch
from torch.utils.data import Dataset
from ase import Atoms
from ase.db import connect

from .minimal_utils import DatasetInfo, TargetInfo


class SimpleSystem:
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
        return SimpleSystem(
            self.positions.to(device),
            self.types.to(device),
            self.cell.to(device),
            self.pbc.to(device),
        )


def atoms_to_simple_system(atoms: Atoms) -> SimpleSystem:
    """Convert ASE Atoms to SimpleSystem."""
    positions = torch.tensor(atoms.positions, dtype=torch.float64)
    types = torch.tensor(atoms.numbers, dtype=torch.int32)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float64)
    pbc = torch.tensor(atoms.pbc, dtype=torch.bool)

    return SimpleSystem(positions, types, cell, pbc)


def extract_targets_from_atoms(
    atoms: Atoms,
    target_config: Dict[str, TargetInfo],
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
    if "energy" in target_config and "energy" in results:
        energy = results["energy"]
        targets["energy"] = torch.tensor([energy], dtype=torch.float64)

    # Forces (POSITIVE, physical convention)
    if "forces" in target_config and "forces" in results:
        forces = results["forces"]
        targets["forces"] = torch.tensor(forces, dtype=torch.float64)

    # Stress (full 3x3 tensor)
    if "stress" in target_config and "stress" in results:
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


class SimpleAseDBDataset(Dataset):
    """
    Simplified ASE DB dataset that returns dicts instead of TensorMaps.

    This is a drop-in replacement for AseDBDatasetCustomized that:
    - Returns SimpleSystem instead of metatomic.System
    - Returns dict of tensors instead of TensorMap targets
    - Preserves all necessary functionality for PET training
    """

    def __init__(
        self,
        db_path: Union[str, Path],
        target_config: Dict[str, TargetInfo],
        subset: Optional[List[int]] = None,
    ):
        self.db_path = Path(db_path)
        self.target_config = target_config
        self.subset = subset

        # Open database
        self.db = connect(str(self.db_path))

        # Determine length
        if subset is not None:
            self._length = len(subset)
        else:
            self._length = self.db.count()

    def __len__(self) -> int:
        return self._length

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single structure and its targets.

        Returns:
            Dictionary with keys:
                - "system": SimpleSystem object
                - "targets": Dict[str, torch.Tensor] of training targets
                - "metadata": Dict with structure information
        """
        # Map subset index to database index
        if self.subset is not None:
            db_idx = self.subset[idx]
        else:
            db_idx = idx + 1  # ASE DB is 1-indexed

        # Load atoms
        row = self.db.get(db_idx)
        atoms = row.toatoms()

        # Convert to SimpleSystem
        system = atoms_to_simple_system(atoms)

        # Extract targets
        targets = extract_targets_from_atoms(atoms, self.target_config)

        # Metadata
        metadata = {
            "structure_index": db_idx,
            "n_atoms": len(atoms),
        }

        return {
            "system": system,
            "targets": targets,
            "metadata": metadata,
        }


def simple_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for SimpleAseDBDataset.

    Concatenates multiple samples into a batched format.

    Args:
        batch: List of samples from __getitem__

    Returns:
        Dictionary with batched tensors:
            - "systems": List[SimpleSystem] (not concatenated yet)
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

    # Build metadata
    n_atoms_per_system = torch.tensor(
        [sample["metadata"]["n_atoms"] for sample in batch],
        dtype=torch.long
    )

    # Atom-to-system mapping
    atom_to_system = torch.repeat_interleave(
        torch.arange(len(batch), dtype=torch.long),
        n_atoms_per_system
    )

    metadata = {
        "n_atoms_per_system": n_atoms_per_system,
        "atom_to_system": atom_to_system,
        "batch_size": len(batch),
    }

    return {
        "systems": systems,
        "targets": batched_targets,
        "metadata": metadata,
    }
