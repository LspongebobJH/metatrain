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
from .utils import _resolve_aselmdb_src
from torch_geometric.data import Data
import numpy as np
import vesin

def extract_targets_from_atoms(
    atoms: Atoms,
) -> Dict[str, torch.Tensor]:
    """
    Extract training targets from ASE Atoms calculator results.

    Args:
        atoms: ASE Atoms object with attached calculator

    Returns:
        Dictionary of target tensors

    Notes:
        - Forces are stored as POSITIVE values (physical convention)
        - TensorMap stored forces as NEGATIVE gradients
        - This is the CORRECT physical representation
    """

    results = atoms.calc.results
    energy = results["energy"]

    # Forces (POSITIVE, physical convention)
    forces = results["forces"]

    # Stress (full 3x3 tensor)
    
    stress = results["stress"]
    # ASE stores stress as [xx, yy, zz, yz, xz, xy] (Voigt notation)
    # Convert to full 3x3 tensor
    if len(stress) == 6:
        stress_3x3 = np.zeros((3, 3))
        stress_3x3[0, 0] = stress[0]  # xx
        stress_3x3[1, 1] = stress[1]  # yy
        stress_3x3[2, 2] = stress[2]  # zz
        stress_3x3[1, 2] = stress_3x3[2, 1] = stress[3]  # yz
        stress_3x3[0, 2] = stress_3x3[2, 0] = stress[4]  # xz
        stress_3x3[0, 1] = stress_3x3[1, 0] = stress[5]  # xy
        stress = stress_3x3
    else:
        stress = np.array(stress).reshape(3, 3)

    return energy, forces, stress

def val_to_grads(forces, stress, cell):
    force_grads = -forces
    v = np.abs(np.linalg.det(cell))
    stress_grads = v * stress

    return force_grads, stress_grads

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
        cutoff: float,
        *args,
        **kwargs,
    ):
        self.cutoff = cutoff
        kwargs = kwargs.copy()
        kwargs['config']['src'] = _resolve_aselmdb_src(kwargs['config']['src'])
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
        i, j, S, D = vesin.ase_neighbor_list("ijSD", atoms, self.cutoff)
        energy, forces, stress = extract_targets_from_atoms(atoms)
        force_grads, stress_grads = val_to_grads(forces, stress, atoms.cell.array)
        dtype = torch.get_default_dtype()
        data = Data(
            pos=torch.as_tensor(atoms.positions, dtype=dtype),
            types=torch.as_tensor(atoms.numbers-1, dtype=torch.int32), # jiahang (NOTE): -1 since types start from 1. it's easier if start from 0.
            cell=torch.as_tensor(np.expand_dims(atoms.cell.array, 0), dtype=dtype),
            pbc=torch.as_tensor(np.expand_dims(atoms.pbc, 0), dtype=torch.bool),
            edge_index=torch.as_tensor(np.stack([i, j]), dtype=torch.int32),
            cell_shifts=torch.as_tensor(S, dtype=dtype),
            dist=torch.as_tensor(D, dtype=dtype),
            num_nodes_=torch.tensor([len(atoms)], dtype=torch.int32),
            num_edges_=torch.tensor([len(i)], dtype=torch.int32),
            edge_batch=torch.zeros((len(i)), dtype=torch.int32),

            energy=torch.as_tensor([energy], dtype=dtype),
            forces=torch.as_tensor(forces, dtype=dtype),
            stress=torch.as_tensor(np.expand_dims(stress, 0), dtype=dtype),

            force_grads=torch.as_tensor(force_grads, dtype=dtype),
            stress_grads=torch.as_tensor(np.expand_dims(stress_grads, 0), dtype=dtype),
        )
        data.num_nodes = len(atoms)

        return data
    

