from typing import Callable, Dict, List, Optional

import numpy as np
import torch

from fairchem.core.datasets import AseDBDataset
from metatensor.torch import Labels, TensorBlock, TensorMap, make_contiguous, save_buffer
from metatensor_learn.data._namedtuple import namedtuple
from metatomic.torch import save_buffer as save_system_buffer
from metatomic.torch import systems_to_torch
from torch.utils.data import Dataset as TorchDataset

from metatrain.utils.data.dataset import _make_system_contiguous
from metatrain.utils.data.target_info import (
    get_energy_target_info,
    get_generic_target_info,
)


Sample = namedtuple("Sample", [
    "system", "energy", "non_conservative_force", "non_conservative_stress"
])
KEYS = Labels(["_"], torch.tensor([[0]]))
XYZ_COMPONENTS = [Labels(["xyz"], torch.arange(3).reshape(-1, 1))]
STRESS_COMPONENTS = [
    Labels(["xyz_1"], torch.arange(3).reshape(-1, 1)),
    Labels(["xyz_2"], torch.arange(3).reshape(-1, 1)),
]
ENERGY_PROPERTIES = Labels("energy", torch.tensor([[0]]))
FORCE_PROPERTIES = Labels("non_conservative_force", torch.tensor([[0]]))
STRESS_PROPERTIES = Labels("non_conservative_stress", torch.tensor([[0]]))
RawAseDBSample = namedtuple("RawAseDBSample", ["index", "atoms"])


def is_ase_db_dataset(dataset: TorchDataset) -> bool:
    return isinstance(dataset, AseDBDatasetCustomized)


class AseDBRawDataset(TorchDataset):
    def __init__(self, dataset: TorchDataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int):
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]

        return RawAseDBSample(index=idx, atoms=self.dataset.get_atoms(idx))

    def get_num_atoms(self, i: int) -> int:
        return self.dataset.get_num_atoms(i)

    def get_all_atom_counts(self) -> np.ndarray:
        return self.dataset.get_all_atom_counts()


class AseDBCollateFn:
    def __init__(
        self,
        target_keys: List[str],
        callables: Optional[List[Callable]] = None,
        batch_atom_bounds: Optional[List[Optional[int]]] = None,
    ):
        self.target_keys = set(target_keys)
        self.callables = callables if callables is not None else []
        if batch_atom_bounds is None:
            batch_atom_bounds = [None, None]
        self.min_atoms_per_batch = batch_atom_bounds[0]
        self.max_atoms_per_batch = batch_atom_bounds[1]

    def __call__(self, batch):
        atoms_list = [sample.atoms for sample in batch]
        indices = [sample.index for sample in batch]
        total_atoms = sum(len(atoms) for atoms in atoms_list)

        if (
            self.min_atoms_per_batch is not None
            and total_atoms < self.min_atoms_per_batch
        ):
            return None
        if (
            self.max_atoms_per_batch is not None
            and total_atoms > self.max_atoms_per_batch
        ):
            return None

        systems = systems_to_torch(atoms_list, dtype=torch.float64)
        data = {
            "energy": self._energy(indices, atoms_list),
            "non_conservative_force": self._forces(indices, atoms_list, total_atoms),
            "non_conservative_stress": self._stress(indices, atoms_list),
        }
        targets = {key: value for key, value in data.items() if key in self.target_keys}
        extra: Dict[str, TensorMap] = {
            key: value for key, value in data.items() if key not in self.target_keys
        }

        for transform in self.callables:
            systems, targets, extra = transform(systems, targets, extra)

        target_names = list(targets.keys())
        extra_names = list(extra.keys())
        system_buffers = [
            save_system_buffer(_make_system_contiguous(system)) for system in systems
        ]
        target_buffers = [
            save_buffer(make_contiguous(targets[name])) for name in target_names
        ]
        extra_buffers = [
            save_buffer(make_contiguous(extra[name])) for name in extra_names
        ]
        system_sizes = [len(buffer) for buffer in system_buffers]
        target_sizes = [len(buffer) for buffer in target_buffers]
        extra_sizes = [len(buffer) for buffer in extra_buffers]
        blob = torch.concatenate(system_buffers + target_buffers + extra_buffers)
        return blob, system_sizes, target_names, target_sizes, extra_names, extra_sizes

    def _energy(self, indices: List[int], atoms_list: List) -> TensorMap:
        values = torch.tensor(
            [[atoms.calc.results["energy"]] for atoms in atoms_list], dtype=torch.float64
        )
        samples = Labels(["system"], torch.tensor(indices).reshape(-1, 1))
        return TensorMap(
            keys=KEYS,
            blocks=[
                TensorBlock(
                    values=values,
                    samples=samples,
                    components=[],
                    properties=ENERGY_PROPERTIES,
                )
            ],
        )

    def _forces(
        self, indices: List[int], atoms_list: List, total_atoms: int
    ) -> TensorMap:
        force_arrays = [atoms.calc.results["forces"] for atoms in atoms_list]
        values = -torch.tensor(np.concatenate(force_arrays, axis=0), dtype=torch.float64)
        values = values.reshape(-1, 3, 1)
        counts = torch.tensor([len(atoms) for atoms in atoms_list], dtype=torch.int64)
        system_column = torch.repeat_interleave(torch.tensor(indices), counts)
        offsets = torch.repeat_interleave(torch.cumsum(counts, dim=0) - counts, counts)
        atom_column = torch.arange(total_atoms) - offsets
        samples = Labels(
            ["system", "atom"],
            torch.stack([system_column, atom_column], dim=1),
            assume_unique=True,
        )
        return TensorMap(
            keys=KEYS,
            blocks=[
                TensorBlock(
                    values=values,
                    samples=samples,
                    components=XYZ_COMPONENTS,
                    properties=FORCE_PROPERTIES,
                )
            ],
        )

    def _stress(self, indices: List[int], atoms_list: List) -> TensorMap:
        stresses = []
        volumes = []
        for idx, atoms in zip(indices, atoms_list, strict=True):
            stress = atoms.get_stress(voigt=False)
            values = torch.tensor(stress, dtype=torch.float64)
            if atoms.cell.volume == 0 and not torch.all(torch.isnan(values)).item():
                raise ValueError(
                    f"system {idx} has zero cell vectors. Stress can only "
                    "be used if cell is non zero."
                )
            stresses.append(stress)
            volumes.append(atoms.cell.volume)

        values = torch.tensor(np.stack(stresses), dtype=torch.float64).reshape(
            -1, 3, 3, 1
        )
        values *= torch.tensor(volumes, dtype=torch.float64).reshape(-1, 1, 1, 1)
        samples = Labels(["sample"], torch.tensor(indices).reshape(-1, 1))
        return TensorMap(
            keys=KEYS,
            blocks=[
                TensorBlock(
                    values=values,
                    samples=samples,
                    components=STRESS_COMPONENTS,
                    properties=STRESS_PROPERTIES,
                )
            ],
        )


class AseDBDatasetCustomized(AseDBDataset):

    def __init__(self, conf_targets, *args, **kwargs):
        super().__init__(*args, **kwargs)
        conf_energy = conf_targets.energy
        conf_forces = conf_targets.non_conservative_force
        conf_stress = conf_targets.non_conservative_stress

        self.conf_energy = get_energy_target_info('energy', conf_energy)
        self.conf_forces = get_generic_target_info('non_conservative_force', conf_forces)
        self.conf_stress = get_generic_target_info('non_conservative_stress', conf_stress)


    def get_num_atoms(self, i: int) -> int:
        """Return the number of atoms in structure ``i`` without loading the full
        sample.

        :param i: The structure index.
        :return: The number of atoms in structure ``i``.
        """
        return self._metadata['natoms'][i]

    def get_all_atom_counts(self) -> np.ndarray:
        """Return atom counts for all structures as a numpy int64 array.

        Much faster than calling ``get_num_atoms`` in a loop for large datasets.

        :return: Array of atom counts, one per structure.
        """
        return self._metadata['natoms']
    
    def __getitem__(self, idx: int):
        """Return the sample at index ``i`` as a dictionary containing the
        structure and target properties.

        :param i: The sample index.
        :return: A dictionary with keys "structure" and "targets", where
            "structure" is an ASE Atoms object and "targets" is a dictionary
            of target properties for the sample.
        """
        # Handle slicing
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]

        # Get atoms object via derived class method
        atoms = self.get_atoms(idx)
        system = systems_to_torch(atoms, dtype=torch.float64)

        # adapt data structure

        ## energy
        values = torch.tensor([[atoms.calc.results['energy']]], dtype=torch.float64)
        samples = Labels(["system"], torch.tensor([[idx]]))
        block = TensorBlock(
            values=values,
            samples=samples,
            components=[],
            properties=ENERGY_PROPERTIES,
        )
        energy = TensorMap(
            keys=KEYS,
            blocks=[block],
        )

        ## forces

        ### We store forces as positions gradients which means we invert the sign
        values = -torch.tensor(atoms.calc.results['forces'], dtype=torch.float64)
        values = values.reshape(-1, 3, 1)
        sample_values = torch.empty((len(values), 2), dtype=torch.int64)
        sample_values[:, 0] = idx
        sample_values[:, 1] = torch.arange(len(values))
        samples = Labels(
            ["system", "atom"],
            sample_values,
            assume_unique=True,
        )
        block = TensorBlock(
            values=values,
            samples=samples,
            components=XYZ_COMPONENTS,
            properties=FORCE_PROPERTIES,
        )
        forces = TensorMap(
            keys=KEYS,
            blocks=[block]
        )

        ## stress
        samples = Labels(
            ["sample"],
            torch.tensor([[idx]])
        )
        stress = atoms.get_stress(voigt=False)
        values = torch.tensor(stress, dtype=torch.float64)
        values = values.reshape(-1, 3, 3, 1)
        if atoms.cell.volume == 0 and not torch.all(torch.isnan(values)).item():
            raise ValueError(
                f"system {idx} has zero cell vectors. Stress can only "
                "be used if cell is non zero."
            )
        values *= atoms.cell.volume
        block = TensorBlock(
            values=values,
            samples=samples,
            components=STRESS_COMPONENTS,
            properties=STRESS_PROPERTIES,
        )
        stress = TensorMap(
            keys=KEYS,
            blocks=[block]
        )

        ## organize all data
        sample = Sample(
            system=system,
            energy=energy,
            non_conservative_force=forces,
            non_conservative_stress=stress,
        )

        
        return sample
    