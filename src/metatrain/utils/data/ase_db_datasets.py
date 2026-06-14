from typing import Callable, Dict, List, Optional, Sequence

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


KEYS = Labels(["_"], torch.tensor([[0]]))
XYZ_COMPONENTS = [Labels(["xyz"], torch.arange(3).reshape(-1, 1))]
STRESS_COMPONENTS = [
    Labels(["xyz_1"], torch.arange(3).reshape(-1, 1)),
    Labels(["xyz_2"], torch.arange(3).reshape(-1, 1)),
]
ENERGY_PROPERTIES = Labels("energy", torch.tensor([[0]]))
FORCE_PROPERTIES = Labels("non_conservative_forces", torch.tensor([[0]]))
STRESS_PROPERTIES = Labels("non_conservative_stress", torch.tensor([[0]]))
RawAseDBSample = namedtuple("RawAseDBSample", ["index", "atoms"])


def is_ase_db_dataset(dataset: TorchDataset) -> bool:
    return isinstance(dataset, AseDBDatasetCustomized)


def is_non_conservative(target_keys: Sequence[str]) -> bool:
    """Decide the mode from the requested target keys.

    If ``non_conservative_forces`` or ``non_conservative_stress`` is requested the
    dataset is read in non-conservative (direct prediction) mode. Otherwise the
    forces/stress are read as energy gradients (conservative mode).

    :param target_keys: The names of the requested targets.
    :return: ``True`` for non-conservative mode, ``False`` for conservative mode.
    """
    return any(
        key in ("non_conservative_forces", "non_conservative_stress")
        for key in target_keys
    )


# --------------------------------------------------------------------------- #
# TensorMap builders shared by ``AseDBDatasetCustomized.__getitem__`` (single  #
# sample) and ``AseDBCollateFn`` (batched). Both call the same code so the     #
# conventions (signs, units, sample labels) are guaranteed to match.           #
#                                                                              #
# Conservative mode mirrors the canonical readers ``read_energy`` /            #
# ``_read_forces_ase`` / ``_read_virial_stress_ase``:                          #
#   * forces are stored as positions gradients of the energy, i.e. ``-F``      #
#   * stress is stored as a strain gradient scaled by the cell volume          #
#     (``stress * volume``); a virial is stored as ``-virial``                 #
# Non-conservative mode mirrors ``read_generic``: forces and stress are read   #
# verbatim as independent direct targets (raw ``+F`` and raw stress).          #
# --------------------------------------------------------------------------- #


def _energy_values(atoms_list: List) -> torch.Tensor:
    return torch.tensor(
        [[atoms.calc.results["energy"]] for atoms in atoms_list], dtype=torch.float64
    )


def _positions_gradient_block(atoms_list: List) -> TensorBlock:
    """Build the ``positions`` gradient block of the energy (``-forces``)."""
    force_arrays = [atoms.calc.results["forces"] for atoms in atoms_list]
    # We store forces as positions gradients which means we invert the sign.
    values = -torch.tensor(
        np.concatenate(force_arrays, axis=0), dtype=torch.float64
    ).reshape(-1, 3, 1)

    counts = torch.tensor([len(atoms) for atoms in atoms_list], dtype=torch.int64)
    n_systems = len(atoms_list)
    # The "sample" index refers to the row of the parent (energy) block, i.e. the
    # position of the structure in the batch, not its dataset index.
    sample_column = torch.repeat_interleave(torch.arange(n_systems), counts)
    offsets = torch.repeat_interleave(torch.cumsum(counts, dim=0) - counts, counts)
    atom_column = torch.arange(int(counts.sum())) - offsets
    samples = Labels(
        ["sample", "atom"],
        torch.stack([sample_column, atom_column], dim=1),
        assume_unique=True,
    )
    return TensorBlock(
        values=values,
        samples=samples,
        components=XYZ_COMPONENTS,
        properties=ENERGY_PROPERTIES,
    )


def _strain_gradient_block(
    indices: List[int], atoms_list: List, is_virial: bool
) -> TensorBlock:
    """Build the ``strain`` gradient block of the energy.

    For stress this is ``stress * volume``; for a virial this is ``-virial``.
    """
    tensors = []
    for idx, atoms in zip(indices, atoms_list, strict=True):
        if is_virial:
            values = torch.tensor(
                np.asarray(atoms.calc.results["virial"]), dtype=torch.float64
            ).reshape(3, 3)
            values = values * -1.0
        else:
            stress = atoms.get_stress(voigt=False)
            values = torch.tensor(stress, dtype=torch.float64).reshape(3, 3)
            if atoms.cell.volume == 0 and not torch.all(torch.isnan(values)).item():
                raise ValueError(
                    f"system {idx} has zero cell vectors. Stress can only "
                    "be used if cell is non zero."
                )
            values = values * atoms.cell.volume
        tensors.append(values)

    values = torch.stack(tensors, dim=0).reshape(-1, 3, 3, 1)
    # The "sample" index refers to the row of the parent (energy) block.
    samples = Labels(["sample"], torch.arange(len(atoms_list)).reshape(-1, 1))
    return TensorBlock(
        values=values,
        samples=samples,
        components=STRESS_COMPONENTS,
        properties=ENERGY_PROPERTIES,
    )


def build_energy_tensormap(
    indices: List[int],
    atoms_list: List,
    conservative: bool,
    want_forces: bool,
    want_stress: bool,
    want_virial: bool,
) -> TensorMap:
    """Build the ``energy`` TensorMap, optionally with gradient blocks."""
    values = _energy_values(atoms_list)
    samples = Labels(["system"], torch.tensor(indices).reshape(-1, 1))
    block = TensorBlock(
        values=values,
        samples=samples,
        components=[],
        properties=ENERGY_PROPERTIES,
    )
    if conservative:
        if want_forces:
            block.add_gradient("positions", _positions_gradient_block(atoms_list))
        if want_stress or want_virial:
            block.add_gradient(
                "strain",
                _strain_gradient_block(indices, atoms_list, is_virial=want_virial),
            )
    return TensorMap(keys=KEYS, blocks=[block])


def build_non_conservative_force_tensormap(
    indices: List[int], atoms_list: List
) -> TensorMap:
    """Build the ``non_conservative_forces`` direct target (raw ``+F``)."""
    force_arrays = [atoms.calc.results["forces"] for atoms in atoms_list]
    values = torch.tensor(
        np.concatenate(force_arrays, axis=0), dtype=torch.float64
    ).reshape(-1, 3, 1)

    counts = torch.tensor([len(atoms) for atoms in atoms_list], dtype=torch.int64)
    total_atoms = int(counts.sum())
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


def build_non_conservative_stress_tensormap(
    indices: List[int], atoms_list: List
) -> TensorMap:
    """Build the ``non_conservative_stress`` direct target (raw stress)."""
    stresses = []
    for idx, atoms in zip(indices, atoms_list, strict=True):
        stress = atoms.get_stress(voigt=False)
        values = torch.tensor(stress, dtype=torch.float64)
        if atoms.cell.volume == 0 and not torch.all(torch.isnan(values)).item():
            raise ValueError(
                f"system {idx} has zero cell vectors. Stress can only "
                "be used if cell is non zero."
            )
        stresses.append(stress)

    values = torch.tensor(np.stack(stresses), dtype=torch.float64).reshape(-1, 3, 3, 1)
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


def build_target_tensormaps(
    indices: List[int],
    atoms_list: List,
    target_keys: Sequence[str],
    want_forces: bool,
    want_stress: bool,
    want_virial: bool,
) -> Dict[str, TensorMap]:
    """Build all requested targets for a (possibly singleton) batch of structures.

    :param indices: Dataset indices of the structures.
    :param atoms_list: The corresponding ASE ``Atoms`` objects.
    :param target_keys: The names of the targets to build.
    :param want_forces: Whether to attach a positions gradient in conservative mode.
    :param want_stress: Whether to attach a stress strain gradient in conservative mode.
    :param want_virial: Whether to attach a virial strain gradient in conservative mode.
    :return: A mapping from target name to its TensorMap.
    """
    non_conservative = is_non_conservative(target_keys)
    data: Dict[str, TensorMap] = {
        "energy": build_energy_tensormap(
            indices,
            atoms_list,
            conservative=not non_conservative,
            want_forces=want_forces,
            want_stress=want_stress,
            want_virial=want_virial,
        )
    }
    if "non_conservative_forces" in target_keys:
        data["non_conservative_forces"] = build_non_conservative_force_tensormap(
            indices, atoms_list
        )
    if "non_conservative_stress" in target_keys:
        data["non_conservative_stress"] = build_non_conservative_stress_tensormap(
            indices, atoms_list
        )
    return data


def _gradient_flags(conf_targets) -> Dict[str, bool]:
    """Read the conservative-mode gradient flags from the energy target config."""
    conf_energy = conf_targets["energy"]
    return {
        "want_forces": bool(conf_energy.get("forces")),
        "want_stress": bool(conf_energy.get("stress")),
        "want_virial": bool(conf_energy.get("virial")),
    }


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
        conf_targets=None,
    ):
        self.target_keys = set(target_keys)
        self.callables = callables if callables is not None else []
        if batch_atom_bounds is None:
            batch_atom_bounds = [None, None]
        self.min_atoms_per_batch = batch_atom_bounds[0]
        self.max_atoms_per_batch = batch_atom_bounds[1]

        if conf_targets is not None:
            flags = _gradient_flags(conf_targets)
        else:
            flags = {"want_forces": False, "want_stress": False, "want_virial": False}
        self.want_forces = flags["want_forces"]
        self.want_stress = flags["want_stress"]
        self.want_virial = flags["want_virial"]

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
        data = build_target_tensormaps(
            indices,
            atoms_list,
            self.target_keys,
            want_forces=self.want_forces,
            want_stress=self.want_stress,
            want_virial=self.want_virial,
        )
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


class AseDBDatasetCustomized(AseDBDataset):

    def __init__(self, conf_targets, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.conf_targets = conf_targets
        conf_energy = conf_targets["energy"]

        self.non_conservative = is_non_conservative(list(conf_targets.keys()))
        flags = _gradient_flags(conf_targets)
        self.want_forces = flags["want_forces"]
        self.want_stress = flags["want_stress"]
        self.want_virial = flags["want_virial"]

        # Build the target metadata for the active mode.
        if self.non_conservative:
            target_info = {
                "energy": get_energy_target_info("energy", conf_energy),
            }
            if "non_conservative_forces" in conf_targets:
                target_info["non_conservative_forces"] = get_generic_target_info(
                    "non_conservative_forces", conf_targets["non_conservative_forces"]
                )
            if "non_conservative_stress" in conf_targets:
                target_info["non_conservative_stress"] = get_generic_target_info(
                    "non_conservative_stress", conf_targets["non_conservative_stress"]
                )
        else:
            target_info = {
                "energy": get_energy_target_info(
                    "energy",
                    conf_energy,
                    add_position_gradients=self.want_forces,
                    add_strain_gradients=self.want_stress or self.want_virial,
                ),
            }

        self.target_info = target_info
        self.target_keys = list(target_info.keys())
        self._Sample = namedtuple("Sample", ["system", *self.target_keys])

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
        """Return the sample at index ``idx`` as a namedtuple containing the
        structure and the target properties for the active mode.

        :param idx: The sample index.
        :return: A namedtuple with a ``system`` field and one field per active
            target (``energy`` and, in non-conservative mode, the requested
            ``non_conservative_*`` direct targets).
        """
        # Handle slicing
        if isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(len(self)))]

        # Get atoms object via derived class method
        atoms = self.get_atoms(idx)
        system = systems_to_torch(atoms, dtype=torch.float64)

        data = build_target_tensormaps(
            [idx],
            [atoms],
            self.target_keys,
            want_forces=self.want_forces,
            want_stress=self.want_stress,
            want_virial=self.want_virial,
        )

        return self._Sample(
            system=system, **{key: data[key] for key in self.target_keys}
        )
