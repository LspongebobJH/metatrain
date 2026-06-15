import numpy as np
import pytest
import torch

pytest.importorskip("ase")
pytest.importorskip("fairchem.core.datasets")

from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from metatensor.torch import equal
from metatensor_learn.data._namedtuple import namedtuple as _namedtuple
from omegaconf import OmegaConf

from metatrain.utils.data import CollateFn, unpack_batch  # noqa: E402
from metatrain.utils.data.ase_db_datasets import (  # noqa: E402
    AseDBCollateFn,
    AseDBDatasetCustomized,
    AseDBRawDataset,
    _gradient_flags,
    build_target_tensormaps,
    is_ase_db_dataset,
)
from metatrain.utils.data.target_info import (  # noqa: E402
    get_energy_target_info,
    get_generic_target_info,
)


TARGET_KEYS = ["energy", "non_conservative_forces", "non_conservative_stress"]


def _make_atoms(n_atoms, energy, force_offset, stress_scale):
    positions = np.stack(
        [
            np.arange(n_atoms, dtype=np.float64),
            np.zeros(n_atoms, dtype=np.float64),
            np.full(n_atoms, 0.5, dtype=np.float64),
        ],
        axis=1,
    )
    atoms = Atoms(
        "H" * n_atoms,
        positions=positions,
        cell=np.eye(3) * 10.0,
        pbc=True,
    )
    forces = np.arange(n_atoms * 3, dtype=np.float64).reshape(n_atoms, 3)
    forces += force_offset
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=energy,
        forces=forces,
        stress=np.array([stress_scale, 0.1, 0.2, 0.3, 0.4, 0.5]),
    )
    return atoms


def _make_dataset():
    atoms_list = [
        _make_atoms(2, energy=1.0, force_offset=0.0, stress_scale=0.0),
        _make_atoms(3, energy=2.0, force_offset=10.0, stress_scale=0.1),
        _make_atoms(4, energy=3.0, force_offset=20.0, stress_scale=0.2),
    ]
    dataset = object.__new__(AseDBDatasetCustomized)
    dataset.dbs = []
    dataset.num_samples = len(atoms_list)
    dataset._metadata = {"natoms": np.array([len(atoms) for atoms in atoms_list])}
    dataset.get_atoms = lambda idx: atoms_list[idx]
    # ``__init__`` is bypassed above, so set the attributes ``__getitem__`` needs.
    dataset.target_keys = list(TARGET_KEYS)
    dataset.want_forces = False
    dataset.want_stress = False
    dataset.want_virial = False
    dataset._Sample = _namedtuple("Sample", ["system", *TARGET_KEYS])
    return dataset, atoms_list


def _compare_systems(left, right):
    assert len(left) == len(right)
    for left_system, right_system in zip(left, right, strict=True):
        assert torch.equal(left_system.positions, right_system.positions)
        assert torch.equal(left_system.cell, right_system.cell)
        assert torch.equal(left_system.types, right_system.types)
        assert torch.equal(left_system.pbc, right_system.pbc)


def test_ase_db_raw_dataset_delegates_to_original_dataset():
    dataset, atoms_list = _make_dataset()
    raw_dataset = AseDBRawDataset(dataset)

    assert is_ase_db_dataset(dataset)
    assert len(raw_dataset) == len(dataset)
    np.testing.assert_array_equal(raw_dataset.get_all_atom_counts(), dataset._metadata["natoms"])

    for idx, atoms in enumerate(atoms_list):
        raw_sample = raw_dataset[idx]
        assert raw_sample.index == idx
        assert raw_sample.atoms is atoms
        assert raw_dataset.get_num_atoms(idx) == dataset.get_num_atoms(idx)

    assert [sample.index for sample in raw_dataset[1:]] == [1, 2]


def test_ase_db_collate_matches_original_dataset_and_collate_fn():
    dataset, _ = _make_dataset()
    raw_dataset = AseDBRawDataset(dataset)
    indices = [0, 2]

    original_batch = CollateFn(target_keys=TARGET_KEYS)([dataset[i] for i in indices])
    raw_batch = AseDBCollateFn(target_keys=TARGET_KEYS)(
        [raw_dataset[i] for i in indices]
    )

    original_systems, original_targets, original_extra = unpack_batch(original_batch)
    raw_systems, raw_targets, raw_extra = unpack_batch(raw_batch)

    assert original_extra == raw_extra == {}
    _compare_systems(original_systems, raw_systems)
    assert set(original_targets) == set(raw_targets) == set(TARGET_KEYS)
    for target_name in TARGET_KEYS:
        assert equal(original_targets[target_name], raw_targets[target_name])


def test_ase_db_collate_applies_batch_atom_bounds_like_collate_fn():
    dataset, _ = _make_dataset()
    raw_dataset = AseDBRawDataset(dataset)
    raw_batch = [raw_dataset[0], raw_dataset[1]]

    assert AseDBCollateFn(target_keys=TARGET_KEYS, batch_atom_bounds=[6, None])(
        raw_batch
    ) is None
    assert AseDBCollateFn(target_keys=TARGET_KEYS, batch_atom_bounds=[None, 4])(
        raw_batch
    ) is None
    assert AseDBCollateFn(target_keys=TARGET_KEYS, batch_atom_bounds=[5, 5])(
        raw_batch
    ) is not None


def _conf_targets_both():
    """Config requesting conservative (energy gradients) AND non-conservative targets."""
    return OmegaConf.create(
        {
            "energy": {
                "quantity": "energy",
                "unit": "eV",
                "per_atom": False,
                "num_subtargets": 1,
                "type": "scalar",
                "forces": {"read_from": "x", "key": "forces"},
                "stress": {"read_from": "x", "key": "stress"},
                "virial": False,
            },
            "non_conservative_forces": {
                "quantity": "force",
                "unit": "eV/A",
                "per_atom": True,
                "type": {"cartesian": {"rank": 1}},
                "num_subtargets": 1,
            },
            "non_conservative_stress": {
                "quantity": "pressure",
                "unit": "eV/A^3",
                "per_atom": False,
                "type": {"cartesian": {"rank": 2}},
                "num_subtargets": 1,
            },
        }
    )


def test_ase_db_supports_conservative_and_non_conservative_together():
    # Build target_info the way __init__ does, without touching the DB backend
    # (super().__init__ needs a real source, irrelevant to target_info construction).
    conf_targets = _conf_targets_both()

    flags = _gradient_flags(conf_targets)
    target_info = {
        "energy": get_energy_target_info(
            "energy",
            conf_targets["energy"],
            add_position_gradients=flags["want_forces"],
            add_strain_gradients=flags["want_stress"] or flags["want_virial"],
        ),
    }
    target_info["non_conservative_forces"] = get_generic_target_info(
        "non_conservative_forces", conf_targets["non_conservative_forces"]
    )
    target_info["non_conservative_stress"] = get_generic_target_info(
        "non_conservative_stress", conf_targets["non_conservative_stress"]
    )

    # Energy carries both conservative gradients ...
    assert set(target_info["energy"].gradients) == {"positions", "strain"}
    # ... and the non-conservative direct targets coexist as separate outputs.
    assert "non_conservative_forces" in target_info
    assert "non_conservative_stress" in target_info
    assert target_info["non_conservative_forces"].quantity == "force"
    assert target_info["non_conservative_stress"].quantity == "pressure"


def test_ase_db_builds_energy_gradients_and_direct_targets_in_one_sample():
    _, atoms_list = _make_dataset()
    indices = [0, 1, 2]

    data = build_target_tensormaps(
        indices,
        atoms_list,
        TARGET_KEYS,
        want_forces=True,
        want_stress=True,
        want_virial=False,
    )

    # Energy block now carries conservative gradient blocks ...
    energy_block = data["energy"].block()
    assert set(energy_block.gradients_list()) == {"positions", "strain"}
    # ... while the direct non-conservative targets are produced in the same call.
    assert "non_conservative_forces" in data
    assert "non_conservative_stress" in data
