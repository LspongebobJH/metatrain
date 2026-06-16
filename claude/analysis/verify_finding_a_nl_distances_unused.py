"""
P3 correctness gate for Finding A (claude/reports/ACCELERATION.md).

Hypothesis: the PET model never reads the float64 neighbor-list distance
*values* (`TensorBlock.values`, shape (n_edges, 3, 1)). It only reads the
integer samples table (first_atom/second_atom/cell_shift_*) and recomputes the
edge vectors from `system.positions` in structures.py:195. If that is true, we
can stop transferring the distance block over PCIe with zero numerical impact.

This script CORRUPTS the stored distance values (replaces them with garbage /
NaN / zeros) and checks that PET energy AND forces are bit-for-bit (or within
tight tolerance) unchanged. It runs on CPU — this is a correctness question,
not a performance one.

If energy/forces are invariant to the corruption => the stored distances are
vestigial for PET and Finding A's fix is safe.

Run:
    /mnt/shared-storage-user/lijiahang/miniconda3/envs/pet/bin/python \
        claude/analysis/verify_finding_a_nl_distances_unused.py
"""

import copy

import ase.build
import torch
from metatomic.torch import ModelOutput

from metatrain.pet import PET
from metatrain.pet.tests import MODEL_HYPERS
from metatrain.utils.data import DatasetInfo
from metatrain.utils.data.target_info import get_energy_target_info
from metatrain.utils.neighbor_lists import get_system_with_neighbor_lists
from metatrain.utils.data.system_to_ase import system_to_ase  # noqa: F401
from metatomic.torch import systems_to_torch


torch.manual_seed(0)


def build_model():
    dataset_info = DatasetInfo(
        length_unit="Angstrom",
        atomic_types=[1, 6, 7, 8],
        targets={
            "energy": get_energy_target_info(
                "energy", {"quantity": "energy", "unit": "eV"}
            )
        },
    )
    model = PET(MODEL_HYPERS, dataset_info)
    model = model.to(torch.float64)
    model.eval()
    return model


def make_system(model):
    # a small periodic-ish molecule with real neighbors
    atoms = ase.build.molecule("CH3CH2OH")
    atoms.cell = [8.0, 8.0, 8.0]
    atoms.pbc = True
    system = systems_to_torch(atoms, dtype=torch.float64)
    system = get_system_with_neighbor_lists(
        system, model.requested_neighbor_lists()
    )
    return system


def energy_and_forces(model, system):
    # fresh positions leaf so we can differentiate
    system = system  # already built
    positions = system.positions.detach().clone().requires_grad_(True)
    # rebuild a system that shares this leaf tensor for autograd
    from metatomic.torch import System

    sys2 = System(
        types=system.types,
        positions=positions,
        cell=system.cell,
        pbc=system.pbc,
    )
    # copy neighbor lists across (re-registering autograd against new positions)
    from metatomic.torch import register_autograd_neighbors

    for opts in system.known_neighbor_lists():
        nl = system.get_neighbor_list(opts)
        register_autograd_neighbors(sys2, nl, check_consistency=False)
        sys2.add_neighbor_list(opts, nl)

    outputs = {"energy": ModelOutput(per_atom=False)}
    out = model([sys2], outputs)
    energy = out["energy"].block().values.squeeze()
    (forces,) = torch.autograd.grad(energy.sum(), positions, create_graph=False)
    return energy.detach().clone(), forces.detach().clone()


def corrupt_distances(system, mode):
    """Return a copy of `system` whose NL distance VALUES are corrupted but
    whose samples (integer index table) are untouched."""
    from metatomic.torch import System, register_autograd_neighbors

    sys2 = System(
        types=system.types.clone(),
        positions=system.positions.clone(),
        cell=system.cell.clone(),
        pbc=system.pbc.clone(),
    )
    for opts in system.known_neighbor_lists():
        nl = system.get_neighbor_list(opts)
        new_vals = nl.values.clone()
        if mode == "zeros":
            new_vals = torch.zeros_like(new_vals)
        elif mode == "randn":
            new_vals = torch.randn_like(new_vals) * 1000.0
        elif mode == "nan":
            new_vals = torch.full_like(new_vals, float("nan"))
        else:
            raise ValueError(mode)
        from metatensor.torch import TensorBlock

        corrupted = TensorBlock(
            values=new_vals,
            samples=nl.samples,
            components=nl.components,
            properties=nl.properties,
        )
        register_autograd_neighbors(sys2, corrupted, check_consistency=False)
        sys2.add_neighbor_list(opts, corrupted)
    return sys2


def main():
    model = build_model()
    base_system = make_system(model)
    n_edges = base_system.get_neighbor_list(
        model.requested_neighbor_lists()[0]
    ).values.shape[0]
    print(f"system: {len(base_system)} atoms, {n_edges} edges in NL")

    e_ref, f_ref = energy_and_forces(model, base_system)
    print(f"reference energy = {e_ref.item():.12f}")
    print(f"reference |forces| max = {f_ref.abs().max().item():.6e}")

    all_ok = True
    for mode in ["zeros", "randn", "nan"]:
        corrupted = corrupt_distances(base_system, mode)
        e, f = energy_and_forces(model, corrupted)
        de = (e - e_ref).abs().item()
        # NaN-in-distances test: forces must still be finite if D is unused
        f_finite = torch.isfinite(f).all().item()
        if mode == "nan":
            df = (f - f_ref).abs().max().item() if f_finite else float("nan")
            ok = (de == 0.0 or de < 1e-10) and f_finite and (df < 1e-8)
        else:
            df = (f - f_ref).abs().max().item()
            ok = de < 1e-10 and df < 1e-8
        all_ok = all_ok and ok
        print(
            f"  corrupt={mode:5s}  d|energy|={de:.3e}  "
            f"d|forces|max={df:.3e}  forces_finite={f_finite}  -> "
            f"{'PASS (D unused)' if ok else 'FAIL (D is read!)'}"
        )

    print()
    if all_ok:
        print(
            "RESULT: PET energy and forces are invariant to the NL distance "
            "VALUES. The stored float64 distance block is vestigial for PET; "
            "Finding A's fix (stop transferring it) is numerically safe."
        )
    else:
        print(
            "RESULT: PET DOES depend on the stored NL distance values. "
            "Finding A must NOT strip them blindly."
        )


if __name__ == "__main__":
    main()
