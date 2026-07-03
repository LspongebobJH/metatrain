# rotational_augmenter.apply_random_augmentations,
# get_system_with_neighbor_lists_transform(requested_neighbor_lists),
# get_remove_additive_transform(additive_models, train_targets),
# get_remove_scale_transform(scaler),


import random
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch_geometric.data import Batch
from torch_scatter import scatter
import os

DEBUG = os.environ.get("DEBUG", False)

rng = np.random.default_rng(seed=42)

def apply_augmentations(
    batch: Batch,
) -> Batch:
    """
    Applies augmentations to a number of ``System`` objects, their targets, and
    optionally extra data. The augmentations are defined by a list of rotations
    and a list of inversions.

    :param systems: A list of :py:class:`System` objects to be augmented.
    :param targets: A dictionary mapping target names to their corresponding
        :py:class:`TensorMap` objects. These are the targets to be augmented.
    :param rotations: A list of :class:`scipy.spatial.transform.Rotation` objects
        representing the rotations to be applied to each system.
    :param inversions: A list of integers (1 or -1) representing the
        inversion factors to be applied to each system.
    :param extra_data: An optional dictionary mapping extra data names to their
        corresponding :class:`TensorMap` objects. This extra data will also be
        augmented if provided.

    :return: A tuple containing the augmented systems and targets.
    """

    

    if DEBUG:
        transform = torch.tensor([[[-0.2544, -0.7801, -0.5716],
            [ 0.2967,  0.4996, -0.8139],
            [ 0.9205, -0.3767,  0.1043]],

            [[-0.3906, -0.9187, -0.0578],
            [-0.8900,  0.3608,  0.2789],
            [ 0.2354, -0.1604,  0.9586]],

            [[ 0.4253,  0.6359,  0.6440],
            [-0.6631, -0.2654,  0.6999],
            [-0.6160,  0.7247, -0.3088]],

            [[-0.3345,  0.4267, -0.8403],
            [-0.2933,  0.8002,  0.5231],
            [ 0.8956,  0.4214, -0.1425]]], dtype=torch.get_default_dtype())
    else:
        rotations = Rotation.random(num=len(batch), rng=rng)
        inversions = [rng.choice([1, -1]) for _ in range(len(batch))]

        transform = torch.stack([
            torch.tensor(r.as_matrix() * i)
            for r, i in zip(rotations, inversions, strict=True)
        ])


    pos = batch.pos
    cell = batch.cell
    forces, stress = batch.forces, batch.stress
    force_grads, stress_grads = batch.force_grads, batch.stress_grads

    T = transform[batch.batch]
    pos = torch.einsum(
        "nij,nj->ni", T, pos
    )
    cell = torch.matmul(cell, transform.transpose(-1, -2))
    forces = torch.einsum(
        "nij,nj->ni", T, forces
    )
    force_grads = torch.einsum(
        "nij,nj->ni", T, force_grads
    )

    # metatrain stress (strain_gradients) = our stress * V
    stress = transform @ stress @ transform.transpose(-2, -1)
    stress_grads = transform @ stress_grads @ transform.transpose(-2, -1)

    batch.pos = pos
    batch.cell = cell
    batch.forces, batch.stress = forces, stress
    batch.force_grads, batch.stress_grads = force_grads, stress_grads

    return batch

def remove_additive_energy(
    energy: torch.Tensor,
    species: torch.Tensor,
    system_indices: torch.Tensor,
    atomic_baseline: np.ndarray
):
    baseline = scatter(atomic_baseline[species], system_indices)
    energy -= baseline

    return energy

def remove_scale_energy(
    energy: torch.Tensor,
    scale: torch.Tensor,
):
    energy /= scale
    return energy

def remove_scale_force_grads(
    force_grads: torch.Tensor,
    scale: torch.Tensor,
):
    force_grads /= scale
    return force_grads

def remove_scale_stress_grads(
    stress_grads: torch.Tensor,
    scale: torch.Tensor,
):
    stress_grads /= scale
    return stress_grads

def remove_scale_forces(
    forces: torch.Tensor,
    species: torch.Tensor,
    scale: torch.Tensor
):
    scale = scale[species].reshape(-1, 1)
    forces /= scale

    return forces

def remove_scale_stress(
    stress: torch.Tensor,
    scale: torch.Tensor
):
    stress /= scale
    
    return stress

def normalize_targets(
    batch_dict: Dict,
    target_normalizer: Dict,
    num_nodes_: List,
    conservative: bool,
):
    atomic_baseline = target_normalizer['atomic_baseline']
    energy_scale, forces_scale, stress_scale = (
        target_normalizer['fixed_scaling_weights']['energy'],
        target_normalizer['fixed_scaling_weights']['forces'],
        target_normalizer['fixed_scaling_weights']['stress'],
    )
    energy, forces, stress = (
        batch_dict['energy'],
        batch_dict['forces'],
        batch_dict['stress']
    )
    force_grads, stress_grads = (
        batch_dict['force_grads'],
        batch_dict['stress_grads']
    )
    targets = {
        "energy": energy,
        "forces": forces,
        "stress": stress
    }
    
    energy = remove_additive_energy(
        energy, 
        batch_dict['species'],
        batch_dict['system_indices'],
        atomic_baseline,
    )
    energy = remove_scale_energy(
        energy, 
        energy_scale
    )
    
    nc_forces = remove_scale_forces(
        forces, 
        batch_dict['species'],
        forces_scale,
    )
    nc_stress = remove_scale_stress(
        stress, 
        stress_scale
    )

    targets_ = {
        "energy": energy / num_nodes_,
        "non_conservative_forces": nc_forces,
        "non_conservative_stress": nc_stress,
    }

    if conservative:
        force_grads = remove_scale_force_grads(
            force_grads,
            energy_scale
        )
        stress_grads = remove_scale_stress_grads(
            stress_grads,
            energy_scale,
        )
        targets_.update({
            "force_grads": force_grads,
            "stress_grads": stress_grads / num_nodes_.reshape(-1, 1, 1),
        })

    return targets, targets_

def normalize_pred(
    predictions: Dict,
    num_nodes_: List,
    conservative: bool,
):
    predictions_ = {
        "energy": predictions['energy'].flatten() / num_nodes_,
        "non_conservative_forces": predictions['non_conservative_forces'],
        "non_conservative_stress": predictions['non_conservative_stress']
    }
    if conservative:
        predictions_['force_grads'] = predictions['force_grads']
        predictions_['stress_grads'] = predictions['stress_grads'] / num_nodes_.reshape(-1, 1, 1)

    return predictions_
    

