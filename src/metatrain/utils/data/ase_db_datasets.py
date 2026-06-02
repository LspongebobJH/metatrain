import numpy as np
import torch

from fairchem.core.datasets import AseDBDataset
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatensor_learn.data._namedtuple import namedtuple
from metatrain.utils.data.target_info import get_energy_target_info, get_generic_target_info
from metatomic.torch import systems_to_torch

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
        properties = Labels("energy", torch.tensor([[0]]))
        values = torch.tensor([[atoms.calc.results['energy']]], dtype=torch.float64)
        samples = Labels(["system"], torch.tensor([[idx]]))
        block = TensorBlock(
            values=values,
            samples=samples,
            components=[],
            properties=properties,
        )
        energy = TensorMap(
            keys=Labels(["_"], torch.tensor([[0]])),
            blocks=[block],
        )
        
        ## forces
        components = [Labels(["xyz"], torch.arange(3).reshape(-1, 1))]
        properties = Labels("non_conservative_force", torch.tensor([[0]]))

        ### We store forces as positions gradients which means we invert the sign
        values = -torch.tensor(atoms.calc.results['forces'], dtype=torch.float64)
        values = values.reshape(-1, 3, 1)
        samples = Labels(
            ["system", "atom"],
            torch.tensor([[idx, a] for a in range(len(values))]),
            assume_unique=True,
        )
        block = TensorBlock(
            values=values,
            samples=samples,
            components=components,
            properties=properties,
        )
        forces = TensorMap(
            keys=Labels(["_"], torch.tensor([[0]])),
            blocks=[block]
        )
        
        ## stress
        samples = Labels(
            ["sample"], 
            torch.tensor([[idx]])
        )
        components = [
            Labels(["xyz_1"], torch.arange(3).reshape(-1, 1)),
            Labels(["xyz_2"], torch.arange(3).reshape(-1, 1)),
        ]
        properties = Labels("non_conservative_stress", torch.tensor([[0]]))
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
            components=components,
            properties=properties,
        )
        stress = TensorMap(
            keys=Labels(["_"], torch.tensor([[0]])),
            blocks=[block]
        )

        ## organize all data
        Sample = namedtuple("Sample", [
            "system", "energy", "non_conservative_force", "non_conservative_stress"
        ])
        sample = Sample(
            system=system,
            energy=energy,
            non_conservative_force=forces,
            non_conservative_stress=stress,
        )

        
        return sample
    