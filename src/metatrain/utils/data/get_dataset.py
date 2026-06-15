from glob import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from metatensor.torch import TensorMap
from omegaconf import DictConfig

from .dataset import Dataset, DiskDataset, MemmapDataset
from .ase_db_datasets import AseDBDatasetCustomized as AseDBDataset
from .readers import read_extra_data, read_systems, read_targets
from .target_info import TargetInfo


def _dir_has_aselmdb(path: Union[str, Path]) -> bool:
    """Return ``True`` if ``path`` is a directory containing ``*.aselmdb`` files."""
    path = Path(path)
    return path.is_dir() and bool(glob(str(path / "*.aselmdb")))


def _resolve_aselmdb_src(
    read_from: object,
) -> Optional[Union[str, List[str]]]:
    """Resolve ``read_from`` to a fairchem ``src`` for an aselmdb dataset.

    Three forms are supported:

    * a single ``*.aselmdb`` file (returned verbatim);
    * a directory holding ``*.aselmdb`` files (returned verbatim);
    * a glob pattern (e.g. ``.../omat24/*/*``) expanding to one or more leaf
      directories that each hold ``*.aselmdb`` files. The matching directories
      are returned as a sorted list.

    Passing the leaf *directories* (rather than the individual ``.aselmdb``
    files) is deliberate: fairchem loads one ``metadata.npz`` per directory in
    the same ``sorted`` order it uses to assign global sample indices, so the
    per-structure ``natoms`` metadata stays aligned with the data. Globbing the
    files directly would make fairchem reload a parent's ``metadata.npz`` once
    per file and break that alignment.

    :param read_from: The ``read_from`` value from the dataset config.
    :return: The fairchem ``src`` (a path string or a list of directory paths),
        or ``None`` if ``read_from`` is not an aselmdb source.
    """
    if not isinstance(read_from, str):
        return None

    # Single aselmdb file.
    if read_from.endswith(".aselmdb"):
        return read_from

    # Single directory of aselmdb files.
    if _dir_has_aselmdb(read_from):
        return read_from

    # Glob pattern -> collect leaf directories that hold aselmdb files.
    if any(ch in read_from for ch in "*?["):
        dirs = sorted(m for m in glob(read_from) if _dir_has_aselmdb(m))
        if dirs:
            return dirs

    return None


def get_dataset(
    options: DictConfig,
) -> Tuple[Dataset, Dict[str, TargetInfo], Dict[str, TargetInfo]]:
    """
    Gets a dataset given a configuration dictionary.

    The system and targets in the dataset are read from one or more
    files, as specified in ``options``.

    :param options: the configuration options for the dataset.
        This configuration dictionary must contain keys for both the
        systems and targets in the dataset.

    :return: A tuple containing a ``Dataset`` object and a
        ``Dict[str, TargetInfo]`` containing additional information (units,
        physical quantities, ...) on the targets in the dataset
    """

    extra_data_info_dictionary = {}

    read_from = options["systems"]["read_from"]
    aselmdb_src = _resolve_aselmdb_src(read_from)

    if isinstance(read_from, str) and read_from.endswith(".zip"):  # disk dataset
        dataset = DiskDataset(
            read_from,
            fields=[*options["targets"], *options.get("extra_data", {})],
        )
        target_info_dictionary = dataset.get_target_info(options["targets"])
        extra_data_info_dictionary = dataset.get_target_info(
            options.get("extra_data", {}), is_extra_data=True
        )
    elif aselmdb_src is not None:  # fairchem asedbdataset
        dataset = AseDBDataset(
            conf_targets=options["targets"],
            config={"src": aselmdb_src},
        )
        # ``target_info`` contains the energy target (carrying positions/strain
        # gradient blocks whenever the ``energy.forces`` / ``energy.stress`` /
        # ``energy.virial`` flags are set) plus any requested ``non_conservative_*``
        # direct targets. Conservative gradients and non-conservative direct targets
        # are independent and may be present together.
        target_info_dictionary = dataset.target_info
        dataset[0]
        extra_data_info_dictionary = {}

    elif Path(read_from).is_dir():  # memmap dataset
        dataset = MemmapDataset(read_from, options["targets"])
        target_info_dictionary = dataset.get_target_info()
    else:
        systems = read_systems(
            filename=options["systems"]["read_from"],
            reader=options["systems"]["reader"],
        )
        targets, target_info_dictionary = read_targets(conf=options["targets"])
        extra_data: Dict[str, List[TensorMap]] = {}
        if "extra_data" in options:
            extra_data, extra_data_info_dictionary = read_extra_data(
                conf=options["extra_data"]
            )
            intersecting_keys = targets.keys() & extra_data.keys()
            if intersecting_keys:
                raise ValueError(
                    f"Extra data keys {intersecting_keys} overlap with target keys. "
                    "Please use unique keys for targets and extra data."
                )
        dataset = Dataset.from_dict({"system": systems, **targets, **extra_data})

    return dataset, target_info_dictionary, extra_data_info_dictionary
