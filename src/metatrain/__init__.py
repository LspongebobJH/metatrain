"""Metatrain package - simplified for PET model only.

This package has been refactored to focus exclusively on the PET (Point Edge Transformer)
model for training machine learning interatomic potentials.
"""

import secrets
from pathlib import Path

from ._version import __version__  # noqa: F401
from . import pet
from .pet import PET, Trainer


PACKAGE_ROOT = Path(__file__).parent.resolve()

# A constant as "session" variable to set the random seed to a fixed value that do not
# change within the execution of the program.
RANDOM_SEED = secrets.randbelow(2**32)

__all__ = [
    "PET",
    "Trainer",
    "pet",
    "__version__",
    "PACKAGE_ROOT",
    "RANDOM_SEED",
]
