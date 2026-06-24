"""
DEPRECATED: This CLI is not available in the simplified PET-only version.

This package has been refactored to focus exclusively on PET model training
with dict_trainer. The old multi-model CLI infrastructure (cli/, utils/, etc.)
has been removed.

To train PET models, use dict_trainer directly:
    from metatrain.pet.dict_trainer import DictTrainer
    trainer = DictTrainer(...)
    trainer.train(...)

Or see: src/metatrain/pet/tests/test_dict_training.py for examples.
"""

import sys


def main():
    """Print deprecation message."""
    print(__doc__, file=sys.stderr)
    print("\nFor training examples, see:", file=sys.stderr)
    print("  src/metatrain/pet/tests/test_dict_training.py", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
