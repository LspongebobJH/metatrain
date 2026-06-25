#!/bin/bash

# Training script for PET model using dict_trainer
# This script runs training with the specified config
#
# Before running:
# 1. Activate your conda/virtual environment with torch, PyYAML, etc.
# 2. Make sure metatrain package is installed (pip install -e .)

set -e  # Exit on error

# Configuration
CONFIG="configs/pet-omat-xs-v1.0.0-lr-1e-3.yaml"
LOG_FILE="training_$(date +%Y%m%d_%H%M%S).log"

# Check Python environment
echo "=========================================="
echo "PET Training Script"
echo "=========================================="
echo "Checking Python environment..."
echo "Python: $(which python)"
echo "Python version: $(python --version)"

# Check if torch is available
if ! python -c "import torch" 2>/dev/null; then
    echo "ERROR: PyTorch (torch) is not installed!"
    echo "Please activate the appropriate conda/virtual environment."
    echo ""
    echo "Example:"
    echo "  conda activate your-env"
    echo "  # or"
    echo "  source venv/bin/activate"
    exit 1
fi

# Check if yaml is available
if ! python -c "import yaml" 2>/dev/null; then
    echo "ERROR: PyYAML is not installed!"
    echo "Please install it: pip install pyyaml"
    exit 1
fi

# Check if metatrain is available
if ! python -c "from metatrain.pet import PET" 2>/dev/null; then
    echo "ERROR: metatrain package is not installed!"
    echo "Please install it: pip install -e ."
    exit 1
fi

echo "✓ All dependencies available"

# Display info
echo ""
echo "=========================================="
echo "Configuration"
echo "=========================================="
echo "Config: $CONFIG"
echo "Log file: $LOG_FILE"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
if python -c 'import torch; exit(0 if torch.cuda.is_available() else 1)' 2>/dev/null; then
    echo "CUDA devices: $(python -c 'import torch; print(torch.cuda.device_count())')"
fi
echo "=========================================="
echo ""

# Run training
python train.py --config "$CONFIG" 2>&1 | tee "$LOG_FILE"

echo ""
echo "=========================================="
echo "Training finished!"
echo "Log saved to: $LOG_FILE"
echo "=========================================="
