# Testing Checklist - PET Standalone

## ✅ Completed

- [x] Removed metatensor/metatomic imports
- [x] model.py compiles without errors
- [x] All PET files compile (dict_trainer, dict_utils, etc.)
- [x] Removed 144 files (~20K lines)
- [x] Kept forward_dict() and helpers intact

## 🔲 Needs Testing

### 1. Import Test
```python
# Test that model can be imported
from metatrain.pet.model import PET
from metatrain.pet.dict_trainer import DictTrainer
from metatrain.pet.ase_dataloader import SimpleAseDBDataset
```

**Potential issues:**
- May need torch, ase, pydantic installed
- Check documentation.py ModelHypers works

**How to fix:**
```bash
conda activate your-env
pip install torch ase pydantic typing_extensions
```

### 2. Model Initialization Test
```python
from metatrain.pet.model import PET
from metatrain.pet.minimal_utils import DatasetInfo

# Test with minimal hypers
hypers = {
    "cutoff_radius": 5.0,
    "num_gnn_layers": 2,
    "num_channels": 128,
    # ... more required hypers
}

dataset_info = DatasetInfo(
    atomic_types=[1, 6, 7, 8],  # H, C, N, O
    targets={}
)

model = PET(hypers, dataset_info)
print(f"Model created: {model}")
```

**Potential issues:**
- ModelHypers may require all fields specified
- Missing fields in hypers dict
- CartesianTransformer initialization may fail

**How to fix:**
- Check documentation.py for required fields
- Use ModelHypers.default() if available
- Or load from yaml config

### 3. Forward Pass Test
```python
import torch
from metatrain.pet.modules.simple_structures import prepare_batch_full

# Create dummy atomic systems
positions = torch.randn(10, 3)  # 10 atoms
atomic_numbers = torch.tensor([1, 1, 6, 6, 7, 8, 8, 1, 1, 1])
cell = torch.eye(3) * 10.0

# Prepare batch
batch = prepare_batch_full(
    systems=[...],  # Need to create proper system objects
    cutoff=5.0,
    atomic_types=[1, 6, 7, 8]
)

# Forward
model.eval()
with torch.no_grad():
    predictions = model.forward_dict(batch, output_list=["energy"])

print(f"Energy: {predictions['energy']['values']}")
```

**Potential issues:**
- prepare_batch_full may expect specific input format
- Batch dict may be missing required keys
- forward_dict helper methods may still reference deleted code

**How to fix:**
- Check simple_structures.py for batch format
- Add missing batch keys
- Debug helper methods one by one

### 4. Training Loop Test
```python
from metatrain.pet.dict_trainer import DictTrainer
from torch.utils.data import DataLoader

# Create minimal dataset
train_loader = DataLoader(train_dataset, batch_size=2)

# Create trainer
trainer = DictTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    hypers=training_hypers
)

# Train for 1 epoch
trainer.train()
```

**Potential issues:**
- dict_trainer may still reference deleted utils
- Loss computation may fail
- Gradient computation may fail
- DDP setup may have issues

**How to fix:**
- Check dict_trainer_utils for missing imports
- Debug loss computation separately
- Test single-GPU before DDP

### 5. Save/Load Checkpoint Test
```python
# Save
torch.save(model.state_dict(), "checkpoint.pt")

# Load
model2 = PET(hypers, dataset_info)
model2.load_state_dict(torch.load("checkpoint.pt"))
```

**Potential issues:**
- state_dict may have unexpected keys
- Hypers not saved with checkpoint

**How to fix:**
- Save hypers separately
- Use strict=False if needed

## 🐛 Known Potential Issues

### 1. Documentation.py - ModelHypers
The ModelHypers dataclass may reference deleted utils classes:
- `FixedCompositionWeights`
- `FixedScalerWeights`  
- `LongRangeHypers`
- `LossSpecification`

**Check:**
```bash
grep -n "from metatrain.utils" src/metatrain/pet/documentation.py
```

**Fix if needed:**
- Comment out those fields
- Or create minimal stubs in minimal_utils.py

### 2. Modules - Compatibility
The `modules/compatibility.py` may still use metatensor:
```bash
grep -n "metatensor\|metatomic" src/metatrain/pet/modules/compatibility.py
```

**Fix if needed:**
- model.py sets `self.compatibility = None`
- Only used if forward_dict receives List[System]
- Can delete or comment out

### 3. Hypers Access
Changed from dict access (`self.hypers["cutoff"]`) to attribute access (`self.hypers.cutoff_radius`).

**Potential issues:**
- Helper methods may still use old dict access
- Field names may differ (cutoff vs cutoff_radius)

**Check:**
```bash
grep -n 'self\.hypers\[' src/metatrain/pet/model.py
```

### 4. Species Index Mapping
Changed from:
```python
self.register_buffer("species_to_species_index", tensor)
```
To:
```python
self.species_to_species_index = dict  # __init__
self.register_buffer("species_index_buffer", tensor)  # also created
```

**Potential issues:**
- Helper methods may expect species_to_species_index as a buffer
- May need to unify these

## 📝 Testing Script

Create `test_pet_minimal.py`:

```python
#!/usr/bin/env python
"""Test script for standalone PET model"""

import torch
from metatrain.pet.model import PET
from metatrain.pet.minimal_utils import DatasetInfo

def test_import():
    """Test that modules import"""
    print("✓ Imports successful")

def test_init():
    """Test model initialization"""
    hypers = {
        "cutoff_radius": 5.0,
        "cutoff_function": "cosine",
        "cutoff_width": 0.5,
        "num_neighbors_adaptive": None,
        "adaptive_cutoff_method": "max",
        "d_pet": 128,
        "d_node": 128,
        "d_head": 32,
        "d_feedforward": 256,
        "num_heads": 4,
        "num_gnn_layers": 2,
        "num_attention_layers": 2,
        "normalization": "LayerNorm",
        "activation": "SiLU",
        "attention_temperature": 1.0,
        "transformer_type": "PostLN",
        "featurizer_type": "residual",
    }
    
    dataset_info = DatasetInfo(
        atomic_types=[1, 6, 7, 8],
        targets={}
    )
    
    model = PET(hypers, dataset_info)
    print(f"✓ Model initialized: {type(model)}")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model

def test_forward():
    """Test forward pass with dummy data"""
    # TODO: Create proper batch dict
    pass

if __name__ == "__main__":
    test_import()
    model = test_init()
    # test_forward()
    print("\n✅ All tests passed!")
```

Run:
```bash
python test_pet_minimal.py
```

## 🎯 Success Criteria

The refactoring is complete when:

1. ✅ model.py imports without metatensor/metatomic
2. ✅ model.py compiles (no syntax errors)
3. 🔲 Model can be initialized with hypers
4. 🔲 forward_dict() runs without errors
5. 🔲 dict_trainer can train for 1 step
6. 🔲 Can save/load checkpoints
7. 🔲 DDP training works

**Currently at: 2/7 complete**

## 🚀 Next Actions

1. **Test imports** - 5 min
2. **Test initialization** - 15 min
3. **Fix any hypers issues** - 30 min
4. **Test forward pass** - 1 hour
5. **Test training loop** - 1 hour
6. **Full DDP test** - 30 min

**Estimated time to fully working: 3-4 hours**
