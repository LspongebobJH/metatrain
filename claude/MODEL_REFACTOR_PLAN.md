# Standalone PET Model - Plan

## Current State
model.py is 1980 lines with heavy metatomic/metatensor integration.

## What To Keep
1. **forward_dict()** method ✅
2. **_get_output_*_dict()** methods ✅
3. **Core PET architecture**:
   - CartesianTransformer
   - NEF operations
   - Multi-layer GNN
4. **Hypers** from documentation.py
5. **Checkpoint save/load** (simple dict format)

## What To Remove
1. ❌ forward() method (TensorMap)
2. ❌ _get_output_*() methods (non-dict)
3. ❌ ModelInterface base class
4. ❌ AtomisticModel integration
5. ❌ metatomic.System handling
6. ❌ TensorMap construction
7. ❌ Scaler, ZBL, CompositionModel
8. ❌ All metadata handling

## New Structure

```python
class PET(torch.nn.Module):
    \"\"\"Pure PyTorch PET model - standalone, no framework dependencies.\"\"\"
    
    def __init__(self, hypers: dict, dataset_info=None):
        # Initialize architecture
        
    def forward_dict(self, batch: Dict, output_list: List[str]) -> Dict:
        # Pure PyTorch forward pass
        
    def _get_output_energy_dict(self, ...):
        # Dict-based energy output
        
    def _get_output_forces_dict(self, ...):
        # Dict-based forces output
        
    def _get_output_stress_dict(self, ...):
        # Dict-based stress output
```

## Implementation Strategy

Option A: **Gut existing model.py** (4-6 hours)
- Remove all TensorMap code
- Keep only dict methods
- Remove all base classes
- Simplify drastically

Option B: **Create new minimal_model.py** (6-8 hours)
- Start fresh
- Copy only essential parts
- Pure PyTorch
- Test from scratch

Option C: **Comment out broken parts** (30 min)
- Keep model.py mostly intact
- Comment out TensorMap methods
- Fix imports to minimal_utils
- Get it working quickly

## Recommendation

For now: **Option C** - Get it working first, clean up later.

The dict training already works. We just need to:
1. Comment out old forward()
2. Fix imports
3. Remove broken method calls
4. Keep forward_dict() working

Then you can use it immediately.
