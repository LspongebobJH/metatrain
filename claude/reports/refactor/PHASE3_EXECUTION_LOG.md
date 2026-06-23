# Phase 3 Execution Log: Simplify Data Structures

**Start Time**: 2026-06-23 22:54 UTC  
**Goal**: Replace metatensor/metatomic with pure PyTorch tensors  
**Status**: IN PROGRESS

---

## Step 1: Create Simplified System Dataclass

Instead of `metatomic.System`, we'll use a simple Python dataclass with PyTorch tensors.

### Design Decision

**Option A**: Simple dict
```python
system = {
    "positions": torch.Tensor,
    "types": torch.Tensor,
    "cell": torch.Tensor,
    ...
}
```

**Option B**: Dataclass (CHOSEN)
```python
@dataclass
class SimpleSystem:
    positions: torch.Tensor
    types: torch.Tensor
    ...
```

**Rationale**: Dataclass provides:
- Type hints for clarity
- Better IDE support
- Still simple (no complex metadata)
- Easy to serialize/deserialize

### Implementation

Creating `src/metatrain/pet/modules/simple_structures.py`

---

## Step 2: Modify systems_to_batch()

Current signature:
```python
def systems_to_batch(
    systems: List[System],  # metatomic.System
    options: NeighborListOptions,
    ...
) -> Tuple[11 tensors + Labels]
```

Target signature:
```python
def prepare_batch(
    systems: List[Union[SimpleSystem, Dict]],
    cutoff: float,
    ...
) -> Dict[str, torch.Tensor]
```

**Changes**:
1. Accept SimpleSystem or dict instead of metatomic.System
2. Return single dict with named keys instead of 11-tuple
3. Remove metatensor.Labels dependency
4. Preserve all tensor computations (neighbor lists, cutoff masks, etc.)

---

## Step 3: Update PET Model Forward

Current:
```python
def forward(self, systems: List[System], ...) -> Dict[str, TensorMap]:
```

Target:
```python
def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
```

**Strategy**:
1. First create compatibility layer that converts internally
2. Test that outputs match
3. Then fully replace

---

## Execution Progress
