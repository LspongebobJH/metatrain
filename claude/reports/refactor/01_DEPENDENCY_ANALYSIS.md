# PET Model Dependency Analysis

## Executive Summary

This document provides a comprehensive analysis of the PET (Point Edge Transformer) model architecture, focusing on dependencies on metatensor and metatomic, data flow patterns, and critical components that must be preserved during refactoring.

## 1. Import Dependency Tree

### 1.1 Core Model Dependencies (`model.py`)

```
PET Model (model.py)
├── Standard Library
│   ├── logging, typing, warnings
│   ├── math.prod
│   └── typing.{Any, Dict, List, Literal, Optional, Tuple}
│
├── External Libraries
│   ├── torch (core PyTorch)
│   ├── metatensor.torch as mts
│   │   ├── Labels
│   │   ├── TensorBlock
│   │   ├── TensorMap
│   │   └── operations._add._add_block_block
│   └── metatomic.torch
│       ├── AtomisticModel
│       ├── ModelCapabilities
│       ├── ModelMetadata
│       ├── ModelOutput
│       ├── NeighborListOptions
│       └── System
│
├── Metatrain Utilities
│   ├── metatrain.utils.abc.ModelInterface
│   ├── metatrain.utils.additive.{ZBL, CompositionModel}
│   ├── metatrain.utils.data.{DatasetInfo, TargetInfo}
│   ├── metatrain.utils.data.atomic_basis_helpers
│   │   ├── densify_atomic_basis_dataset_info
│   │   └── sparsify_atomic_basis_target
│   ├── metatrain.utils.dtype.dtype_to_str
│   ├── metatrain.utils.long_range.{DummyLongRangeFeaturizer, LongRangeFeaturizer}
│   ├── metatrain.utils.metadata.merge_metadata
│   ├── metatrain.utils.scaler.Scaler
│   └── metatrain.utils.sum_over_atoms.sum_over_atoms
│
└── PET Internal Modules
    ├── checkpoints
    ├── documentation.ModelHypers
    ├── modules.finetuning.apply_finetuning_strategy
    ├── modules.structures.systems_to_batch
    └── modules.transformer.CartesianTransformer
```

### 1.2 Trainer Dependencies (`trainer.py`)

```
PET Trainer (trainer.py)
├── Standard Library
│   ├── copy, os, time, logging, math
│   ├── pathlib.Path
│   └── typing.{Any, Dict, List, Literal, Optional, Union, cast}
│
├── External Libraries
│   ├── torch
│   │   ├── torch.optim.lr_scheduler.LambdaLR
│   │   └── torch.utils.data.{DataLoader, DistributedSampler}
│   └── tqdm.tqdm
│
├── Metatrain Utilities
│   ├── metatrain.utils.abc.{ModelInterface, TrainerInterface}
│   ├── metatrain.utils.additive.get_remove_additive_transform
│   ├── metatrain.utils.augmentation.RotationalAugmenter
│   ├── metatrain.utils.data
│   │   ├── CollateFn
│   │   ├── Dataset
│   │   ├── MaxAtomDistributedBatchSampler
│   │   ├── get_num_workers
│   │   ├── unpack_batch
│   │   └── validate_num_workers
│   ├── metatrain.utils.data.ase_db_datasets
│   │   ├── AseDBCollateFn
│   │   ├── AseDBRawDataset
│   │   └── is_ase_db_dataset
│   ├── metatrain.utils.data.atomic_basis_helpers.get_prepare_atomic_basis_targets_transform
│   ├── metatrain.utils.distributed
│   │   ├── batch_utils.should_skip_batch
│   │   ├── distributed_data_parallel.DistributedDataParallel
│   │   ├── slurm.initialize_slurm_nccl_process_group
│   │   └── logging.is_main_process
│   ├── metatrain.utils.evaluate_model.evaluate_model
│   ├── metatrain.utils.io.check_file_extension
│   ├── metatrain.utils.logging.{ROOT_LOGGER, MetricLogger}
│   ├── metatrain.utils.loss.{LossAggregator, LossSpecification}
│   ├── metatrain.utils.metrics.{MAEAccumulator, RMSEAccumulator}
│   ├── metatrain.utils.neighbor_lists
│   │   ├── get_requested_neighbor_lists
│   │   └── get_system_with_neighbor_lists_transform
│   ├── metatrain.utils.per_atom.average_by_num_atoms
│   ├── metatrain.utils.scaler.get_remove_scale_transform
│   └── metatrain.utils.transfer.batch_to
│
└── PET Internal Modules
    ├── checkpoints
    ├── documentation.TrainerHypers
    ├── model.PET
    └── modules.finetuning.apply_finetuning_strategy
```

### 1.3 Structure Processing Dependencies (`modules/structures.py`)

```
structures.py
├── typing.{List, Optional, Tuple}
├── torch
├── metatensor.torch.Labels
└── metatomic.torch.{NeighborListOptions, System}
```

## 2. ALL metatensor.TensorMap Usage Locations

### 2.1 In model.py

**Line 9**: `from metatensor.torch import Labels, TensorBlock, TensorMap`

**Line 312**: Forward method return type
```python
def forward(...) -> Dict[str, TensorMap]:
```

**Line 418-419**: Documentation describing TensorMap outputs

**Line 424**: Return dictionary initialization
```python
return_dict: Dict[str, TensorMap] = {}
```

**Line 615**: Creating TensorMap for outputs
```python
return_dict[name] = TensorMap(return_dict[name].keys, output_blocks)
```

**Line 808**: Helper method return type
```python
def _get_cutoff_stats(...) -> TensorMap:
```

**Line 813**: Creating cutoff stats TensorMap
```python
tmap = TensorMap(Labels(...), [TensorBlock(...)])
```

**Line 842**: Feature output method return type
```python
def _get_output_features(...) -> Dict[str, TensorMap]:
```

**Line 854**: Documentation for features output

**Line 857**: Features dict initialization
```python
features_dict: Dict[str, TensorMap] = {}
```

**Line 863**: Creating features TensorMap
```python
feature_tmap = TensorMap(...)
```

**Line 938**: Last layer features method return type
```python
def _get_output_last_layer_features(...) -> Dict[str, TensorMap]:
```

**Line 953**: Documentation for last layer features

**Line 956**: Last layer features dict initialization
```python
last_layer_features_outputs: Dict[str, TensorMap] = {}
```

**Line 986**: Creating last layer feature TensorMap
```python
last_layer_feature_tmap = TensorMap(...)
```

**Line 1119**: Atomic predictions method return type
```python
def _get_atomic_predictions_tmaps(...) -> Dict[str, TensorMap]:
```

**Line 1121**: Documentation for atomic predictions

**Line 1138**: Documentation for return format

**Line 1141**: Atomic predictions dict initialization
```python
atomic_predictions_tmap_dict: Dict[str, TensorMap] = {}
```

**Line 1196**: Creating atomic predictions TensorMap
```python
atomic_predictions_tmap_dict[output_name] = TensorMap(...)
```

**Line 1269**: Comment about composition model TensorMaps

### 2.2 In checkpoints.py

**Line 3**: `from metatensor.torch import Labels, TensorBlock, TensorMap`

**Line 121**: Creating scales tensormap for checkpoint upgrades
```python
scales_tensormap = TensorMap(...)
```

### 2.3 In trainer.py

TensorMaps are used implicitly through:
- `targets: Dict[str, TensorMap]` from unpack_batch()
- `predictions: Dict[str, TensorMap]` from model forward
- Loss computation: `loss_fn(predictions, targets, extra_data)`
- Metrics: `train_rmse_calculator.update(scaled_predictions, scaled_targets, extra_data)`

### 2.4 In test files

**test_regression.py:7**: Import TensorMap
**test_regression.py:214, 228**: Creating test TensorMaps

## 3. ALL metatomic.System Usage Locations

### 3.1 In model.py

**Line 11-17**: Import statement
```python
from metatomic.torch import (
    AtomisticModel,
    ModelCapabilities,
    ModelMetadata,
    ModelOutput,
    NeighborListOptions,
    System,
)
```

**Line 309**: Forward method parameter
```python
def forward(self, systems: List[System], ...)
```

**Line 403**: Documentation for systems parameter

**Line 770**: Feature calculation method parameter
```python
def _calculate_long_range_features(self, systems: List[System], ...)
```

**Line 779**: Documentation

**Line 1111**: Atomic predictions method parameter
```python
def _get_atomic_predictions_tmaps(systems: List[System], ...)
```

**Line 1125**: Documentation

**Line 1463**: Helper function parameter
```python
def _get_stresses_from_rank_2_cartesian(systems: List[System], ...)
```

**Line 1472**: Documentation

### 3.2 In modules/structures.py

**Line 5**: `from metatomic.torch import NeighborListOptions, System`

**Line 18**: concatenate_structures parameter
```python
def concatenate_structures(systems: List[System], ...)
```

**Line 50-52**: System access patterns
```python
for system in systems:
    neighbor_list = system.get_neighbor_list(neighbor_list_options)
    nl_values = neighbor_list.samples.values
    positions_list.append(system.positions)
    species_list.append(system.types)
    cells_list.append(system.cell)
```

**Line 116**: systems_to_batch parameter
```python
def systems_to_batch(systems: List[System], ...)
```

### 3.3 In trainer.py

Systems are used implicitly through:
- `systems, targets, extra_data = unpack_batch(batch)`
- `systems, targets, extra_data = batch_to(...)`
- `predictions = evaluate_model(model, systems, ...)`

### 3.4 In test files

Multiple test files create System objects for testing:
- test_long_range.py:44
- test_regression.py:185, 191, 199
- test_adaptive_cutoff.py:47, 79, 85, 145, 151, 199, 427, 461, 495
- test_functionality.py:37, 47, 89, 116, 144, 203

## 4. Data Structure Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          TRAINING LOOP START                             │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. DataLoader → CollateFn                                               │
│    Input: List[Dict[str, Any]]  (raw samples)                           │
│    - Each sample contains:                                              │
│      * system: metatomic.System                                         │
│      * targets: Dict[str, metatensor.TensorMap]                         │
│    Output: Packed batch blob                                            │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. unpack_batch()                                                        │
│    Input: Packed blob                                                    │
│    Output:                                                               │
│    - systems: List[metatomic.System]                                    │
│    - targets: Dict[str, metatensor.TensorMap]                           │
│    - extra_data: Dict[str, metatensor.TensorMap]                        │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 3. batch_to() - Move to device/dtype                                    │
│    - systems → GPU                                                       │
│    - targets → GPU                                                       │
│    - extra_data → GPU                                                    │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4. MODEL FORWARD PASS: PET.forward()                                    │
│    Input: List[metatomic.System], Dict[str, ModelOutput]                │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4.1 STAGE 0: systems_to_batch()                                         │
│     Input: List[metatomic.System]                                       │
│     Operations:                                                          │
│     - concatenate_structures() extracts:                                │
│       * positions: torch.Tensor [n_atoms, 3]                            │
│       * species: torch.Tensor [n_atoms]                                 │
│       * cells: torch.Tensor [n_systems, 3, 3]                           │
│       * neighbor list from System.get_neighbor_list()                   │
│         - centers: torch.Tensor [n_edges]                               │
│         - neighbors: torch.Tensor [n_edges]                             │
│         - cell_shifts: torch.Tensor [n_edges, 3]                        │
│     - convert_to_internal_representation() produces:                    │
│       * element_indices_nodes: torch.Tensor [n_atoms]                   │
│       * element_indices_neighbors: torch.Tensor [n_atoms, max_neighbors]│
│       * edge_vectors: torch.Tensor [n_atoms, max_neighbors, 3]         │
│       * edge_distances: torch.Tensor [n_atoms, max_neighbors]          │
│       * padding_mask: torch.Tensor [n_atoms, max_neighbors]            │
│       * reverse_neighbor_index: torch.Tensor [n_atoms * max_neighbors] │
│       * cutoff_factors: torch.Tensor [n_atoms, max_neighbors]          │
│       * system_indices: torch.Tensor [n_atoms]                         │
│       * sample_labels: metatensor.Labels [n_atoms, 2]                  │
│       * species: torch.Tensor [n_atoms]                                │
│       * atomic_cutoffs_stats: Optional[torch.Tensor]                   │
│     Output: NEF (Node-Edge-Feature) representation                      │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4.2 STAGE 1: _calculate_features()                                      │
│     Input: NEF representation (torch.Tensors)                           │
│     Operations:                                                          │
│     - Embedding lookups: species → learned vectors                      │
│     - CartesianTransformer layers (GNN):                                │
│       * Multi-head attention on node/edge features                      │
│       * Bidirectional message passing via reverse_neighbor_index        │
│       * Cutoff weighting via cutoff_factors                             │
│     - Optional long-range features (if enabled)                         │
│     Output:                                                              │
│     - node_features_list: List[torch.Tensor]                            │
│       Each: [n_atoms, d_node]                                           │
│     - edge_features_list: List[torch.Tensor]                            │
│       Each: [n_atoms, max_neighbors, d_edge]                            │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4.3 STAGE 2: _get_output_features() [OPTIONAL]                          │
│     Input: node_features_list, edge_features_list                       │
│     Operations:                                                          │
│     - Concatenate features from all GNN layers                          │
│     - Sum edge features over neighbors (weighted by cutoff)             │
│     Output: Dict[str, metatensor.TensorMap]                             │
│     - "features": intermediate representations                          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4.4 STAGE 3: _calculate_last_layer_features()                           │
│     Input: node_features_list, edge_features_list                       │
│     Operations:                                                          │
│     - Apply output-specific heads (shallow MLPs) to node/edge features  │
│     - Separate head for each target property                            │
│     Output:                                                              │
│     - node_last_layer_features_dict: Dict[str, List[torch.Tensor]]      │
│     - edge_last_layer_features_dict: Dict[str, List[torch.Tensor]]      │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4.5 STAGE 4: _get_atomic_predictions()                                  │
│     Input: last_layer_features_dict                                     │
│     Operations:                                                          │
│     - Apply final linear layers to last layer features                  │
│     - Sum contributions from all GNN layers                             │
│     - Sum edge contributions over neighbors (weighted by cutoff)        │
│     - For rank-2 tensors: symmetrize and normalize by cell volume       │
│     - Convert torch.Tensors → metatensor.TensorMap                      │
│       * Create TensorBlocks with proper samples/components/properties   │
│       * Use sample_labels for atom indexing                             │
│       * Build TensorMap from blocks                                     │
│     Output: Dict[str, metatensor.TensorMap]                             │
│     - Per-atom predictions for each target                              │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 4.6 POST-PROCESSING (Evaluation only)                                   │
│     - Scaler: Apply learned scale factors                               │
│     - Additive models: Add composition/ZBL contributions                │
│     Output: Dict[str, metatensor.TensorMap]                             │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 5. LOSS COMPUTATION: LossAggregator()                                   │
│    Input:                                                                │
│    - predictions: Dict[str, metatensor.TensorMap]                       │
│    - targets: Dict[str, metatensor.TensorMap]                           │
│    Operations:                                                           │
│    - For each target:                                                    │
│      * Extract values from TensorMap blocks                             │
│      * Flatten to 1D tensors                                            │
│      * Compute torch loss (MSE, MAE, etc.)                              │
│      * Weight and aggregate losses                                      │
│    Output: torch.Tensor (scalar loss)                                   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 6. BACKWARD PASS & OPTIMIZATION                                         │
│    - loss.backward()                                                     │
│    - gradient clipping                                                   │
│    - optimizer.step()                                                    │
│    - lr_scheduler.step()                                                │
└─────────────────────────────────────────────────────────────────────────┘
```

## 3. All metatensor.TensorMap Usage Locations

### 3.1 In `model.py`

| Line | Context | Usage Type |
|------|---------|------------|
| 9 | Import | `from metatensor.torch import Labels, TensorBlock, TensorMap` |
| 312 | Type hint | Function return type: `Dict[str, TensorMap]` |
| 418-419 | Docstring | Describes TensorMap output format |
| 424 | Variable | `return_dict: Dict[str, TensorMap] = {}` |
| 615 | Construction | `return_dict[name] = TensorMap(...)` - Creating TensorMap from blocks |
| 808 | Return type | Function returns `TensorMap` |
| 813 | Construction | `tmap = TensorMap(...)` - Creating cutoff stats TensorMap |
| 842 | Return type | `Dict[str, TensorMap]` for features |
| 854 | Docstring | Describes intermediate feature TensorMap |
| 857 | Variable | `features_dict: Dict[str, TensorMap] = {}` |
| 863 | Construction | `feature_tmap = TensorMap(...)` - Creating feature TensorMap |
| 938 | Return type | `Dict[str, TensorMap]` for last layer features |
| 953 | Docstring | Describes last layer feature TensorMaps |
| 956 | Variable | `last_layer_features_outputs: Dict[str, TensorMap] = {}` |
| 986 | Construction | `last_layer_feature_tmap = TensorMap(...)` - Creating last layer TensorMap |
| 1119 | Return type | `Dict[str, TensorMap]` for atomic predictions |
| 1138 | Variable | `atomic_predictions_tmap_dict: Dict[str, TensorMap] = {}` |
| 1196 | Construction | `atomic_predictions_tmap_dict[output_name] = TensorMap(...)` - Final predictions |
| 1269 | Comment | Notes about TensorMap in composition model |

### 3.2 In `checkpoints.py`

| Line | Context | Usage Type |
|------|---------|------------|
| 3 | Import | `from metatensor.torch import Labels, TensorBlock, TensorMap` |
| 121 | Construction | `scales_tensormap = TensorMap(...)` - Creating scale TensorMap |

### 3.3 In `trainer.py`

**No direct TensorMap usage** - Trainer works with Dict[str, TensorMap] but doesn't construct TensorMaps directly.

### 3.4 Key TensorMap Operations

1. **Construction Pattern**:
   ```python
   TensorMap(keys=Labels(...), blocks=[TensorBlock(...)])
   ```

2. **Access Pattern**:
   ```python
   for key in tensormap.keys:
       block = tensormap.block(key)
       values = block.values  # or block.gradient(name).values
   ```

3. **Critical TensorMap Metadata**:
   - `samples`: Labels identifying atoms/structures (system_index, atom_index)
   - `components`: Labels for tensor components (e.g., xyz for vectors)
   - `properties`: Labels for feature/output dimensions
   - `keys`: Labels distinguishing different blocks (e.g., species_center)

## 4. All metatomic.System Usage Locations

### 4.1 In `model.py`

| Line | Context | Usage Type |
|------|---------|------------|
| 11-17 | Import | `from metatomic.torch import AtomisticModel, ModelCapabilities, ModelMetadata, ModelOutput, NeighborListOptions, System` |
| 309 | Parameter | `def forward(self, systems: List[System], ...)` |
| 403 | Docstring | Documents System parameter format |
| 770 | Parameter | `def _calculate_long_range_features(self, systems: List[System], ...)` |
| 1111 | Parameter | `def _get_atomic_predictions_tmaps(systems: List[System], ...)` |
| 1463 | Parameter | `def _get_stresses_from_rank_2_cartesian(systems: List[System], ...)` |

### 4.2 In `modules/structures.py`

| Line | Context | Usage Type |
|------|---------|------------|
| 5 | Import | `from metatomic.torch import NeighborListOptions, System` |
| 18 | Parameter | `def concatenate_structures(systems: List[System], ...)` |
| 50-64 | System access | Accesses: `system.get_neighbor_list()`, `system.positions`, `system.types`, `system.cell`, `len(system)`, `system.device` |
| 116 | Parameter | `def systems_to_batch(systems: List[System], ...)` |

### 4.3 Critical System Properties Used

```python
# Properties accessed in PET code:
system.positions          # torch.Tensor [n_atoms, 3] - atomic positions
system.types              # torch.Tensor [n_atoms] - atomic numbers (Z)
system.cell               # torch.Tensor [3, 3] - lattice vectors
system.device             # torch.device - device location
len(system)               # int - number of atoms

# Methods called:
system.known_neighbor_lists()              # List[str] - available neighbor lists
system.get_neighbor_list(nl_options)       # NeighborList object
  ↳ neighbor_list.samples.values           # torch.Tensor [n_edges, 5]
                                           # [center, neighbor, shift_x, shift_y, shift_z]
```

### 4.4 NeighborListOptions Structure

```python
NeighborListOptions(
    cutoff: float,              # Cutoff radius
    full_list: bool,            # Include both i->j and j->i
    requestors: str             # Identifier (e.g., "pet")
)
```

## 5. Critical Dependencies That MUST Be Preserved

### 5.1 Neighbor List Format ⚠️ CRITICAL

**What**: The neighbor list must be in metatomic format with specific structure.

**Why Critical**: 
- PET's NEF (Node Edge Feature) representation depends on exact neighbor list format
- Message passing requires both forward and backward edges
- Adaptive cutoffs require per-atom cutoff modification

**Current Implementation**:
```python
# In modules/structures.py:52
neighbor_list = system.get_neighbor_list(neighbor_list_options)
nl_values = neighbor_list.samples.values  # [n_edges, 5]
centers = nl_values[:, 0]                 # center atom indices
neighbors = nl_values[:, 1]               # neighbor atom indices
cell_shifts = nl_values[:, 2:]            # [shift_x, shift_y, shift_z]
```

**Refactoring Impact**:
- If replacing metatomic.System, must provide equivalent neighbor list interface
- Edge ordering matters for correctness
- Full lists (both i->j and j->i) are required

**Files Affected**: `modules/structures.py:52`, `modules/nef.py` (entire file)

### 5.2 NEF Array Representation ⚠️ CRITICAL

**What**: Node Edge Feature arrays with shape `[n_nodes, n_edges_per_node, features]`

**Why Critical**:
- Core data structure for PET's attention mechanism
- Enables efficient batched attention over variable-size neighborhoods
- Required for bidirectional message passing

**Current Implementation**:
```python
# In modules/nef.py:get_nef_indices()
# Converts edge arrays [n_edges, ...] to NEF layout [n_nodes, max_neighbors, ...]
nef_indices, nef_to_edges_neighbor, nef_mask = get_nef_indices(
    centers, num_neighbors, n_edges_per_node
)
```

**Refactoring Impact**:
- This is PET-specific and independent of metatomic/metatensor
- Should NOT be changed unless fundamentally redesigning PET architecture
- Can be simplified if we control neighbor list format

**Files Affected**: `modules/nef.py` (entire file), `modules/transformer.py` (attention operations)

### 5.3 TensorMap Structure for Outputs ⚠️ CRITICAL

**What**: All predictions and targets are metatensor.TensorMap objects

**Why Critical**:
- Loss functions expect TensorMap structure to iterate over blocks
- Each block can have different species, components, properties
- Gradient computation (forces, stress) relies on TensorMap gradients
- Evaluation metrics aggregate over TensorMap blocks

**Current Implementation**:
```python
# In model.py:1196
atomic_predictions_tmap_dict[output_name] = TensorMap(
    keys=self.component_labels[output_name][output_idx][layer_idx].keys,
    blocks=blocks_for_this_output
)
```

**Refactoring Impact**:
- Loss computation in `utils/loss.py` iterates over TensorMap blocks
- Metrics in `utils/metrics.py` aggregate over blocks
- If replacing metatensor, must provide equivalent block-based structure
- Alternative: Flatten to simple tensors and track metadata separately

**Files Affected**: 
- `model.py:615, 813, 863, 986, 1196`
- `utils/loss.py:143` (compute_flattened)
- `utils/metrics.py` (all metric accumulators)
- `trainer.py:539, 707` (loss and metric computation)

### 5.4 systems_to_batch() Output Format ⚠️ CRITICAL

**What**: Converts List[System] to batched tensors for model forward pass

**Why Critical**:
- Only interface between metatomic.System and PET internals
- All downstream processing depends on these exact outputs
- Edge vector computation requires positions + cell information

**Current Output Signature**:
```python
(
    element_indices_nodes,        # [n_atoms] int
    element_indices_neighbors,    # [n_atoms, max_neighbors] int
    edge_vectors,                 # [n_atoms, max_neighbors, 3] float
    edge_distances,               # [n_atoms, max_neighbors] float
    padding_mask,                 # [n_atoms, max_neighbors] bool
    reverse_neighbor_index,       # [n_atoms * max_neighbors] int64
    cutoff_factors,               # [n_atoms, max_neighbors] float
    system_indices,               # [n_atoms] int
    sample_labels,                # metatensor.Labels [n_atoms, 2]
    species,                      # [n_atoms] int
    atomic_cutoffs_stats,         # Optional[Dict]
)
```

**Refactoring Impact**:
- This is the PRIMARY target for simplification
- Can be rewritten to work with simpler data structures
- Must maintain exact output format for backward compatibility

**Files Affected**: `modules/structures.py:116`, `model.py:444` (caller)

### 5.5 CollateEOF
