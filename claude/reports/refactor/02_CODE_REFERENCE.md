# PET Code Reference - Line-by-Line Dependency Mapping

## 1. metatomic.System Access Patterns

### Pattern 1: System Property Access

```python
# Location: modules/structures.py:39-64
for system in systems:
    # Get neighbor list (CRITICAL)
    neighbor_list = system.get_neighbor_list(neighbor_list_options)
    nl_values = neighbor_list.samples.values  # [n_edges, 5]
    
    # Get atomic data
    positions_list.append(system.positions)      # [n_atoms, 3]
    species_list.append(system.types)            # [n_atoms]
    cells_list.append(system.cell)               # [3, 3]
    
    # Get sizes
    system_size = len(system)  # int
    
    # Get device
    device = system.device  # torch.device
```

### Pattern 2: Neighbor List Structure

```python
# Location: modules/structures.py:52-73
neighbor_list = system.get_neighbor_list(neighbor_list_options)
nl_values = neighbor_list.samples.values  # shape: [n_edges, 5]

# Column structure (CRITICAL - exact format required):
centers = nl_values[:, 0]        # Center atom index
neighbors = nl_values[:, 1]      # Neighbor atom index
cell_shifts = nl_values[:, 2:]   # [shift_x, shift_y, shift_z] for PBC
```

## 2. metatensor.TensorMap Construction Patterns

### Pattern 1: Atomic Predictions (Most Common)

```python
# Location: model.py:1196
atomic_predictions_tmap_dict[output_name] = TensorMap(
    keys=self.component_labels[output_name][output_idx][layer_idx].keys,
    blocks=[
        TensorBlock(
            values=values_for_this_key,
            samples=samples_for_this_key,
            components=components_for_this_key,
            properties=properties_for_this_key,
        )
        for each key in keys
    ]
)
```

### Pattern 2: Feature Outputs

```python
# Location: model.py:863
feature_tmap = TensorMap(
    Labels(["_"], torch.tensor([[0]])),
    [
        TensorBlock(
            values=features_concatenated,
            samples=sample_labels[selected_mask] if selected_atoms else sample_labels,
            components=[],
            properties=Labels(["properties"], torch.arange(n_features).reshape(-1, 1)),
        )
    ],
)
```

### Pattern 3: Cutoff Statistics

```python
# Location: model.py:813
tmap = TensorMap(
    Labels(["_"], torch.tensor([[0]])),
    [
        TensorBlock(
            values=atomic_cutoffs_stats_values,
            samples=sample_labels,
            components=[],
            properties=Labels(
                ["property"], torch.tensor([...]).reshape(-1, 1)
            ),
        )
    ],
)
```

## 3. TensorMap Access Patterns in Loss/Metrics

### Pattern 1: Block Iteration

```python
# Location: utils/loss.py:177-179
for single_key in tensor_map_predictions_for_target.keys:
    block_for_prediction = tensor_map_predictions_for_target.block(single_key)
    block_for_target = tensor_map_targets_for_target.block(single_key)
```

### Pattern 2: Value Extraction

```python
# Location: utils/loss.py:170-174
if self.gradient is not None:
    values = tensor_block.gradient(self.gradient).values
else:
    values = tensor_block.values
return values.reshape(-1)  # Flatten for loss computation
```

## 4. systems_to_batch() Full Implementation Reference

### Input
```python
# Location: modules/structures.py:116
def systems_to_batch(
    systems: List[System],
    neighbor_list_options: NeighborListOptions,
    atomic_types: List[int],
    species_to_species_index: Dict[int, int],
    cutoff_function: str,
    cutoff_width: float,
    num_neighbors_adaptive: Optional[float],
    adaptive_cutoff_method: str,
) -> Tuple[...]:  # 11 outputs
```

### Key Operations

**Step 1: Concatenate structures**
```python
# Location: modules/structures.py:134-145
(
    positions,        # [n_atoms_total, 3]
    species,          # [n_atoms_total]
    cells,            # [n_systems, 3, 3]
    centers,          # [n_edges_total]
    neighbors,        # [n_edges_total]
    cell_shifts,      # [n_edges_total, 3]
    system_indices,   # [n_atoms_total]
    sample_labels,    # Labels
) = concatenate_structures(systems, neighbor_list_options)
```

**Step 2: Convert to internal format**
```python
# Location: modules/structures.py:147-224
(
    element_indices_nodes,      # [n_atoms, n_species]
    element_indices_neighbors,  # [n_atoms, max_neighbors, n_species]
    edge_vectors,               # [n_atoms, max_neighbors, 3]
    edge_distances,             # [n_atoms, max_neighbors]
    nef_mask,                   # [n_atoms, max_neighbors] bool
    reverse_neighbor_index,     # [n_atoms * max_neighbors]
    cutoff_factors,             # [n_atoms, max_neighbors]
    system_indices,             # [n_atoms]
    sample_labels,              # Labels
    species,                    # [n_atoms]
    atomic_cutoffs_stats,       # Optional[Dict]
) = convert_to_internal_format(...)
```

**Step 3: Edge vector computation (CRITICAL)**
```python
# Location: modules/structures.py:193-200
edge_vectors = (
    positions[neighbors].view(num_nodes, n_edges_per_node, 3)
    - positions[centers[:num_nodes * n_edges_per_node:n_edges_per_node]]
        .view(num_nodes, 1, 3)
    + torch.einsum(
        "ijk,ek->eij",
        cells[system_indices[centers[:num_nodes * n_edges_per_node:n_edges_per_node]]],
        cell_shifts.view(num_nodes, n_edges_per_node, 3),
    )
)
```

**Step 4: Reverse neighbor index (COMPLEX)**
```python
# Location: modules/structures.py:283-307
# Get corresponding edges (reverse of each edge)
corresponding_edges = get_corresponding_edges(centers, neighbors, cell_shifts)

# Compute reversed neighbor list for message passing
reversed_neighbor_list = compute_reversed_neighbor_list(
    nef_indices, corresponding_edges, nef_to_edges_neighbor, nef_mask
)

# Create flattened reverse index
reverse_neighbor_index = (
    neighbors_index * neighbors_index.shape[1] + reversed_neighbor_list
)

# Fill padded slots with unique indices to avoid gradient slowdown
num_padded = reverse_neighbor_index.numel() - centers.shape[0]
reverse_neighbor_index[~nef_mask] = torch.arange(
    num_padded, device=reverse_neighbor_index.device
)
```

## 5. NEF Operations Reference

### get_nef_indices()

```python
# Location: modules/nef.py:21-72
def get_nef_indices(
    centers: torch.Tensor,              # [n_edges] - center atom indices
    num_neighbors: torch.Tensor,        # [n_nodes] - neighbors per node
    n_edges_per_node: int,              # max neighbors (for padding)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
    - nef_indices: [n_nodes, n_edges_per_node] - maps NEF to edge indices
    - nef_to_edges_neighbor: [n_edges] - per-edge position within NEF row
    - nef_mask: [n_nodes, n_edges_per_node] - True for real edges, False for padding
    """
```

**Key steps**:
1. Create mask: `nef_mask = arange < num_neighbors`
2. Sort edges by center: `argsort = torch.argsort(centers, stable=True)`
3. Compute within-row positions
4. Build nef_indices via scatter

### compute_reversed_neighbor_list()

```python
# Location: modules/nef.py:193-223
def compute_reversed_neighbor_list(
    nef_indices: torch.Tensor,
    corresponding_edges: torch.Tensor,
    nef_to_edges_neighbor: torch.Tensor,
    nef_mask: torch.Tensor,
) -> torch.Tensor:
    """
    For each edge i->j, finds the position of edge j->i in j's neighbor list.
    Critical for bidirectional message passing.
    """
    reverse_edge_idx = corresponding_edges[nef_indices]
    reversed_neighbor_list = nef_to_edges_neighbor[reverse_edge_idx]
    reversed_neighbor_list = reversed_neighbor_list.masked_fill(~nef_mask, 0)
    return reversed_neighbor_list
```

## 6. Model Forward Pass Data Flow

### Stage 0: Input Preparation

```python
# Location: model.py:430-453
(
    element_indices_nodes,
    element_indices_neighbors,
    edge_vectors,
    edge_distances,
    padding_mask,
    reverse_neighbor_index,
    cutoff_factors,
    system_indices,
    sample_labels,
    species,
    atomic_cutoffs_stats,
) = systems_to_batch(systems, nl_options, ...)
```

### Stage 1: Feature Computation

```python
# Location: model.py:473-487
featurizer_inputs: Dict[str, torch.Tensor] = dict(
    element_indices_nodes=element_indices_nodes,
    element_indices_neighbors=element_indices_neighbors,
    edge_vectors=edge_vectors,
    edge_distances=edge_distances,
    reverse_neighbor_index=reverse_neighbor_index,
    padding_mask=padding_mask,
    cutoff_factors=cutoff_factors,
)
node_features_list, edge_features_list = self._calculate_features(
    featurizer_inputs,
    use_manual_attention=use_manual_attention,
)
```

### Stage 2: Intermediate Features (Optional)

```python
# Location: model.py:502-515
if "features" in outputs:
    features_dict = self._get_output_features(
        node_features_list,
        edge_features_list,
        cutoff_factors,
        selected_atoms,
        sample_labels,
        outputs,
    )
    for k, v in features_dict.items():
        return_dict[k] = v
```

### Stage 3: Last Layer Features

```python
# Location: model.py:518-533
node_last_layer_features_dict, edge_last_layer_features_dict = (
    self._calculate_last_layer_features(
        node_features_list,
        edge_features_list,
    )
)
last_layer_features_dict = self._get_output_last_layer_features(
    node_last_layer_features_dict,
    edge_last_layer_features_dict,
    cutoff_factors,
    selected_atoms,
    sample_labels,
    outputs,
)
for k, v in last_layer_features_dict.items():
    return_dict[k] = v
```

### Stage 4: Atomic Predictions

```python
# Location: model.py:536-555
atomic_predictions_dict = self._get_atomic_predictions_tmaps(
    systems,
    node_last_layer_features_dict,
    edge_last_layer_features_dict,
    cutoff_factors,
    system_indices,
    selected_atoms,
    sample_labels,
    species,
    outputs,
)
return_dict.update(atomic_predictions_dict)
```

### Stage 5: Post-Processing (Eval Only)

```python
# Location: model.py:557-618
if not self.training:
    # Apply per-property scaling
    return_dict = self.scaler(
        systems,
        return_dict,
        remove=False,
        use_per_target_scales=False,
        use_per_property_scales=True,
    )
    
    # Add additive contributions (composition, ZBL)
    return_dict = self.additive_models(systems, return_dict)
```

## 7. Training Loop Key Points

### Batch Unpacking

```python
# Location: trainer.py:513, 669
systems, targets, extra_data = unpack_batch(batch)
systems, targets, extra_data = batch_to(
    systems, targets, extra_data, dtype=dtype, device=device
)
```

### Model Evaluation

```python
# Location: trainer.py:517-522, 680-684
predictions = evaluate_model(
    model,
    systems,
    {key: train_targets[key] for key in targets.keys()},
    is_training=False,  # or True for training
)
```

### Loss Computation

```python
# Location: trainer.py:539, 707
val_loss_batch = loss_fn(predictions, targets, extra_data)
train_loss_batch = loss_fn(predictions, targets, extra_data)
```

### Scaling Operations

```python
# Location: trainer.py:531-537, 699-705
# Apply per-property scales before loss
predictions = model.scaler(
    systems,
    predictions,
    remove=False,
    use_per_target_scales=False,  # Never before loss
    use_per_property_scales=True,
)

# Apply per-target scales for metrics
scaled_predictions = model.scaler(
    systems,
    predictions,
    remove=False,
    use_per_target_scales=True,
    use_per_property_scales=False,
)
```

## 8. Critical Imports Summary

### model.py
```python
import metatensor.torch as mts
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatensor.torch.operations._add import _add_block_block
from metatomic.torch import (
    AtomisticModel,
    ModelCapabilities,
    ModelMetadata,
    ModelOutput,
    NeighborListOptions,
    System,
)
```

### modules/structures.py
```python
from metatensor.torch import Labels
from metatomic.torch import NeighborListOptions, System
```

### trainer.py
```python
# No direct imports, but uses:
# - List[System] from unpack_batch
# - Dict[str, TensorMap] for predictions/targets
```

## 9. Test Pattern Examples

### Creating Test Systems

```python
# Pattern from test files:
system = System(
    positions=torch.randn(n_atoms, 3),
    types=torch.tensor([1, 6, 8, ...]),  # Atomic numbers
    cell=torch.eye(3) * 10.0,
)
```

### Creating Test TensorMaps

```python
# Pattern from test_regression.py:214
TensorMap(
    keys=Labels(["species_center"], torch.tensor([[1]])),
    blocks=[
        TensorBlock(
            values=torch.randn(n_samples, n_properties),
            samples=Labels(
                ["system", "atom"],
                torch.tensor([[0, 0], [0, 1], ...])
            ),
            components=[],
            properties=Labels(
                ["property"],
                torch.arange(n_properties).reshape(-1, 1)
            ),
        )
    ],
)
```

This reference document provides exact code patterns and line numbers for all critical dependencies.
