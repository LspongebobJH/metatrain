# PHASE 3: PET Model Refactoring Plan

## Overview

This document provides a comprehensive plan for refactoring `/mnt/shared-storage-gpfs2/lijiahang1/jobs/metatrain-refactor/src/metatrain/pet/model.py` to remove dependencies on `metatensor.TensorMap` and `metatomic.System`, replacing them with simpler data structures.

## Current TensorMap Usage Analysis

### Import Statement (Line 9)
- Imports: `Labels`, `TensorBlock`, `TensorMap` from `metatensor.torch`
- Also imports `_add_block_block` from `metatensor.torch.operations._add`

### TensorMap Construction Sites

1. **Line 615**: In `forward()` method - combining additive contributions
   - Manual sparse sum operation when adding additive model contributions
   - Reconstructs TensorMap from blocks after addition

2. **Line 813**: In `_get_cutoff_stats()` method
   - Creates single-block TensorMap for cutoff statistics
   - Uses `self.single_label` as keys
   - Returns per-atom or per-structure stats

3. **Line 863**: In `_get_output_features()` method
   - Creates TensorMap for intermediate features output
   - Concatenates node/edge features from all GNN layers
   - Single block with "feature" properties

4. **Line 986**: In `_get_output_last_layer_features()` method
   - Creates TensorMap for last layer features auxiliary output
   - One TensorMap per requested last layer features output
   - Single block per TensorMap

5. **Line 1196**: In `_get_output_atomic_predictions()` method
   - **CRITICAL**: Main output construction
   - Creates multi-block TensorMaps for each target
   - Uses `self.key_labels[output_name]` for keys
   - Uses `self.component_labels[output_name]` for components
   - Uses `self.property_labels[output_name]` for properties

### TensorMap Operations

1. **mts.slice()** - Lines 829, 881, 1005, 1205
   - Used to select atoms based on `selected_atoms` Labels
   - Applied to cutoff stats, features, last layer features, and atomic predictions

2. **mts.mean_over_samples()** - Line 831
   - Used in cutoff stats when per_atom=False
   - Averages over atoms to get per-structure values

3. **sum_over_atoms()** - Lines 889, 1014, 1217
   - Custom utility function (likely wraps metatensor operations)
   - Converts per-atom to per-structure predictions
   - Used for features, last layer features, and atomic predictions

4. **_add_block_block()** - Line 599
   - Manual block addition for sparse TensorMaps
   - Used when adding additive model contributions

5. **sparsify_atomic_basis_target()** - Line 623
   - Post-processing for atomic basis targets
   - Adds "atom_type" to key dimensions

## Current System Usage Analysis

### System Type Hints

1. **Line 309**: `forward()` method parameter
   - `systems: List[System]`

2. **Line 770**: `_calculate_long_range_features()` method parameter
   - `systems: List[System]`

3. **Line 1111**: `_get_output_atomic_predictions()` method parameter
   - `systems: List[System]`

4. **Line 1463**: `process_non_conservative_stress()` function parameter
   - `systems: List[System]`

### System Usage

1. **Line 423**: Device detection
   - `device = systems[0].device`

2. **Line 444**: `systems_to_batch()` call
   - Converts List[System] to batch tensors
   - Returns batched node/edge data, sample_labels, species, etc.

3. **Line 494**: Long-range feature calculation
   - Passes systems to `_calculate_long_range_features()`

4. **Line 567**: Scaler call
   - Passes systems to `self.scaler()`

5. **Line 578**: Additive model calls
   - Passes systems to additive models (composition, ZBL)

6. **Line 624**: Sparsify atomic basis
   - Passes systems to `sparsify_atomic_basis_target()`

7. **Line 1173**: Non-conservative stress processing
   - Passes systems to `process_non_conservative_stress()`

## Model Forward Flow

### Stage 0: Input Preparation (Lines 430-453)
- **Input**: `List[System]`, `Dict[str, ModelOutput]`, `Optional[Labels]`
- **Process**: `systems_to_batch()` converts systems to tensors
- **Output**: 
  - `element_indices_nodes`, `element_indices_neighbors`
  - `edge_vectors`, `edge_distances`, `padding_mask`
  - `reverse_neighbor_index`, `cutoff_factors`
  - `system_indices`, `sample_labels`, `species`
  - `atomic_cutoffs_stats`

### Stage 1: Feature Computation (Lines 473-499)
- **Input**: Batched tensors from Stage 0
- **Process**: `_calculate_features()` runs GNN layers
- **Optional**: Long-range features added if enabled
- **Output**: `node_features_list`, `edge_features_list`

### Stage 2: Intermediate Features (Lines 501-509, optional)
- **Input**: Node/edge features, cutoff factors, sample_labels
- **Process**: `_get_output_features()` concatenates features
- **Output**: TensorMap with key "features"

### Stage 3: Last Layer Feature Computation (Lines 511-520)
- **Input**: Node/edge features from Stage 1
- **Process**: `_calculate_last_layer_features()` applies output-specific heads
- **Output**: Dictionaries of last layer features per output

### Stage 4: Last Layer Features Output (Lines 522-533, optional)
- **Input**: Last layer features from Stage 3
- **Process**: `_get_output_last_layer_features()` combines node/edge features
- **Output**: TensorMaps for requested auxiliary outputs

### Stage 5: Atomic Predictions (Lines 535-546)
- **Input**: Last layer features, edge vectors, padding mask
- **Process**: `_calculate_atomic_predictions()` applies final linear layers
- **Output**: Node and edge atomic predictions per output per block

### Stage 6: Atomic Predictions Assembly (Lines 548-558)
- **Input**: Node/edge atomic predictions, edge vectors, systems
- **Process**: `_get_output_atomic_predictions()` combines to TensorMaps
- **Output**: Dict[str, TensorMap] with per-atom or per-structure predictions

### Post-processing (Lines 562-629, evaluation only)
- **Scaling**: `self.scaler()` applies scale factors
- **Additive contributions**: Adds composition model and ZBL
- **Sparsification**: For atomic basis targets

## Label Storage and Usage

### Label Storage (Lines 175-178)
- `self.output_shapes`: Dict[str, Dict[str, List[int]]] - shapes per block
- `self.key_labels`: Dict[str, Labels] - TensorMap keys per target
- `self.property_labels`: Dict[str, List[Labels]] - properties per block
- `self.component_labels`: Dict[str, List[List[Labels]]] - components per block

### Label Initialization (_add_output, Lines 1304-1407)
- Creates labels from `target_info.layout`
- `self.key_labels[target_name] = target_info.layout.keys`
- `self.component_labels[target_name] = [block.components for block in layout.blocks()]`
- `self.property_labels[target_name] = [block.properties for block in layout.blocks()]`

### Label Usage in TensorBlock Construction (Lines 1181-1199)
- Creates blocks with: `values`, `samples=sample_labels`, `components`, `properties`
- Components and properties come from stored labels
- Sample labels come from `systems_to_batch()`

### Device Movement (Lines 1409-1426)
- Labels must be moved to device along with tensors
- Affects: `single_label`, `key_labels`, `component_labels`, `property_labels`

## Refactoring Strategy

### Phase 3A: Replace TensorMap Return Types

1. **Define New Output Structure**
   - Create `ModelOutputData` dataclass to replace TensorMap
   - Store: values (torch.Tensor), keys, samples, components, properties
   - Store metadata needed for downstream processing

2. **Update forward() Return Type**
   - Change from `Dict[str, TensorMap]` to `Dict[str, ModelOutputData]`
   - Update all internal methods that return TensorMaps

3. **Update Helper Methods**
   - `_get_cutoff_stats()`: Return ModelOutputData
   - `_get_output_features()`: Return ModelOutputData
   - `_get_output_last_layer_features()`: Return ModelOutputData
   - `_get_output_atomic_predictions()`: Return ModelOutputData

### Phase 3B: Replace System Input Type

1. **Define Batch Data Structure**
   - Create `SystemBatch` dataclass with all needed tensors
   - Include: positions, species, cells, neighbor lists, etc.
   - Match outputs from `systems_to_batch()`

2. **Update forward() Input Type**
   - Change from `List[System]` to `SystemBatch`
   - Update all methods that take systems as parameter

3. **Update Dependent Methods**
   - `_calculate_long_range_features()`: Accept SystemBatch
   - `_get_output_atomic_predictions()`: Accept SystemBatch
   - `process_non_conservative_stress()`: Accept SystemBatch

### Phase 3C: Replace Labels Operations

1. **selected_atoms Handling**
   - Currently uses metatensor Labels for atom selection
   - Replace with simple tensor-based indexing
   - Update all `mts.slice()` calls

2. **Sample Labels**
   - Currently uses Labels with ["system", "atom"] names
   - Replace with simple tensors or named tuple
   - Update all sample construction sites

3. **Component/Property Labels**
   - Store as simple lists or tensors
   - Remove Labels type annotations
   - Update label construction in `_add_output()`

### Phase 3D: Replace Metatensor Operations

1. **Replace mts.slice()**
   - Lines 829, 881, 1005, 1205
   - Implement tensor-based selection using indices

2. **Replace mts.mean_over_samples()**
   - Line 831
   - Implement direct tensor averaging

3. **Replace sum_over_atoms()**
   - Lines 889, 1014, 1217
   - Implement scatter/segment sum for per-structure reduction

4. **Replace _add_block_block()**
   - Line 599
   - Implement direct tensor addition with proper broadcasting

### Phase 3E: Handle External Dependencies

1. **Scaler**
   - Currently takes systems and TensorMaps
   - Update to work with SystemBatch and ModelOutputData
   - Coordinate with scaler refactoring

2. **Additive Models**
   - Currently take systems and return TensorMaps
   - Update interface to match new types
   - Coordinate with composition/ZBL refactoring

3. **sparsify_atomic_basis_target()**
   - Currently takes systems and TensorMaps
   - Update to work with new data structures
   - May need to extract required data from SystemBatch

## Function-by-Function Modification List

### CRITICAL - Main Forward Method

**Function**: `forward()` (Lines 307-630)
- **Signature changes**:
  - Input: `systems: List[System]` → `batch: SystemBatch`
  - Return: `Dict[str, TensorMap]` → `Dict[str, ModelOutputData]`
- **Internal changes**:
  - Remove `systems_to_batch()` call (assume pre-batched input)
  - Update all TensorMap constructions
  - Replace mts operations with tensor operations
  - Update calls to scaler and additive models
- **Dependencies**: All helper methods, scaler, additive models
- **Estimated complexity**: HIGH

### HIGH PRIORITY - Output Construction Methods

**Function**: `_get_output_atomic_predictions()` (Lines 1109-1221)
- **Signature changes**:
  - Input: `systems: List[System]` → `batch: SystemBatch`
  - Return: `Dict[str, TensorMap]` → `Dict[str, ModelOutputData]`
- **Changes needed**:
  - Replace TensorMap construction (line 1196)
  - Replace TensorBlock construction (lines 1182-1195)
  - Replace mts.slice() (line 1205)
  - Update sum_over_atoms() calls (line 1217)
  - Handle component/property labels without Labels type
- **Dependencies**: SystemBatch definition, ModelOutputData definition
- **Estimated complexity**: HIGH

**Function**: `_get_output_features()` (Lines 834-890)
- **Signature changes**:
  - Return: `Dict[str, TensorMap]` → `Dict[str, ModelOutputData]`
  - Input: `sample_labels: Labels` → simplified type
  - Input: `selected_atoms: Optional[Labels]` → tensor indices
- **Changes needed**:
  - Replace TensorMap construction (line 863)
  - Replace mts.slice() (line 881)
  - Update sum_over_atoms() call (line 889)
- **Dependencies**: ModelOutputData definition
- **Estimated complexity**: MEDIUM

**Function**: `_get_output_last_layer_features()` (Lines 930-1017)
- **Signature changes**:
  - Return: `Dict[str, TensorMap]` → `Dict[str, ModelOutputData]`
  - Input: `sample_labels: Labels` → simplified type
  - Input: `selected_atoms: Optional[Labels]` → tensor indices
- **Changes needed**:
  - Replace TensorMap construction (line 986)
  - Replace mts.slice() (line 1005)
  - Update sum_over_atoms() call (line 1014)
- **Dependencies**: ModelOutputData definition
- **Estimated complexity**: MEDIUM

**Function**: `_get_cutoff_stats()` (Lines 801-832)
- **Signature changes**:
  - Return: `TensorMap` → `ModelOutputData`
  - Input: `sample_labels: Labels` → simplified type
  - Input: `selected_atoms: Optional[Labels]` → tensor indices
- **Changes needed**:
  - Replace TensorMap construction (line 813)
  - Replace mts.slice() (line 829)
  - Replace mts.mean_over_samples() (line 831)
- **Dependencies**: ModelOutputData definition
- **Estimated complexity**: LOW

### MEDIUM PRIORITY - Support Methods

**Function**: `_calculate_long_range_features()` (Line 770+)
- **Signature changes**:
  - Input: `systems: List[System]` → `batch: SystemBatch`
- **Changes needed**:
  - Update to extract required data from SystemBatch
  - Pass appropriate tensors to long_range_featurizer
- **Dependencies**: SystemBatch definition
- **Estimated complexity**: MEDIUM

**Function**: `_calculate_atomic_predictions()` (Lines 1019-1107)
- **Signature changes**: None (internal method, works with tensors)
- **Changes needed**: None (already tensor-based)
- **Dependencies**: None
- **Estimated complexity**: NONE

**Function**: `_calculate_features()` (Lines 632+)
- **Signature changes**: None (already tensor-based)
- **Changes needed**: None
- **Dependencies**: None
- **Estimated complexity**: NONE

**Function**: `_calculate_last_layer_features()` (Lines 892+)
- **Signature changes**: None (already tensor-based)
- **Changes needed**: None
- **Dependencies**: None
- **Estimated complexity**: NONE

### LOW PRIORITY - Setup/Configuration Methods

**Function**: `_add_output()` (Lines 1304-1407)
- **Signature changes**: None
- **Changes needed**:
  - Update label storage to use simpler types
  - Remove Labels construction from target_info.layout
  - Extract values/names from Labels and store separately
- **Dependencies**: None (called during initialization)
- **Estimated complexity**: MEDIUM

**Function**: `_move_labels_to_device()` (Lines 1409-1426)
- **Signature changes**: None
- **Changes needed**:
  - Update to move new label storage format to device
  - Replace Labels.to(device) with tensor operations
- **Dependencies**: Updated _add_output() implementation
- **Estimated complexity**: LOW

**Function**: `restart()` (Lines 258-302)
- **Signature changes**: None
- **Changes needed**: None (already uses dataset_info)
- **Dependencies**: None
- **Estimated complexity**: NONE

**Function**: `supported_outputs()` (Lines 255-256)
- **Signature changes**: None
- **Changes needed**: None
- **Dependencies**: None
- **Estimated complexity**: NONE

**Function**: `requested_neighbor_lists()` (Lines 304-305)
- **Signature changes**: None
- **Changes needed**: None
- **Dependencies**: None
- **Estimated complexity**: NONE

### EXTERNAL - Functions Outside Model Class

**Function**: `process_non_conservative_stress()` (Lines 1463+)
- **Signature changes**:
  - Input: `systems: List[System]` → `batch: SystemBatch`
- **Changes needed**:
  - Extract cell/volume information from SystemBatch
  - Update system_indices handling
- **Dependencies**: SystemBatch definition
- **Estimated complexity**: LOW

**Function**: `get_last_layer_features_name()` (Lines 1497-1505)
- **Changes needed**: None (pure string manipulation)
- **Dependencies**: None
- **Estimated complexity**: NONE

**Function**: `should_compute_last_layer_features()` (Lines 1508-1523)
- **Changes needed**: None (pure logic)
- **Dependencies**: None
- **Estimated complexity**: NONE

## Refactoring Order

### Step 1: Define New Data Structures (BLOCKING)
1. Create `SystemBatch` dataclass
2. Create `ModelOutputData` dataclass
3. Create helper functions for tensor operations (slice, sum, mean)

### Step 2: Update Low-Level Support Methods
1. Modify `_move_labels_to_device()` for new label format
2. Modify `_add_output()` to store simplified labels
3. Modify `process_non_conservative_stress()` to use SystemBatch

### Step 3: Update Output Construction Methods
1. Modify `_get_cutoff_stats()` - simplest TensorMap constructor
2. Modify `_get_output_features()` - single block case
3. Modify `_get_output_last_layer_features()` - auxiliary outputs
4. Modify `_get_output_atomic_predictions()` - multi-block case (most complex)

### Step 4: Update Main Forward Method
1. Modify `_calculate_long_range_features()` signature
2. Update `forward()` signature and body
3. Update scaler/additive model calls (may require coordination)

### Step 5: Testing and Validation
1. Test each output type independently
2. Test with/without selected_atoms
3. Test per-atom vs per-structure outputs
4. Test training vs evaluation modes
5. Test with long-range features enabled
6. Test with additive models

## Tricky Parts and Special Attention Needed

### 1. Multi-Block TensorMap Construction
**Location**: `_get_output_atomic_predictions()` lines 1181-1199
**Issue**: Complex iteration over keys, shapes, components, properties
**Solution**: Need clear mapping from block indices to metadata
**Risk**: HIGH - incorrect block ordering will break downstream code

### 2. Sparse TensorMap Addition
**Location**: `forward()` lines 593-617
**Issue**: Manual block-by-block addition with key matching
**Solution**: Implement equivalent sparse tensor addition
**Risk**: MEDIUM - need to handle missing keys correctly

### 3. Selected Atoms Slicing
**Location**: Multiple sites (lines 829, 881, 1005, 1205)
**Issue**: metatensor Labels used for selection
**Solution**: Convert to integer indices for tensor indexing
**Risk**: MEDIUM - need to maintain consistency with Labels semantics

### 4. sum_over_atoms() Replacement
**Location**: Lines 889, 1014, 1217
**Issue**: Function likely uses metatensor operations internally
**Solution**: Implement scatter_add or segment_sum for reduction
**Risk**: MEDIUM - need to handle multiple blocks correctly

### 5. Label Device Management
**Location**: Lines 1409-1426
**Issue**: Labels must be on correct device
**Solution**: Store label values as tensors, move with model
**Risk**: LOW - straightforward tensor operation

### 6. Atomic Basis Sparsification
**Location**: Lines 619-628
**Issue**: Post-processing adds key dimensions
**Solution**: May need to adapt function or replicate logic
**Risk**: MEDIUM - depends on target_info.layout structure

### 7. Component/Property Label Iteration
**Location**: Lines 1188-1194
**Issue**: Zip over multiple label lists with strict=True
**Solution**: Maintain parallel lists or use structured storage
**Risk**: LOW - but requires careful bookkeeping

### 8. Long-Range Feature Integration
**Location**: Lines 492-499
**Issue**: Long-range module may use System directly
**Solution**: Extract required data from SystemBatch
**Risk**: MEDIUM - depends on long_range_featurizer interface

## Dependencies on External Code

### Critical Dependencies (must be coordinated)
1. **Scaler** (line 566): Takes systems and TensorMaps
2. **Additive Models** (lines 578-617): Take systems, return TensorMaps
3. **sparsify_atomic_basis_target** (line 623): Takes systems and TensorMaps
4. **sum_over_atoms utility** (lines 889, 1014, 1217): Operates on TensorMaps

### Optional Dependencies (can be isolated)
1. **LongRangeFeaturizer** (lines 492-499): Takes systems
2. **systems_to_batch** (line 444): Converts systems to tensors

## Testing Strategy

### Unit Tests Needed
1. Test each output method independently with mock data
2. Test per-atom vs per-structure reduction
3. Test selected_atoms filtering
4. Test multi-block outputs
5. Test single-block outputs
6. Test label device movement

### Integration Tests Needed
1. Test full forward pass with simple inputs
2. Test with real dataset targets
3. Test training mode vs evaluation mode
4. Test with all additive models enabled
5. Test restart functionality
6. Test checkpoint loading

### Validation Tests
1. Compare outputs with original implementation
2. Verify gradient flow through new code
3. Verify memory usage comparable to original
4. Verify performance comparable to original

## Estimated Effort

### Time Estimates
- Data structure definition: 2 hours
- Support method updates: 4 hours
- Output construction methods: 8 hours
- Main forward method: 6 hours
- Testing and validation: 8 hours
- **Total: ~28 hours**

### Risk Assessment
- **High risk**: Multi-block TensorMap replacement
- **Medium risk**: External dependency coordination
- **Low risk**: Internal tensor operations

## Success Criteria

1. Model forward pass produces equivalent outputs to original
2. Gradients flow correctly through all paths
3. All tests pass with new implementation
4. No metatensor imports in model.py (except maybe for typing)
5. No metatomic imports in model.py (except for typing)
6. Code is cleaner and more maintainable
7. Performance is comparable or better

## Next Steps

1. Review this plan with team
2. Define and implement new data structures
3. Update methods in order specified above
4. Add comprehensive tests at each step
5. Validate against original implementation
6. Document changes and migration guide
