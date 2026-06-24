#!/usr/bin/env python3
"""
Test suite for simplified PET model (dict-based, no TensorMap)
These tests are designed for the current simplified version.
"""

import torch
from metatrain.pet.model import PET
from metatrain.pet.minimal_utils import DatasetInfo, TargetInfo

def test_1_import_and_instantiation():
    """Test that model can be imported and instantiated"""
    print("TEST 1: Import and instantiation")

    hypers = {
        'cutoff_radius': 5.0,
        'd_pet': 64,
        'num_heads': 2,
        'num_gnn_layers': 2,
    }

    dataset_info = DatasetInfo(
        atomic_types=[1, 6, 7, 8],
        targets={'energy': TargetInfo(quantity='energy', unit='eV')}
    )

    model = PET(hypers=hypers, dataset_info=dataset_info)
    n_params = sum(p.numel() for p in model.parameters())

    assert n_params > 0, "Model should have parameters"
    assert hasattr(model, 'gnn_layers'), "Model should have GNN layers"
    assert hasattr(model, 'outputs'), "Model should have outputs dict"

    print(f"✅ Model created with {n_params:,} parameters")
    return True

def test_2_model_attributes():
    """Test that model has correct attributes"""
    print("\nTEST 2: Model attributes")

    hypers = {'cutoff_radius': 5.0}
    dataset_info = DatasetInfo(
        atomic_types=[1, 6, 7, 8],
        targets={'energy': TargetInfo(quantity='energy', unit='eV')}
    )

    model = PET(hypers=hypers, dataset_info=dataset_info)

    # Check outputs
    assert 'energy' in model.outputs, "Energy should be in outputs"
    assert model.outputs['energy'].per_atom == False, "Energy is system-level"
    assert model.outputs['forces'].per_atom == True, "Forces are per-atom"
    assert model.outputs['stress'].per_atom == False, "Stress is system-level"

    # Check atomic types
    assert model.atomic_types == [1, 6, 7, 8], "Atomic types should match"

    # Check hyperparameters
    assert model.cutoff == 5.0, "Cutoff should be 5.0"
    assert hasattr(model, 'num_gnn_layers'), "Should have num_gnn_layers"

    print(f"✅ Model outputs: {list(model.outputs.keys())}")
    print(f"✅ Atomic types: {model.atomic_types}")
    return True

def test_3_state_dict():
    """Test state dict operations"""
    print("\nTEST 3: State dict operations")

    hypers = {'cutoff_radius': 5.0, 'd_pet': 64}
    dataset_info = DatasetInfo(
        atomic_types=[1, 6, 7, 8],
        targets={'energy': TargetInfo(quantity='energy', unit='eV')}
    )

    model = PET(hypers=hypers, dataset_info=dataset_info)

    # Get state dict
    state_dict = model.state_dict()
    assert len(state_dict) > 0, "State dict should not be empty"

    # Test loading state dict
    model2 = PET(hypers=hypers, dataset_info=dataset_info)
    model2.load_state_dict(state_dict)

    print(f"✅ State dict has {len(state_dict)} keys")
    print(f"✅ State dict can be loaded into new model")
    return True

def test_4_multiple_targets():
    """Test model with multiple output targets"""
    print("\nTEST 5: Multiple output targets")

    hypers = {'cutoff_radius': 5.0}
    dataset_info = DatasetInfo(
        atomic_types=[1, 6, 7, 8],
        targets={
            'energy': TargetInfo(quantity='energy', unit='eV'),
            'forces': TargetInfo(quantity='forces', unit='eV/Angstrom'),
        }
    )

    model = PET(hypers=hypers, dataset_info=dataset_info)

    # Energy, forces, and stress (stress is added automatically)
    assert len(model.outputs) >= 2, "Should have at least 2 outputs"
    assert 'energy' in model.outputs, "Should have energy output"
    assert 'forces' in model.outputs, "Should have forces output"

    print(f"✅ Model created with {len(model.outputs)} outputs: {list(model.outputs.keys())}")
    return True

def test_5_different_atomic_types():
    """Test model with different atomic type combinations"""
    print("\nTEST 6: Different atomic types")

    # Test with single atomic type
    hypers = {'cutoff_radius': 5.0}
    dataset_info = DatasetInfo(
        atomic_types=[1],  # Just hydrogen
        targets={'energy': TargetInfo(quantity='energy', unit='eV')}
    )
    model1 = PET(hypers=hypers, dataset_info=dataset_info)
    assert model1.atomic_types == [1], "Should have only H"
    print(f"✅ Single atomic type: {model1.atomic_types}")

    # Test with many atomic types
    dataset_info2 = DatasetInfo(
        atomic_types=list(range(1, 19)),  # H to Ar
        targets={'energy': TargetInfo(quantity='energy', unit='eV')}
    )
    model2 = PET(hypers=hypers, dataset_info=dataset_info2)
    assert len(model2.atomic_types) == 18, "Should have 18 atomic types"
    print(f"✅ Multiple atomic types: {len(model2.atomic_types)} types")

    return True

def test_6_hyperparameter_variants():
    """Test different hyperparameter configurations"""
    print("\nTEST 7: Hyperparameter variants")

    dataset_info = DatasetInfo(
        atomic_types=[1, 6, 7, 8],
        targets={'energy': TargetInfo(quantity='energy', unit='eV')}
    )

    # Small model
    hypers_small = {
        'cutoff_radius': 4.0,
        'd_pet': 32,
        'num_heads': 2,
        'num_gnn_layers': 1,
    }
    model_small = PET(hypers=hypers_small, dataset_info=dataset_info)
    n_params_small = sum(p.numel() for p in model_small.parameters())
    print(f"✅ Small model: {n_params_small:,} parameters")

    # Larger model
    hypers_large = {
        'cutoff_radius': 6.0,
        'd_pet': 128,
        'num_heads': 4,
        'num_gnn_layers': 3,
    }
    model_large = PET(hypers=hypers_large, dataset_info=dataset_info)
    n_params_large = sum(p.numel() for p in model_large.parameters())
    print(f"✅ Large model: {n_params_large:,} parameters")

    assert n_params_large > n_params_small, "Large model should have more parameters"
    return True

def main():
    print("="*70)
    print("PET Model Test Suite (Simplified Dict-Based Version)")
    print("="*70)

    tests = [
        test_1_import_and_instantiation,
        test_2_model_attributes,
        test_3_state_dict,
        test_4_multiple_targets,
        test_5_different_atomic_types,
        test_6_hyperparameter_variants,
    ]

    results = []
    for test in tests:
        try:
            success = test()
            results.append((test.__name__, success))
        except Exception as e:
            print(f"❌ FAILED: {e}")
            import traceback
            traceback.print_exc()
            results.append((test.__name__, False))

    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)

    passed = sum(1 for _, success in results if success)
    total = len(results)

    for name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status}: {name}")

    print(f"\n{passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1

if __name__ == "__main__":
    exit(main())
