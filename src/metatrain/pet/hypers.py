# jiahang (TODO): hypers a bit confusing in the usage.

model_hypers = {
    "cutoff": 4.5,
    # Cutoff radius for neighbor search.
    # Larger values capture longer-range interactions but increase cost.

    "num_neighbors_adaptive": None,
    # Target number of neighbors for adaptive cutoff.
    # If None, use a fixed cutoff for all atoms.

    "adaptive_cutoff_method": "solver",
    # Method for computing adaptive cutoffs:
    # - "grid": probe-grid approximation (legacy)
    # - "solver": Newton-bisection root finder (recommended)

    "cutoff_function": "Bump",
    # Smoothing function at the cutoff boundary.
    # Options: "Cosine", "Bump"

    "cutoff_width": 0.5,
    # Width of the cutoff smoothing region

    "d_pet": 128,
    # Edge feature dimension.
    # Main width parameter controlling model capacity.

    "d_head": 128,
    # Attention head dimension

    "d_node": 256,
    # Node feature dimension

    "d_feedforward": 256,
    # Feedforward network hidden dimension

    "num_heads": 8,
    # Number of attention heads

    "num_attention_layers": 2,
    # Number of transformer attention layers per GNN layer

    "num_gnn_layers": 2,
    # Number of graph message-passing layers

    "normalization": "RMSNorm",
    # Layer normalization type.
    # Options: "RMSNorm", "LayerNorm"

    "activation": "SwiGLU",
    # Activation function.
    # Options: "SiLU", "SwiGLU"

    "attention_temperature": 1.0,
    # Temperature scaling applied to attention scores

    "transformer_type": "PreLN",
    # Transformer architecture:
    # - "PreLN": LayerNorm before attention
    # - "PostLN": LayerNorm after attention

    "featurizer_type": "feedforward",
    # Featurizer implementation:
    # - "residual": original PET featurizer
    # - "feedforward": modern version with bidirectional feature flow

    # Removed fields:
    # "zbl"          -> removed
    # "long_range"   -> removed
}


trainer_hypers = {
    "distributed": False,
    # Whether to use distributed training

    "distributed_port": 39591,
    # Port for distributed communication among processes

    "batch_size": 16,
    "validation_batch_size": 16,
    # Number of samples per batch. Larger batches are faster but use more memory.

    "num_epochs": 1000,
    # Number of epochs

    "warmup_fraction": 0.01,
    # Fraction of training steps used for learning rate warmup

    "learning_rate": 1e-4,
    # Learning rate

    "restart_lr": None,
    # Learning rate when restarting from a checkpoint.
    # If None, continue scheduler state from checkpoint.

    "weight_decay": None,

    "log_interval": 1,
    # Interval (epochs) for logging training metrics

    "checkpoint_interval": None,
    # Interval (steps) for validation/checkpointing within an epoch.
    # If None, only validate/checkpoint at end of each epoch.

    "use_validation": True,
    # Whether to use validation if a validation set is available
    "target_normalizer": {
        "atomic_baseline": {},
        "fixed_scaling_weights": {
            "energy": None,
            "forces": None,
            "stress": None
        },
    },
    
    # Per-target atomic baselines.
    # Example:
    # {"energy": {1: -0.5, 6: -10.0}}
    # {"energy": -5.0}
    # {"mtt:dos": 0.0}
    #
    # Baselines are subtracted during training and added back during inference.

    "scale_targets": True,
    # Normalize targets to unit standard deviation during training

    
    # Fixed weights passed to Scaler.train_model(..., fixed_weights=...)

    "per_structure_targets": [],
    # Targets to compute per-structure losses/errors on

    "num_workers": 0,
    # Number of dataloader workers. Auto-selected if None.

    "log_mae": True,
    # Log MAE in addition to RMSE

    "log_separate_blocks": False,
    # Log per-block errors

    "grad_clip_norm": 1.0,
    # Maximum gradient norm

    "loss": {
        "energy": {
            "weight": 1.0,
            "delta": 0.015,
        },
        "forces": {
            "weight": 1.0,
            "delta": 0.04,
        },
        "stress": {
            "weight": 1.0,
            "delta": 0.03,
        },
        "non_conservative_forces": {
            "weight": 0.01,
            "delta": 0.010,
        },
        "non_conservative_stress": {
            "weight": 0.001,
            "delta": 0.005,
        },
    },

    "batch_atom_bounds": [None, None],
    # [min_atoms, max_atoms]
    # Skip batches whose atom counts fall outside these bounds.

    "max_atoms_per_batch": None,
    # If set, use atom-count packing instead of fixed batch_size.
    # Only supported with MemmapDataset.

    "min_atoms_per_batch": 0,
    # Minimum atom count required when max_atoms_per_batch is used

    "finetune": {
        "read_from": None,
        "method": "full",
        "config": {},
        "inherit_heads": {},
    },
    # Fine-tuning configuration

    "checkpoint_dir": "./outputs",
    "targets": ["energy", "forces", "stress", "non_conservative_forces", "non_conservative_stress"],
}

data_hypers = {
    "read_from": None
}

envs = {
    "world_size": 1,
    "rank": 0,
}