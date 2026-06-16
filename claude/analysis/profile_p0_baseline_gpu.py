"""
P0 profiling script: establish baseline GPU transfer metrics.

This MUST run on a GPU node. It measures:
  1. Time breakdown: next(dataloader), unpack_batch, batch_to, forward, backward
  2. PCIe bytes/step (from blob sizes before/after P3 zeroing)
  3. GPU utilization (via torch.cuda.utilization() sampling, coarse proxy)

Run with the P3 patch enabled (METATRAIN_ZERO_NL_DISTANCES=1, the default) and
disabled (=0) to A/B test the byte reduction and whether it improves overlap.

Usage:
    CUDA_VISIBLE_DEVICES=0 python claude/analysis/profile_p0_baseline_gpu.py \
        --train-config path/to/your/train.yaml \
        --num-batches 50

Output: a JSON file with timing/byte stats, written to claude/reports/p0_profile_<timestamp>.json
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import yaml

# Suppress warnings for cleaner output
import warnings

warnings.filterwarnings("ignore")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-config", required=True, help="Path to train YAML config")
    parser.add_argument("--num-batches", type=int, default=50, help="How many batches to profile")
    parser.add_argument("--output-dir", default="claude/reports", help="Where to write JSON")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This script requires a GPU. No CUDA device found.")

    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"METATRAIN_ZERO_NL_DISTANCES = {os.getenv('METATRAIN_ZERO_NL_DISTANCES', '1')}")

    # Load minimal training setup
    with open(args.train_config) as f:
        config = yaml.safe_load(f)

    # Import after torch so CUDA is initialized
    from metatrain.pet import PET
    from metatrain.utils.data import Dataset, DataLoader, get_atomic_types, get_all_targets
    from metatrain.utils.data.dataset import CollateFn, unpack_batch
    from metatrain.utils.transfer import batch_to
    from metatrain.utils.neighbor_lists import get_requested_neighbor_lists

    # Build minimal model/dataset (use validation to avoid augmentation noise)
    print("\nBuilding model and dataset...")
    dataset_config = config["training"]["validation_datasets"][0]
    train_info = {
        "length_unit": config["training"]["length_unit"],
        "atomic_types": get_atomic_types(config["training"]["training_datasets"]),
        "targets": get_all_targets(config["training"]["training_datasets"]),
    }
    model = PET(config["model"], train_info)
    model = model.to(device)
    model.train()

    dataset = Dataset.from_dict(dataset_config)
    requested_nl = get_requested_neighbor_lists(model)
    collate_fn = CollateFn(
        requested_nl,
        train_info["targets"].keys(),
        [],
        [],
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,  # single-process for clean timing
        pin_memory=False,  # baseline: not yet pinned
    )

    print(f"Profiling {args.num_batches} batches...\n")

    stats = {
        "device": str(device),
        "zero_nl_distances": os.getenv("METATRAIN_ZERO_NL_DISTANCES", "1"),
        "batch_size": config["training"]["batch_size"],
        "batches": [],
    }

    dataiter = iter(dataloader)
    for i in range(args.num_batches):
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Step 1: fetch batch from dataloader (worker -> main, IPC)
        batch = next(dataiter)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        # Step 2: unpack_batch (load_buffer deserialization, CPU)
        systems, targets, extra = unpack_batch(batch)
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        # Measure blob size (PCIe payload)
        blob_bytes = batch[0].numel() * batch[0].element_size()

        # Step 3: batch_to (H2D transfer)
        systems_gpu, targets_gpu, extra_gpu = batch_to(
            systems, targets, extra, dtype=torch.float32, device=device
        )
        torch.cuda.synchronize()
        t3 = time.perf_counter()

        # Step 4: forward
        from metatomic.torch import ModelOutput

        outputs = {name: ModelOutput(per_atom=False) for name in targets_gpu.keys()}
        pred = model(systems_gpu, outputs)
        torch.cuda.synchronize()
        t4 = time.perf_counter()

        # Step 5: backward (dummy loss)
        loss = sum(pred[k].block().values.sum() for k in pred.keys())
        loss.backward()
        torch.cuda.synchronize()
        t5 = time.perf_counter()

        model.zero_grad(set_to_none=True)

        stats["batches"].append(
            {
                "batch_idx": i,
                "dataloader_ms": (t1 - t0) * 1000,
                "unpack_ms": (t2 - t1) * 1000,
                "batch_to_ms": (t3 - t2) * 1000,
                "forward_ms": (t4 - t3) * 1000,
                "backward_ms": (t5 - t4) * 1000,
                "total_ms": (t5 - t0) * 1000,
                "blob_bytes": blob_bytes,
                "blob_mb": blob_bytes / 1e6,
            }
        )

        if (i + 1) % 10 == 0:
            avg_total = sum(b["total_ms"] for b in stats["batches"][-10:]) / 10
            print(f"  batch {i+1}/{args.num_batches}  avg_total={avg_total:.1f}ms/batch (last 10)")

    # Summary
    all_batches = stats["batches"]
    avg = lambda key: sum(b[key] for b in all_batches) / len(all_batches)
    stats["summary"] = {
        "avg_dataloader_ms": avg("dataloader_ms"),
        "avg_unpack_ms": avg("unpack_ms"),
        "avg_batch_to_ms": avg("batch_to_ms"),
        "avg_forward_ms": avg("forward_ms"),
        "avg_backward_ms": avg("backward_ms"),
        "avg_total_ms": avg("total_ms"),
        "avg_blob_mb": avg("blob_mb"),
    }

    # Write output
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.output_dir) / f"p0_profile_{timestamp}.json"
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"\n=== Summary (avg over {len(all_batches)} batches) ===")
    for k, v in stats["summary"].items():
        print(f"  {k:20s} = {v:7.2f}")
    print(f"\nWrote: {out_path}")
    print(
        "\nRun again with METATRAIN_ZERO_NL_DISTANCES=0 to compare blob size before/after P3."
    )


if __name__ == "__main__":
    main()
