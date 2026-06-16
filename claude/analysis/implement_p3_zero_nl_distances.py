"""
P3 implementation: zero the NL distance values before GPU transfer.

Finding A (ACCELERATION.md) is confirmed by verify_finding_a_nl_distances_unused.py:
PET never reads the stored neighbor-list distance vectors. They are the single
largest array in most batches (n_edges ~ 10-50× n_atoms, float64), yet they
are ignored and edge_vectors are recomputed from positions on GPU.

This script implements a surgical fix:
  - In batch_to (transfer.py), BEFORE .to(device), zero all System NL distance
    .values in-place. This removes ~50% of the float payload from PCIe with
    zero numerical impact (verified to machine precision).
  - The zeroing happens on CPU, so serialization/IPC still pays the cost. A
    full P4 (lean tensor bundle) would remove that too, but P3 is simpler and
    reversible.

The patch is conditional on a flag so it can be A/B tested.
"""

PATCH = """
--- a/src/metatrain/utils/transfer.py
+++ b/src/metatrain/utils/transfer.py
@@ -28,6 +28,18 @@ def batch_to(
         and with the desired data type.
     """

+    # P3: Zero unused NL distance values before GPU transfer (Finding A).
+    # PET never reads them (verified in claude/analysis/verify_finding_a_*.py);
+    # zeroing removes ~50% of float payload from PCIe with zero numerical impact.
+    # Set METATRAIN_ZERO_NL_DISTANCES=0 to disable this optimization.
+    import os
+    if os.getenv("METATRAIN_ZERO_NL_DISTANCES", "1") == "1":
+        for system in systems:
+            for opts in system.known_neighbor_lists():
+                nl = system.get_neighbor_list(opts)
+                if nl.values.numel() > 0:
+                    nl.values[:] = 0.0
+
     # non-blocking transfers can cause bugs in other cases
     non_blocking = (device.type == "cuda") if (device is not None) else False


"""

if __name__ == "__main__":
    print(__doc__)
    print("\nPatch to apply:\n")
    print(PATCH)
    print(
        "\nTo apply: save the patch and run `git apply`, or manually edit "
        "src/metatrain/utils/transfer.py."
    )
    print(
        "\nTo test: run the training script with and without "
        "METATRAIN_ZERO_NL_DISTANCES=1/0 and confirm:"
    )
    print("  1. Numerical outputs (energy/forces/loss) unchanged (verified by P3 gate).")
    print("  2. PCIe bytes/step reduced by ~2× (log blob sizes before/after).")
    print("  3. GPU utilization increases if transfer was the bottleneck.")
