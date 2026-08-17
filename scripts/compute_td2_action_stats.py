# SPDX-License-Identifier: Apache-2.0
"""Compute TartanDrive 2.0 action-space normalization statistics.

Runs the unicycle kinematic converter (traj_to_action) over all training
keyframes with identity normalization (mean=0, std=1) to get raw physical
accel (m/s²) and curvature (m⁻¹) values, then computes dataset-specific
mean, std, and percentile bounds.

Results are printed and written to data/td2_sft/action_stats.json.

Run in the alpamayo1_5_sft venv:
    /raid/home/ruchaa/projects/alpamayo-recipes/recipes/alpamayo1_5_sft/a1_5_sft/bin/python \
        scripts/compute_td2_action_stats.py
"""
from __future__ import annotations

import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from td2_loader import load_td2_for_alpamayo  # noqa: E402

_COC     = "/raid/home/ruchaa/projects/alpamayo-coc-autolabeler"
_RECIPES = "/raid/home/ruchaa/projects/alpamayo-recipes/recipes/alpamayo1_5_sft"
sys.path.insert(0, _RECIPES)

TRAIN_EXAMPLES = f"{_COC}/data/td2_sft/train_examples.json"
RUNS_ROOT      = f"{_COC}/data/tartandrive"
OUT_PATH       = f"{_COC}/data/td2_sft/action_stats.json"


def main():
    import torch
    from alpamayo_r1.action_space.unicycle_accel_curvature import (
        UnicycleAccelCurvatureActionSpace,
    )

    # Identity normalization — gives raw physical units
    action_space = UnicycleAccelCurvatureActionSpace(
        accel_mean=0.0, accel_std=1.0,
        curvature_mean=0.0, curvature_std=1.0,
        accel_bounds=(-100.0, 100.0),
        curvature_bounds=(-100.0, 100.0),
        dt=0.1, n_waypoints=64,
    )

    with open(TRAIN_EXAMPLES) as f:
        examples = json.load(f)

    all_accel, all_kappa = [], []
    skipped = 0
    MAX_PHYSICAL_KAPPA = 5.0   # >5 m⁻¹ = radius <0.2m — GPS glitch
    MAX_PHYSICAL_ACCEL = 30.0  # >30 m/s² = 3g — GPS glitch

    print(f"Processing {len(examples)} training examples …")

    for i, ex in enumerate(examples):
        clip_id, t0_us = ex["clip_id"], ex["t0_us"]
        try:
            data = load_td2_for_alpamayo(clip_id, t0_us, RUNS_ROOT)
        except Exception:
            skipped += 1
            continue

        h_xyz = data["ego_history_xyz"].squeeze(0)
        h_rot = data["ego_history_rot"].squeeze(0)
        f_xyz = data["ego_future_xyz"].squeeze(0)
        f_rot = data["ego_future_rot"].squeeze(0)

        try:
            action = action_space.traj_to_action(
                traj_history_xyz=h_xyz, traj_history_rot=h_rot,
                traj_future_xyz=f_xyz,  traj_future_rot=f_rot,
            )  # (1, 64, 2) in raw physical units
        except Exception:
            skipped += 1
            continue

        accel = action[0, :, 0].numpy()
        kappa = action[0, :, 1].numpy()

        # Skip GPS-glitch samples
        if np.abs(accel).max() > MAX_PHYSICAL_ACCEL or np.abs(kappa).max() > MAX_PHYSICAL_KAPPA:
            skipped += 1
            continue

        all_accel.append(accel)
        all_kappa.append(kappa)

        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(examples)} done, {skipped} skipped so far")

    print(f"\nDone. {len(all_accel)} clean samples, {skipped} skipped.")

    accel_flat = np.concatenate(all_accel)
    kappa_flat = np.concatenate(all_kappa)

    def report(vals, name):
        pcts = np.percentile(vals, [0.5, 1, 5, 95, 99, 99.5])
        print(f"\n{name}:")
        print(f"  mean={vals.mean():.6f}  std={vals.std():.6f}")
        print(f"  min={vals.min():.4f}  max={vals.max():.4f}")
        print(f"  p1={pcts[1]:.4f}  p5={pcts[2]:.4f}  p95={pcts[3]:.4f}  p99={pcts[4]:.4f}")
        return pcts

    a_pcts = report(accel_flat, "Acceleration (m/s²)")
    k_pcts = report(kappa_flat, "Curvature (m⁻¹)")

    result = {
        "n_samples":  len(all_accel),
        "n_skipped":  skipped,
        "accel": {
            "mean": float(accel_flat.mean()), "std":  float(accel_flat.std()),
            "min":  float(accel_flat.min()),  "max":  float(accel_flat.max()),
            "p01":  float(a_pcts[1]),         "p99":  float(a_pcts[4]),
        },
        "curvature": {
            "mean": float(kappa_flat.mean()), "std":  float(kappa_flat.std()),
            "min":  float(kappa_flat.min()),  "max":  float(kappa_flat.max()),
            "p01":  float(k_pcts[1]),         "p99":  float(k_pcts[4]),
        },
        "pai_reference": {
            "accel_mean": 0.02902694707164455, "accel_std": 0.6810426736454882,
            "curvature_mean": 0.0002692167976330542, "curvature_std": 0.026148280660833106,
            "accel_bounds": [-9.8, 9.8], "curvature_bounds": [-0.33, 0.33],
        },
    }

    print(f"\n{'='*60}")
    print("Recommended config values for TartanDrive 2.0:")
    print(f"  accel_mean      = {result['accel']['mean']:.6f}")
    print(f"  accel_std       = {result['accel']['std']:.6f}")
    print(f"  curvature_mean  = {result['curvature']['mean']:.6f}")
    print(f"  curvature_std   = {result['curvature']['std']:.6f}")
    print(f"  accel_bounds    = [{result['accel']['p01']:.3f}, {result['accel']['p99']:.3f}]  (p1/p99)")
    print(f"  curvature_bounds= [{result['curvature']['p01']:.4f}, {result['curvature']['p99']:.4f}]  (p1/p99)")
    print(f"\nPAI reference:")
    p = result["pai_reference"]
    print(f"  accel_mean={p['accel_mean']:.5f}  accel_std={p['accel_std']:.5f}")
    print(f"  curvature_mean={p['curvature_mean']:.8f}  curvature_std={p['curvature_std']:.5f}")

    with open(OUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
