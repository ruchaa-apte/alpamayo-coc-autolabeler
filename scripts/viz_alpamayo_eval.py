# SPDX-License-Identifier: Apache-2.0
"""Montage GT vs Alpamayo-predicted trajectories for every evaluated keyframe.

Reads the per-segment prediction JSONs in --pred-dir (from run_alpamayo_on_tartandrive.py),
recomputes GT future in the ego frame at t0 (same full-rotation transform as the adapter),
and writes one montage PNG per meta-action (grid of GT vs pred overlays).

Run in the alpamayo1.5 venv (needs scipy/matplotlib + the adapter).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tartandrive_to_alpamayo import _load_egomotion, _interp_pose  # noqa: E402


def gt_future_xy(egomotion_zip, clip_id, t0_us, n=64, dt=0.1):
    ts, xyz, quat = _load_egomotion(egomotion_zip, clip_id)
    fut_us = t0_us + (np.arange(1, n + 1) * dt * 1e6)
    fut_xyz, _ = _interp_pose(ts, xyz, quat, fut_us)
    t0_xyz, t0_rot = _interp_pose(ts, xyz, quat, np.array([float(t0_us)]))
    local = t0_rot[0].inv().apply(fut_xyz - t0_xyz[0])  # (n,3) ego frame at t0
    return local[:, :2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--egomotion-zip", default="data/offroad/labels/egomotion/egomotion.chunk_0000.zip")
    ap.add_argument("--out-dir", default=None, help="default: <pred-dir>/viz")
    ap.add_argument("--cols", type=int, default=5)
    a = ap.parse_args()
    out_dir = a.out_dir or os.path.join(a.pred_dir, "viz")
    os.makedirs(out_dir, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_action = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.pred_dir, "*_*.json"))):
        if f.endswith("_aggregate.json"):
            continue
        d = json.load(open(f))
        by_action[d.get("meta_action") or "unknown"].append(d)

    made = []
    for action, preds in sorted(by_action.items()):
        n = len(preds)
        cols = min(a.cols, n)
        rows = math.ceil(n / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), squeeze=False)
        for i, d in enumerate(preds):
            ax = axes[i // cols][i % cols]
            pred = np.array(d["waypoints"])  # (64,2) ego frame
            try:
                gt = gt_future_xy(a.egomotion_zip, d["clip_id"], int(d["t0_us"]), len(pred), d.get("dt_s", 0.1))
                ax.plot(gt[:, 1], gt[:, 0], "g-", lw=1.3, label="GT")
            except Exception as e:
                ax.set_title(f"GT err\n{e!r}"[:40], fontsize=6)
            ax.plot(pred[:, 1], pred[:, 0], "r-", lw=1.0, label="pred")
            ax.scatter([0], [0], c="k", marker="^", s=18)
            ax.set_title(f"ADE {d.get('minADE_m', float('nan')):.1f} m", fontsize=7)
            ax.invert_xaxis(); ax.set_aspect("equal", "datalim")
            ax.tick_params(labelsize=5)
        for j in range(n, rows * cols):
            axes[j // cols][j % cols].axis("off")
        fig.suptitle(f"{action}  (n={n})  — GT (green) vs Alpamayo (red), ego frame @ t0", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        out = os.path.join(out_dir, f"montage_{action}.png")
        fig.savefig(out, dpi=110); plt.close(fig)
        made.append((action, n, out))
        print(f"  {action:20s} n={n:3d} -> {out}")
    print(f"\n{sum(n for _,n,_ in made)} segments across {len(made)} meta-actions -> {out_dir}")


if __name__ == "__main__":
    main()
