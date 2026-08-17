# SPDX-License-Identifier: Apache-2.0
"""Compare a predicted ego trajectory (e.g. Alpamayo) against ground-truth.

GT comes from a clip's egomotion (the PAI/off-road egomotion zip we generate):
world poses are transformed into the EGO FRAME AT t0 (x forward, y left), then
resampled to the prediction's waypoint times, and scored with ADE/FDE and a
longitudinal/lateral/heading breakdown.

Prediction format (single mode, ego frame at t0), JSON:
    {
      "clip_id": "<clip>",
      "t0_us":   12600000,         # prediction time, clip-relative microseconds
      "dt_s":    0.5,              # waypoint spacing (seconds)
      "waypoints": [[x1,y1], ...]  # meters, x=forward y=left; pt i at t0+(i+1)*dt
                                   # optional 3rd col = yaw (rad) for heading error
    }

Usage:
    # real prediction
    python scripts/compare_trajectories.py --pred-json pred.json \
        --egomotion-zip data/offroad/labels/egomotion/egomotion.chunk_0000.zip
    # demo (fabricate a constant-velocity 'prediction' from GT to test the harness)
    python scripts/compare_trajectories.py --demo \
        --clip-id slag_heap_2023-09-14-12-23-05_000 --t0-us 6000000 \
        --egomotion-zip data/offroad/labels/egomotion/egomotion.chunk_0000.zip
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile

import numpy as np
import pandas as pd


def _yaw_from_quat(qx, qy, qz, qw):
    return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))


def load_clip_egomotion(zip_path: str, clip_id: str) -> pd.DataFrame:
    """Load one clip's egomotion (timestamp us, x, y, yaw, speed) from the zip."""
    with zipfile.ZipFile(zip_path) as zf:
        member = f"{clip_id}.egomotion.parquet"
        if member not in zf.namelist():
            raise SystemExit(f"{member} not in {zip_path}")
        df = pd.read_parquet(io.BytesIO(zf.read(member)))
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["yaw"] = _yaw_from_quat(df.qx.to_numpy(), df.qy.to_numpy(), df.qz.to_numpy(), df.qw.to_numpy())
    df["yaw_unwrap"] = np.unwrap(df["yaw"].to_numpy())
    df["speed"] = np.hypot(df.vx.to_numpy(), df.vy.to_numpy())
    return df


def gt_future_in_ego_frame(df: pd.DataFrame, t0_us: int, times_us: np.ndarray) -> np.ndarray:
    """Return GT (x_fwd, y_left) at the given absolute clip-times, in ego frame at t0."""
    t = df["timestamp"].to_numpy(float)
    x0 = np.interp(t0_us, t, df["x"].to_numpy())
    y0 = np.interp(t0_us, t, df["y"].to_numpy())
    yaw0 = np.interp(t0_us, t, df["yaw_unwrap"].to_numpy())
    xw = np.interp(times_us, t, df["x"].to_numpy())
    yw = np.interp(times_us, t, df["y"].to_numpy())
    dx, dy = xw - x0, yw - y0
    c, s = np.cos(yaw0), np.sin(yaw0)
    x_fwd = c * dx + s * dy
    y_left = -s * dx + c * dy
    return np.stack([x_fwd, y_left], axis=1)


def metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """ADE/FDE + longitudinal/lateral breakdown. pred/gt: (H,2) in ego frame."""
    d = np.linalg.norm(pred - gt, axis=1)
    lon = pred[:, 0] - gt[:, 0]   # forward error
    lat = pred[:, 1] - gt[:, 1]   # left error
    return {
        "horizon_steps": int(len(d)),
        "ADE_m": float(d.mean()),
        "FDE_m": float(d[-1]),
        "lon_RMSE_m": float(np.sqrt(np.mean(lon**2))),
        "lat_RMSE_m": float(np.sqrt(np.mean(lat**2))),
        "max_err_m": float(d.max()),
    }


def maybe_plot(pred, gt, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("(matplotlib unavailable; skipping plot)")
        return
    plt.figure(figsize=(5, 6))
    plt.plot(gt[:, 1], gt[:, 0], "g-o", ms=3, label="GT")
    plt.plot(pred[:, 1], pred[:, 0], "r-x", ms=4, label="pred")
    plt.scatter([0], [0], c="k", marker="^", s=60, label="ego @ t0")
    plt.gca().invert_xaxis()  # y=left -> left on left
    plt.axis("equal"); plt.xlabel("left (m)"); plt.ylabel("forward (m)")
    plt.legend(); plt.title("Ego-frame trajectory: pred vs GT"); plt.grid(True, alpha=.3)
    plt.tight_layout(); plt.savefig(out_png, dpi=110)
    print(f"plot -> {out_png}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--egomotion-zip", required=True)
    ap.add_argument("--pred-json", help="Alpamayo prediction JSON (see header).")
    ap.add_argument("--demo", action="store_true", help="Fabricate a constant-velocity pred from GT.")
    ap.add_argument("--clip-id", help="(demo) clip id")
    ap.add_argument("--t0-us", type=int, help="(demo) prediction time, clip-relative us")
    ap.add_argument("--dt-s", type=float, default=0.5, help="(demo) waypoint spacing")
    ap.add_argument("--horizon-s", type=float, default=5.0, help="(demo) horizon")
    ap.add_argument("--out-png", default="data/offroad_viz/traj_compare.png")
    args = ap.parse_args()

    if args.demo:
        clip_id, t0_us, dt_s, H = args.clip_id, args.t0_us, args.dt_s, args.horizon_s
        n = int(round(H / dt_s))
        df = load_clip_egomotion(args.egomotion_zip, clip_id)
        times = t0_us + (np.arange(1, n + 1) * dt_s * 1e6)
        gt = gt_future_in_ego_frame(df, t0_us, times)
        # constant-velocity baseline 'prediction': ego goes straight forward at speed(t0)
        t = df["timestamp"].to_numpy(float)
        spd0 = float(np.interp(t0_us, t, df["speed"].to_numpy()))
        steps = np.arange(1, n + 1) * dt_s
        pred = np.stack([spd0 * steps, np.zeros(n)], axis=1)
        print(f"[DEMO] clip={clip_id} t0={t0_us}us speed0={spd0:.2f} m/s  (pred=const-vel straight)")
    else:
        if not args.pred_json:
            raise SystemExit("provide --pred-json or use --demo")
        p = json.load(open(args.pred_json))
        clip_id, t0_us, dt_s = p["clip_id"], int(p["t0_us"]), float(p["dt_s"])
        wp = np.asarray(p["waypoints"], dtype=float)
        pred = wp[:, :2]
        df = load_clip_egomotion(args.egomotion_zip, clip_id)
        times = t0_us + (np.arange(1, len(pred) + 1) * dt_s * 1e6)
        gt = gt_future_in_ego_frame(df, t0_us, times)

    m = metrics(pred, gt)
    print("=== trajectory comparison (ego frame at t0) ===")
    for k, v in m.items():
        print(f"  {k}: {v}")
    maybe_plot(pred, gt, args.out_png)


if __name__ == "__main__":
    main()
