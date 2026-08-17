# SPDX-License-Identifier: Apache-2.0
"""Create trajectory-on-video overlay clips for the TD2 SFT deck.

Projects GT / OOTB / Phase-1 / Phase-2 ego-frame waypoints directly onto
camera frames using estimated MultiSense SL 120° intrinsics.

Usage (3 parallel shards):
    python scripts/make_overlay_videos.py --shard 0 --total-shards 3
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile, shutil
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── paths ──────────────────────────────────────────────────────────────────────
VAL_JSON  = "data/td2_sft/val_examples_clean.json"
RUNS_ROOT = Path("data/tartandrive")
OOTB_DIR  = Path("data/td2_ootb_waypoints")
S1_DIR    = Path("data/td2_sft_v3_stage1_eval")
S2_DIR    = Path("data/td2_sft_stage2_long_eval")   # unused — kept for compat
OUT_DIR   = Path("docs/td2_v3_deck/videos_overlay")

PRE_S  = 3.0   # seconds of history before t0
POST_S = 1.5   # seconds after t0
FPS    = 10
OUT_W  = 1024  # keep native resolution

# ── camera parameters (MultiSense SL, 120° horizontal FOV, 1024×544) ──────────
IMG_W, IMG_H = 1024, 544
FOV_H_DEG    = 120.0
FX = IMG_W / (2.0 * np.tan(np.radians(FOV_H_DEG / 2.0)))   # ≈ 295
FY = FX
CX, CY = IMG_W / 2.0, IMG_H / 2.0

# Camera extrinsic: body frame (X=fwd, Y=left, Z=up) → camera frame (X=right, Y=down, Z=fwd)
R_CAM_BODY = np.array([
    [ 0, -1,  0],
    [ 0,  0, -1],
    [ 1,  0,  0],
], dtype=np.float64)

# Camera position in body frame (estimated: 0.5 m fwd, 0 lateral, 1.2 m above body origin)
T_CAM_IN_BODY = np.array([0.5, 0.0, 1.2])

# ── trajectory colors (BGR for OpenCV) ─────────────────────────────────────────
COLORS = {
    "GT":      (100, 220, 120),   # green
    "OOTB":    (196, 208,  95),   # teal
    "Phase 1": ( 84, 180, 255),   # orange
    "Phase 2": (107, 107, 255),   # red
}
LINE_W = 3
DOT_R  = 5


def project(pts_ego: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project Nx3 ego-frame points → Nx2 pixel coordinates + valid mask."""
    pts_cam = (R_CAM_BODY @ (pts_ego - T_CAM_IN_BODY).T).T  # (N,3)
    valid   = pts_cam[:, 2] > 0.3                             # in front of camera
    u = FX * pts_cam[:, 0] / np.maximum(pts_cam[:, 2], 1e-6) + CX
    v = FY * pts_cam[:, 1] / np.maximum(pts_cam[:, 2], 1e-6) + CY
    valid &= (u >= 0) & (u < IMG_W) & (v >= 0) & (v < IMG_H)
    return np.stack([u, v], axis=1).astype(np.int32), valid


def draw_trajectory(frame: np.ndarray, wp: np.ndarray, color: tuple,
                    lw: int = LINE_W, dot_r: int = DOT_R) -> None:
    """Draw projected trajectory in-place on a BGR frame."""
    if wp is None or len(wp) == 0:
        return
    # Add z=0 (ground level in ego frame)
    pts3d = np.hstack([wp, np.zeros((len(wp), 1))])
    px, valid = project(pts3d)
    visible = np.where(valid)[0]
    if len(visible) == 0:
        return
    # Draw line segments between consecutive visible points
    for i in range(len(visible) - 1):
        a, b = visible[i], visible[i + 1]
        if b - a == 1:  # consecutive
            cv2.line(frame, tuple(px[a]), tuple(px[b]), color, lw, cv2.LINE_AA)
    # Dot every 10 waypoints (1 s intervals)
    for i in visible[::10]:
        cv2.circle(frame, tuple(px[i]), dot_r, color, -1, cv2.LINE_AA)
    # Label first visible dot
    first = visible[0]
    cv2.circle(frame, tuple(px[first]), dot_r + 2, color, 2, cv2.LINE_AA)


def draw_legend(frame: np.ndarray, models: list[tuple[str, tuple]]) -> None:
    x0, y0, step = 12, 12, 22
    for label, color in models:
        cv2.rectangle(frame, (x0, y0), (x0 + 18, y0 + 12), color, -1)
        cv2.putText(frame, label, (x0 + 24, y0 + 11),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (232, 238, 247), 1, cv2.LINE_AA)
        y0 += step


def draw_timestamp(frame: np.ndarray, dt_s: float) -> None:
    label = f"t0{dt_s:+.1f}s" if abs(dt_s) > 0.05 else "t0"
    cv2.putText(frame, label, (IMG_W - 80, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 220, 255), 1, cv2.LINE_AA)


def load_wp(d: Path, clip_id: str, t0_us: int) -> np.ndarray | None:
    p = d / f"{clip_id}_{t0_us}.json"
    if not p.exists():
        return None
    r = json.load(open(p))
    wp = r.get("waypoints")
    return np.array(wp, dtype=np.float64) if wp else None


def load_gt(d: Path, clip_id: str, t0_us: int) -> np.ndarray | None:
    p = d / f"{clip_id}_{t0_us}.json"
    if not p.exists():
        return None
    r = json.load(open(p))
    wp = r.get("gt_waypoints")
    return np.array(wp, dtype=np.float64) if wp else None


def make_video(clip_id: str, t0_us: int) -> bool:
    out_path = OUT_DIR / f"{clip_id}_{t0_us}.mp4"
    if out_path.exists():
        return True

    # Load waypoints
    gt_wp   = load_gt(OOTB_DIR, clip_id, t0_us)
    ootb_wp = load_wp(OOTB_DIR, clip_id, t0_us)
    s1_wp   = load_wp(S1_DIR,   clip_id, t0_us)
    s2_wp   = load_wp(S2_DIR,   clip_id, t0_us)

    if gt_wp is None:
        try:
            from td2_loader import load_td2_for_alpamayo
            data = load_td2_for_alpamayo(clip_id, t0_us, str(RUNS_ROOT))
            gt_wp = data["ego_future_xyz"][0, 0, :, :2].numpy()
            gt_wp = np.hstack([gt_wp, np.zeros((len(gt_wp), 1))])[:, :2]
        except Exception:
            pass

    # Camera timestamps + frame window
    img_dir  = RUNS_ROOT / clip_id / "image_left_color"
    gps_ts_f = RUNS_ROOT / clip_id / "gps_odom" / "timestamps.txt"
    img_ts_f = img_dir / "timestamps.txt"
    if not img_ts_f.exists() or not gps_ts_f.exists():
        return False

    gps_ts  = np.loadtxt(gps_ts_f)
    img_ts  = np.loadtxt(img_ts_f)
    t0_unix = gps_ts[0] + t0_us / 1e6

    mask    = (img_ts >= t0_unix - PRE_S) & (img_ts <= t0_unix + POST_S)
    indices = np.where(mask)[0]
    if len(indices) < 4:
        return False

    models = [
        ("GT",       COLORS["GT"],      gt_wp),
        ("OOTB",     COLORS["OOTB"],    ootb_wp),
        ("Stage 1",  COLORS["Phase 1"], s1_wp),
    ]
    legend_items = [(lbl, col) for lbl, col, wp in models if wp is not None]

    tmp_dir = tempfile.mkdtemp(prefix="ov_")
    try:
        for fi, idx in enumerate(indices):
            frame_path = img_dir / f"{int(idx):06d}.png"
            if not frame_path.exists():
                continue

            frame = cv2.imread(str(frame_path))
            if frame is None:
                continue

            t_now = img_ts[idx]
            dt_s  = t_now - t0_unix        # negative = before t0, positive = after

            # Only overlay trajectories at and after t0
            if dt_s >= -0.05:
                # Fade in: first 3 frames after t0 blend in
                alpha = min(1.0, (dt_s + 0.05) / 0.3)
                overlay = frame.copy()

                for label, color, wp in models:
                    if wp is not None:
                        draw_trajectory(overlay, wp, color)

                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                draw_legend(frame, legend_items)

                # Yellow border at t0
                if abs(dt_s) < 0.15:
                    cv2.rectangle(frame, (0, 0), (IMG_W-1, IMG_H-1),
                                  (0, 220, 255), 5)

            draw_timestamp(frame, dt_s)

            out_frame = os.path.join(tmp_dir, f"{fi:05d}.png")
            cv2.imwrite(out_frame, frame)

        result = subprocess.run([
            "ffmpeg", "-y",
            "-framerate", str(FPS),
            "-i", os.path.join(tmp_dir, "%05d.png"),
            "-c:v", "libx264", "-crf", "24", "-preset", "fast",
            "-pix_fmt", "yuv420p",
            str(out_path),
        ], capture_output=True, text=True)
        return result.returncode == 0

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard",        type=int, default=0)
    ap.add_argument("--total-shards", type=int, default=1)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    segs    = json.load(open(VAL_JSON))
    my_segs = [s for i, s in enumerate(segs) if i % args.total_shards == args.shard]
    print(f"Shard {args.shard}/{args.total_shards}: {len(my_segs)} clips")

    ok = skip = 0
    for i, seg in enumerate(my_segs):
        clip_id, t0_us = seg["clip_id"], int(seg["t0_us"])
        if make_video(clip_id, t0_us):
            ok += 1
        else:
            skip += 1
            print(f"  SKIP: {clip_id}@{t0_us//1_000_000}s")
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(my_segs)}] ok={ok} skip={skip}")

    print(f"\nDone: {ok} videos → {OUT_DIR}")


if __name__ == "__main__":
    main()
