# SPDX-License-Identifier: Apache-2.0
"""TartanDrive -> Alpamayo 1.5 input adapter.

Drop-in replacement for `alpamayo1_5.load_physical_aiavdataset.load_physical_aiavdataset`:
returns the SAME dict (same keys/shapes/frame-convention) but built from the off-road
data this repo produces (egomotion zip + per-clip front-camera MP4) instead of streaming
the PAI HuggingFace dataset. No `physical_ai_av` dependency.

Frame convention matches Alpamayo exactly — ego frame at t0:
    xyz_local = R_t0^{-1} @ (xyz_world - xyz_t0)
    rot_local = R_t0^{-1} @ R(t)
History = 16 steps @10Hz ending at t0; Future (GT) = 64 steps @10Hz after t0.

Run inside the alpamayo1.5 venv (needs torch/scipy/einops; opencv for decode). Example:
    from tartandrive_to_alpamayo import load_tartandrive_for_alpamayo
    data = load_tartandrive_for_alpamayo("slag_heap_2023-09-14-12-23-05_000", t0_us=6_000_000)
    # then feed data exactly like test_inference.py does
"""
from __future__ import annotations

import io
import zipfile
from typing import Any

import numpy as np
import pandas as pd
import scipy.spatial.transform as spt
import torch
from einops import rearrange

# Match Alpamayo's camera_name_to_index; front_wide = 1 (single-camera off-road).
FRONT_WIDE_INDEX = 1
DEFAULT_EGOMOTION_ZIP = "data/offroad/labels/egomotion/egomotion.chunk_0000.zip"
DEFAULT_VIDEO_DIR = "data/offroad_videos/camera"


def _load_egomotion(egomotion_zip: str, clip_id: str):
    """Return (timestamps_us, xyz[N,3], quat_xyzw[N,4]) for one clip, sorted by time."""
    with zipfile.ZipFile(egomotion_zip) as zf:
        member = f"{clip_id}.egomotion.parquet"
        if member not in zf.namelist():
            raise FileNotFoundError(f"{member} not in {egomotion_zip}")
        df = pd.read_parquet(io.BytesIO(zf.read(member))).sort_values("timestamp")
    ts = df["timestamp"].to_numpy(np.float64)  # clip-relative microseconds
    xyz = df[["x", "y", "z"]].to_numpy(float)
    quat = df[["qx", "qy", "qz", "qw"]].to_numpy(float)  # scipy order [x,y,z,w]
    return ts, xyz, quat


def _interp_pose(ts_key, xyz_key, quat_key, query_us):
    """Interpolate translation (linear) and rotation (slerp) at query timestamps."""
    q = np.clip(query_us, ts_key[0], ts_key[-1])  # guard slerp range
    xyz = np.stack([np.interp(q, ts_key, xyz_key[:, i]) for i in range(3)], axis=1)
    slerp = spt.Slerp(ts_key, spt.Rotation.from_quat(quat_key))
    rot = slerp(q)  # Rotation object, len(q)
    return xyz, rot


def _decode_frames(mp4_path: str, ts_parquet: str, image_ts_us: np.ndarray) -> np.ndarray:
    """Return frames (num_frames, H, W, 3) uint8 at the image timestamps (nearest frame)."""
    import cv2  # opencv-python(-headless); add to the venv if missing

    tdf = pd.read_parquet(ts_parquet)  # columns: frame_index, timestamp (clip-rel us)
    fidx = tdf["frame_index"].to_numpy()
    fts = tdf["timestamp"].to_numpy(np.float64)
    want = [int(fidx[np.argmin(np.abs(fts - t))]) for t in image_ts_us]  # nearest frame per ts

    cap = cv2.VideoCapture(mp4_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for fi in want:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(fi, 0), total - 1))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"failed to read frame {fi} from {mp4_path}")
        out.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(out, axis=0)  # (num_frames, H, W, 3)


def load_tartandrive_for_alpamayo(
    clip_id: str,
    t0_us: int,
    egomotion_zip: str = DEFAULT_EGOMOTION_ZIP,
    video_dir: str = DEFAULT_VIDEO_DIR,
    num_history_steps: int = 16,
    num_future_steps: int = 64,
    time_step: float = 0.1,
    num_frames: int = 4,
    smooth_history: int = 0,
) -> dict[str, Any]:
    """Build the Alpamayo-1.5 inference dict from TartanDrive off-road data.

    Returns the same keys/shapes as alpamayo1_5.load_physical_aiavdataset (single
    front camera): image_frames (1,num_frames,3,H,W), camera_indices (1,),
    ego_history_xyz (1,1,16,3), ego_history_rot (1,1,16,3,3),
    ego_future_xyz (1,1,64,3), ego_future_rot (1,1,64,3,3), + timestamps/meta.
    """
    step_us = time_step * 1_000_000
    assert t0_us > num_history_steps * step_us, "t0_us must exceed the history time range"

    ts_key, xyz_key, quat_key = _load_egomotion(egomotion_zip, clip_id)
    if t0_us + num_future_steps * step_us > ts_key[-1]:
        raise ValueError(
            f"clip too short for a {num_future_steps*time_step:.1f}s future at t0={t0_us}us "
            f"(clip ends {ts_key[-1]:.0f}us)"
        )

    # timestamps: history ends at t0; future starts at t0+dt (matches load_physical_aiavdataset)
    hist_us = t0_us + np.arange(-(num_history_steps - 1) * step_us, step_us / 2, step_us).astype(np.int64)
    fut_us = t0_us + np.arange(step_us, (num_future_steps + 0.5) * step_us, step_us).astype(np.int64)

    hist_xyz, hist_rot = _interp_pose(ts_key, xyz_key, quat_key, hist_us)
    fut_xyz, fut_rot = _interp_pose(ts_key, xyz_key, quat_key, fut_us)

    # transform to ego frame at t0 (t0 = last history sample)
    t0_xyz = hist_xyz[-1].copy()          # unsmoothed anchor -> GT/frame identical across A/B
    t0_rot_inv = hist_rot[-1].inv()
    hist_xyz_l = t0_rot_inv.apply(hist_xyz - t0_xyz)
    if smooth_history and smooth_history > 1:  # denoise on the small LOCAL coords w/ edge padding
        w = int(smooth_history) | 1           # force odd window
        pad = w // 2
        hist_xyz_l = np.stack(
            [np.convolve(np.pad(hist_xyz_l[:, i], pad, mode="edge"), np.ones(w) / w, mode="valid")
             for i in range(3)], axis=1)
    fut_xyz_l = t0_rot_inv.apply(fut_xyz - t0_xyz)
    hist_rot_l = (t0_rot_inv * hist_rot).as_matrix()
    fut_rot_l = (t0_rot_inv * fut_rot).as_matrix()

    def b(x):  # add (B=1, n_traj_group=1) dims
        return torch.from_numpy(np.asarray(x)).float().unsqueeze(0).unsqueeze(0)

    # camera: single front-wide; frames at [t0-0.3, t0-0.2, t0-0.1, t0]
    img_ts = np.array([t0_us - (num_frames - 1 - i) * int(step_us) for i in range(num_frames)], dtype=np.int64)
    mp4 = f"{video_dir}/{clip_id}.camera_front_wide_120fov.mp4"
    tsp = f"{video_dir}/{clip_id}.camera_front_wide_120fov.timestamps.parquet"
    frames = _decode_frames(mp4, tsp, img_ts)  # (num_frames, H, W, 3)
    frames_t = rearrange(torch.from_numpy(frames), "t h w c -> t c h w").unsqueeze(0)  # (1,nf,3,H,W)

    return {
        "image_frames": frames_t,                                  # (1, num_frames, 3, H, W)
        "camera_indices": torch.tensor([FRONT_WIDE_INDEX], dtype=torch.int64),
        "ego_history_xyz": b(hist_xyz_l),                          # (1,1,16,3)
        "ego_history_rot": b(hist_rot_l),                          # (1,1,16,3,3)
        "ego_future_xyz": b(fut_xyz_l),                            # (1,1,64,3)  <- GT
        "ego_future_rot": b(fut_rot_l),                            # (1,1,64,3,3)
        "absolute_timestamps": torch.from_numpy(img_ts).unsqueeze(0),
        "relative_timestamps": torch.from_numpy((img_ts - img_ts.min()).astype(np.float64) * 1e-6).unsqueeze(0),
        "t0_us": t0_us,
        "clip_id": clip_id,
    }


if __name__ == "__main__":  # smoke test of shapes (no model needed)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", required=True)
    ap.add_argument("--t0-us", type=int, required=True)
    ap.add_argument("--egomotion-zip", default=DEFAULT_EGOMOTION_ZIP)
    ap.add_argument("--video-dir", default=DEFAULT_VIDEO_DIR)
    a = ap.parse_args()
    d = load_tartandrive_for_alpamayo(a.clip_id, a.t0_us, a.egomotion_zip, a.video_dir)
    for k, v in d.items():
        print(f"  {k}: {tuple(v.shape) if hasattr(v,'shape') else v}")
