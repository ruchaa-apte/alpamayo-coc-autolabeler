# SPDX-License-Identifier: Apache-2.0
"""TartanDrive 2.0 data loader for Alpamayo 1.5 inference.

Reads directly from the KITTI-format on-disk layout:
    <runs_root>/<clip_id>/gps_odom/odometry.npy   (N,13) float64 at ~50Hz
    <runs_root>/<clip_id>/gps_odom/timestamps.txt  N rows, Unix seconds
    <runs_root>/<clip_id>/image_left_color/<idx:06d>.png  at 10 Hz

Returns the same dict format as alpamayo_r1.load_physical_aiavdataset so
the inference call in eval_ootb_td2.py is identical to the on-road path.

Frame convention (matches Alpamayo exactly):
    xyz_local = R_t0^{-1} @ (xyz_world - xyz_t0)
    History = 16 steps @10Hz ending at t0
    Future  = 64 steps @10Hz after t0  <- used as GT for metrics
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.spatial.transform as spt
import torch
from einops import rearrange
from PIL import Image

# Constants matching Alpamayo's conventions
HISTORY_STEPS = 16
FUTURE_STEPS = 64
STEP_US = 100_000          # 10 Hz in microseconds
FRONT_WIDE_CAM_IDX = 1     # camera_name_to_index["camera_front_wide_120fov"]


def _load_egomotion(run_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load gps_odom and rebase to clip-relative microseconds.

    Returns:
        ts_us:  (N,) int64  — microseconds from first sample
        xyz:    (N, 3) float64 — position rebased to local origin (meters)
        quat:   (N, 4) float64 — quaternion [qx, qy, qz, qw]
    """
    odom = np.load(run_dir / "gps_odom" / "odometry.npy", allow_pickle=True).astype(np.float64)
    ts_s = np.loadtxt(run_dir / "gps_odom" / "timestamps.txt", dtype=np.float64)

    n = min(len(odom), len(ts_s))
    odom, ts_s = odom[:n], ts_s[:n]

    ts_us = np.round((ts_s - ts_s[0]) * 1e6).astype(np.int64)
    xyz = odom[:, :3] - odom[0, :3]   # rebase to local origin
    quat = odom[:, 3:7]               # qx, qy, qz, qw

    # Remove duplicate / out-of-order timestamps (Slerp requires strictly increasing)
    order = np.argsort(ts_us, kind="stable")
    ts_us, xyz, quat = ts_us[order], xyz[order], quat[order]
    keep = np.concatenate(([True], np.diff(ts_us) > 0))
    ts_us, xyz, quat = ts_us[keep], xyz[keep], quat[keep]

    return ts_us, xyz, quat


def _interp_pose(
    ts_us: np.ndarray,
    xyz: np.ndarray,
    quat: np.ndarray,
    query_us: np.ndarray,
) -> tuple[np.ndarray, spt.Rotation]:
    """Interpolate pose at query timestamps.

    xyz is linear-interpolated; rotation is slerp'd.
    Query timestamps are clamped to the clip range.
    """
    q = np.clip(query_us, ts_us[0], ts_us[-1]).astype(np.float64)
    ts_f = ts_us.astype(np.float64)
    xyz_interp = np.stack([np.interp(q, ts_f, xyz[:, i]) for i in range(3)], axis=1)
    rot_interp = spt.Slerp(ts_f, spt.Rotation.from_quat(quat))(q)
    return xyz_interp, rot_interp


def _load_frames(img_dir: Path, frame_indices: np.ndarray) -> np.ndarray:
    """Load PNG frames by index and return (N, H, W, 3) uint8 RGB."""
    frames = []
    for fi in frame_indices:
        path = img_dir / f"{int(fi):06d}.png"
        frames.append(np.array(Image.open(path).convert("RGB")))
    return np.stack(frames, axis=0)


def clip_valid_range_us(clip_id: str, runs_root: str) -> tuple[int, int]:
    """Return (t0_min_us, t0_max_us) for valid inference keyframes in this clip.

    t0_min: enough history exists (HISTORY_STEPS back at 10 Hz)
    t0_max: enough future exists (FUTURE_STEPS forward at 10 Hz) and image frame in range
    """
    run_dir = Path(runs_root) / clip_id
    ts_s = np.loadtxt(run_dir / "gps_odom" / "timestamps.txt", dtype=np.float64)
    dur_us = int(round((ts_s[-1] - ts_s[0]) * 1e6))
    n_imgs = len(list((run_dir / "image_left_color").glob("*.png")))

    t0_min = HISTORY_STEPS * STEP_US                  # 1.6s
    t0_max = min(
        dur_us - FUTURE_STEPS * STEP_US,              # enough future trajectory
        (n_imgs - 1) * STEP_US,                       # last image frame
    )
    return t0_min, t0_max


def load_td2_for_alpamayo(
    clip_id: str,
    t0_us: int,
    runs_root: str,
) -> dict:
    """Build the Alpamayo 1.5 inference dict from a TartanDrive 2.0 clip.

    Args:
        clip_id:   Run directory name under runs_root (e.g. 'slag_heap_2023-09-14-12-23-05').
        t0_us:     Event timestamp in microseconds, clip-relative (from first odom sample).
        runs_root: Path containing per-run subdirectories.

    Returns dict with keys matching alpamayo_r1.load_physical_aiavdataset:
        image_frames      (1, 4, 3, H, W)  — front-wide frames at [t0-0.3s .. t0]
        camera_indices    (1,)
        ego_history_xyz   (1, 1, 16, 3)    — in ego frame at t0
        ego_history_rot   (1, 1, 16, 3, 3)
        ego_future_xyz    (1, 1, 64, 3)    — GT, in ego frame at t0
        ego_future_rot    (1, 1, 64, 3, 3)
        t0_us, clip_id
    """
    run_dir = Path(runs_root) / clip_id
    ts_us, xyz, quat = _load_egomotion(run_dir)

    # --- trajectory timestamps ---
    # History: [t0 - 1.5s, t0 - 1.4s, ..., t0]  (16 points ending at t0)
    hist_offsets = np.arange(
        -(HISTORY_STEPS - 1) * STEP_US, STEP_US // 2, STEP_US, dtype=np.int64
    )
    # Future:  [t0 + 0.1s, t0 + 0.2s, ..., t0 + 6.4s]  (64 points)
    fut_offsets = np.arange(STEP_US, (FUTURE_STEPS + 1) * STEP_US, STEP_US, dtype=np.int64)

    hist_ts = t0_us + hist_offsets
    fut_ts = t0_us + fut_offsets

    if hist_ts[0] < ts_us[0]:
        raise ValueError(
            f"{clip_id}: t0={t0_us}us too early — history starts at {hist_ts[0]}us "
            f"but clip starts at {ts_us[0]}us"
        )
    if fut_ts[-1] > ts_us[-1]:
        raise ValueError(
            f"{clip_id}: t0={t0_us}us too late — future ends at {fut_ts[-1]}us "
            f"but clip ends at {ts_us[-1]}us"
        )

    # Reject keyframes where the raw GPS has a position jump > 30m in 0.1s window
    # (physically impossible — flags GPS fix loss / UTM-zone glitch in the ground truth)
    window_mask = (ts_us >= hist_ts[0]) & (ts_us <= fut_ts[-1])
    window_xyz = xyz[window_mask]
    if len(window_xyz) > 1:
        max_step = float(np.linalg.norm(np.diff(window_xyz, axis=0), axis=1).max())
        if max_step > 30.0:
            raise ValueError(
                f"{clip_id}: GPS position jump of {max_step:.0f}m detected in "
                f"[{hist_ts[0]/1e6:.1f}s, {fut_ts[-1]/1e6:.1f}s] — corrupted GT, skipping"
            )

    hist_xyz, hist_rot = _interp_pose(ts_us, xyz, quat, hist_ts)
    fut_xyz, fut_rot = _interp_pose(ts_us, xyz, quat, fut_ts)

    # --- transform to ego-local frame at t0 ---
    t0_xyz = hist_xyz[-1].copy()
    t0_rot_inv = hist_rot[-1].inv()

    hist_xyz_l = t0_rot_inv.apply(hist_xyz - t0_xyz)
    fut_xyz_l = t0_rot_inv.apply(fut_xyz - t0_xyz)
    hist_rot_l = (t0_rot_inv * hist_rot).as_matrix()
    fut_rot_l = (t0_rot_inv * fut_rot).as_matrix()

    # --- image frames: 4 frames at [t0-0.3s, t0-0.2s, t0-0.1s, t0] ---
    img_ts = np.array(
        [t0_us - 3 * STEP_US, t0_us - 2 * STEP_US, t0_us - STEP_US, t0_us],
        dtype=np.int64,
    )
    frame_indices = img_ts // STEP_US   # direct mapping: images are at STEP_US intervals

    img_dir = run_dir / "image_left_color"
    n_imgs = len(list(img_dir.glob("*.png")))
    if frame_indices[0] < 0 or frame_indices[-1] >= n_imgs:
        raise ValueError(
            f"{clip_id}: frame indices {frame_indices} out of range [0, {n_imgs})"
        )

    frames = _load_frames(img_dir, frame_indices)           # (4, H, W, 3)
    frames_t = rearrange(
        torch.from_numpy(frames), "t h w c -> t c h w"
    ).unsqueeze(0)                                           # (1, 4, 3, H, W)

    def _b(arr: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.asarray(arr)).float().unsqueeze(0).unsqueeze(0)

    # Timestamps expected by the VLA processor — shape (N_cameras, num_frames)
    abs_ts = torch.from_numpy(img_ts).unsqueeze(0)                           # (1, 4) microseconds
    rel_ts = ((img_ts - img_ts[0]).astype(np.float32) * 1e-6)
    rel_ts = torch.from_numpy(rel_ts).unsqueeze(0)                           # (1, 4) seconds

    return {
        "image_frames":        frames_t,
        "camera_indices":      torch.tensor([FRONT_WIDE_CAM_IDX], dtype=torch.int64),
        "ego_history_xyz":     _b(hist_xyz_l),
        "ego_history_rot":     _b(hist_rot_l),
        "ego_future_xyz":      _b(fut_xyz_l),
        "ego_future_rot":      _b(fut_rot_l),
        "absolute_timestamps": abs_ts,
        "relative_timestamps": rel_ts,
        "t0_us":               t0_us,
        "clip_id":             clip_id,
    }
