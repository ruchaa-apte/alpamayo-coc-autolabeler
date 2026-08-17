# SPDX-License-Identifier: Apache-2.0
"""Convert TartanDrive 2.0 (KITTI-style) runs into the PAI egomotion layout this
pipeline understands, so Steps 1-3 run with `dataset_name=pai`.

Verified TartanDrive formats (slag_heap run):
  * gps_odom/odometry.npy   -> (N, 13) float64, 50 Hz, columns:
        x, y, z, qx, qy, qz, qw, vx, vy, vz, wx, wy, wz   (UTM meters)
  * gps_odom/timestamps.txt -> N rows, Unix seconds
  * image_left_color.tar    -> front RGB PNGs named <index>.png at 10 Hz (no embedded ts)

Outputs (PAI-compatible):
  <data_dir>/labels/egomotion/egomotion.chunk_0000.zip/<clip_id>.egomotion.parquet
        columns: timestamp, qx,qy,qz,qw, x,y,z, vx,vy,vz, ax,ay,az, curvature
  <data_dir>/clip_index.parquet
  <video_dir>/camera/<clip_id>.camera_front_wide_120fov.mp4 (+ .timestamps.parquet)

Conventions matched to PAI: position rebased to a local origin; timestamps rebased
to start at 0 and emitted in MICROSECONDS; the egomotion clock and the video
timestamps share that same relative clock so keyframes map to frames correctly.
ax/ay/az/curvature are zeros (the pipeline recomputes acceleration from speed).

Run layout expected under --runs-root: <run>/gps_odom/{odometry.npy,timestamps.txt}
and an extracted <run>/image_left_color/*.png (extract image_left_color.tar there).
Only needs numpy/pandas (+ ffmpeg for video).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

EGOMOTION_COLS = ["timestamp", "qx", "qy", "qz", "qw", "x", "y", "z",
                  "vx", "vy", "vz", "ax", "ay", "az", "curvature"]


def load_run_egomotion(run_dir: Path, odom_subdir: str = "gps_odom") -> pd.DataFrame:
    """TartanDrive odometry -> PAI egomotion DataFrame (rebased, microseconds)."""
    odom = np.load(run_dir / odom_subdir / "odometry.npy", allow_pickle=True).astype(float)
    ts_s = np.loadtxt(run_dir / odom_subdir / "timestamps.txt", dtype=np.float64)
    if odom.shape[0] != ts_s.shape[0]:
        n = min(odom.shape[0], ts_s.shape[0])
        odom, ts_s = odom[:n], ts_s[:n]
    if odom.shape[1] < 10:
        raise ValueError(f"Unexpected odometry width {odom.shape[1]} (want >=10)")

    df = pd.DataFrame()
    df["timestamp"] = ((ts_s - ts_s[0]) * 1e6).astype(np.int64)        # rebased -> us
    df["x"] = odom[:, 0] - odom[0, 0]                                   # rebased -> local origin
    df["y"] = odom[:, 1] - odom[0, 1]
    df["z"] = odom[:, 2] - odom[0, 2]
    df["qx"], df["qy"], df["qz"], df["qw"] = odom[:, 3], odom[:, 4], odom[:, 5], odom[:, 6]
    df["vx"], df["vy"], df["vz"] = odom[:, 7], odom[:, 8], odom[:, 9]
    df["ax"] = df["ay"] = df["az"] = 0.0                               # unused (recomputed from speed)
    df["curvature"] = 0.0
    return df[EGOMOTION_COLS].sort_values("timestamp").reset_index(drop=True)


def list_run_frames(run_dir: Path):
    """Return (frame_paths, frame_indices) for the run, sorted by numeric index."""
    frames = sorted(glob.glob(str(run_dir / "image_left_color" / "*.png")),
                    key=lambda p: int(re.sub(r"\D", "", Path(p).stem) or 0))
    idx = np.array([int(re.sub(r"\D", "", Path(p).stem) or 0) for p in frames], dtype=np.int64)
    return frames, idx


def write_clip_video(clip_id: str, video_dir: Path, frames: list, rel_ts_us: np.ndarray,
                     img_fps: int) -> None:
    """Write one clip's frames -> mp4 + timestamps.parquet (timestamps already clip-relative)."""
    cam_dir = video_dir / "camera"
    cam_dir.mkdir(parents=True, exist_ok=True)
    # loader needs BOTH a frame-index column and a timestamp column; frame_index is
    # the 0-based position in the assembled mp4 (frames are written in this order).
    pd.DataFrame({
        "frame_index": np.arange(len(rel_ts_us), dtype=np.int64),
        "timestamp": rel_ts_us.astype(np.int64),
    }).to_parquet(cam_dir / f"{clip_id}.camera_front_wide_120fov.timestamps.parquet")
    listfile = cam_dir / f"_{clip_id}_frames.txt"
    listfile.write_text("".join(f"file '{os.path.abspath(p)}'\n" for p in frames))
    out_mp4 = cam_dir / f"{clip_id}.camera_front_wide_120fov.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-r", str(img_fps), "-f", "concat", "-safe", "0",
         "-i", str(listfile), "-pix_fmt", "yuv420p", str(out_mp4)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    listfile.unlink(missing_ok=True)


def make_windows(total_us: int, clip_len_us: int, clip_min_us: int):
    """Non-overlapping [start,end) windows in microseconds; drop a short tail."""
    wins, s = [], 0
    while s < total_us:
        e = min(s + clip_len_us, total_us)
        if (e - s) >= clip_min_us:
            wins.append((s, e))
        s += clip_len_us
    return wins


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True, help="Dir containing TartanDrive run subdirs.")
    ap.add_argument("--data-dir", required=True, help="Output PAI data_dir (gets labels/egomotion).")
    ap.add_argument("--video-dir", required=True, help="Output video_dir (gets camera/).")
    ap.add_argument("--run-glob", default="*", help="Glob for run subdirs under --runs-root.")
    ap.add_argument("--img-fps", type=int, default=10, help="Front-cam fps (integer multiple of 2).")
    ap.add_argument("--clip-len-sec", type=float, default=20.0,
                    help="Slice each run into clips of this length (matches the meta-action window).")
    ap.add_argument("--clip-min-sec", type=float, default=10.0, help="Drop trailing clips shorter than this.")
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--odom-subdir", default="gps_odom", help="pose source subdir (gps_odom | super_odom)")
    args = ap.parse_args()

    runs = sorted(p for p in glob.glob(str(Path(args.runs_root) / args.run_glob))
                  if os.path.isdir(p) and (Path(p) / args.odom_subdir / "odometry.npy").exists())
    if not runs:
        raise SystemExit(f"No runs with {args.odom_subdir}/odometry.npy under {args.runs_root}/{args.run_glob}")

    data_dir, video_dir = Path(args.data_dir), Path(args.video_dir)
    ego_dir = data_dir / "labels" / "egomotion"
    ego_dir.mkdir(parents=True, exist_ok=True)
    zip_path = ego_dir / "egomotion.chunk_0000.zip"
    clip_len_us = int(args.clip_len_sec * 1e6)
    clip_min_us = int(args.clip_min_sec * 1e6)
    step_us = int(round(1e6 / args.img_fps))

    index_rows = []
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for run in runs:
            run_dir = Path(run)
            run_name = run_dir.name
            df = load_run_egomotion(run_dir, args.odom_subdir)     # run-relative us, origin-rebased
            ts = df["timestamp"].to_numpy()
            frames, fidx = ([], np.array([], dtype=np.int64)) if args.skip_video else list_run_frames(run_dir)
            frame_ts = fidx * step_us                              # run-relative us per frame
            wins = make_windows(int(ts.max()), clip_len_us, clip_min_us)
            print(f"[{run_name}] {ts.max()/1e6:.1f}s -> {len(wins)} clip(s)")
            for i, (w0, w1) in enumerate(wins):
                clip_id = f"{run_name}_{i:03d}"
                m = (ts >= w0) & (ts < w1)
                clip = df.loc[m].copy()
                # Skip degenerate windows: trajdata needs >=10 samples after 10Hz
                # interpolation, so require enough dense samples AND real time span.
                if len(clip) < 20 or (clip["timestamp"].iloc[-1] - clip["timestamp"].iloc[0]) < 2_000_000:
                    continue
                clip["timestamp"] -= w0                            # rebase clip clock -> 0
                for c in ("x", "y", "z"):                          # rebase clip position -> local origin
                    clip[c] -= clip[c].iloc[0]
                zf.writestr(f"{clip_id}.egomotion.parquet", clip.to_parquet(index=False))
                index_rows.append({"clip_id": clip_id, "chunk": 0})
                if not args.skip_video and len(frames):
                    fm = (frame_ts >= w0) & (frame_ts < w1)
                    sel = [frames[k] for k in np.nonzero(fm)[0]]
                    if sel:
                        write_clip_video(clip_id, video_dir, sel, frame_ts[fm] - w0, args.img_fps)

    pd.DataFrame(index_rows).to_parquet(data_dir / "clip_index.parquet", index=False)
    print(f"\nDone. {len(index_rows)} clip(s) from {len(runs)} run(s) -> {zip_path}")
    print("Next: point data/base.yaml at data_dir + video_dir; run Step 1 WITHOUT --use_lane; "
          "retune off-road thresholds; use COC_PROMPT_MODULE=coc_offroad for Step 3.")


if __name__ == "__main__":
    main()
