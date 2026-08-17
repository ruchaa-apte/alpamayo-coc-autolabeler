# SPDX-License-Identifier: Apache-2.0
"""Create short MP4 clips (4s window around t0) for each val keyframe.

    python scripts/make_td2_clips.py [--shard N] [--total-shards M]

Writes clips to docs/td2_sft_v2_deck/videos/<clip_id>_<t0_us>.mp4
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
from pathlib import Path

VAL_JSON   = "data/td2_sft/val_examples.json"
RUNS_ROOT  = Path("data/tartandrive")
OUT_DIR    = Path("docs/td2_sft_v2_deck/videos")
PRE_S      = 3.0   # seconds before t0 to include
POST_S     = 1.0   # seconds after t0
WIDTH      = 640   # output width (height auto)
CRF        = 28    # H.264 quality (lower = better)


def make_clip(clip_id: str, t0_us: int) -> bool:
    out_path = OUT_DIR / f"{clip_id}_{t0_us}.mp4"
    if out_path.exists():
        return True

    img_dir  = RUNS_ROOT / clip_id / "image_left_color"
    gps_ts_f = RUNS_ROOT / clip_id / "gps_odom" / "timestamps.txt"
    img_ts_f = img_dir / "timestamps.txt"

    if not img_ts_f.exists() or not gps_ts_f.exists():
        return False

    gps_ts = np.loadtxt(gps_ts_f)
    img_ts = np.loadtxt(img_ts_f)
    t0_unix = gps_ts[0] + t0_us / 1e6

    mask    = (img_ts >= t0_unix - PRE_S) & (img_ts <= t0_unix + POST_S)
    indices = np.where(mask)[0]
    if len(indices) < 4:
        return False

    # Write frame list to a temp file
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, dir="/tmp") as f:
        for i in indices:
            f.write(f"file '{(img_dir / f'{i:06d}.png').resolve()}'\n")
            f.write("duration 0.1\n")
        flist = f.name

    try:
        result = subprocess.run([
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", flist,
            "-vf", f"scale={WIDTH}:-2",
            "-c:v", "libx264", "-crf", str(CRF), "-preset", "fast",
            "-pix_fmt", "yuv420p", "-r", "10",
            str(out_path),
        ], capture_output=True, text=True)
        return result.returncode == 0
    finally:
        os.unlink(flist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--total-shards", type=int, default=1)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    segs = json.load(open(VAL_JSON))

    # Assign shard
    my_segs = [s for i, s in enumerate(segs) if i % args.total_shards == args.shard]
    print(f"Shard {args.shard}/{args.total_shards}: {len(my_segs)} clips")

    ok = skipped = 0
    for i, seg in enumerate(my_segs):
        clip_id, t0_us = seg["clip_id"], int(seg["t0_us"])
        success = make_clip(clip_id, t0_us)
        if success:
            ok += 1
        else:
            skipped += 1
            print(f"  SKIP: {clip_id}@{t0_us}")
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(my_segs)}] ok={ok} skip={skipped}")

    print(f"\nDone: {ok} clips written, {skipped} skipped → {OUT_DIR}")


if __name__ == "__main__":
    main()
