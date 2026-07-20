# SPDX-License-Identifier: Apache-2.0
"""Evaluate OOTB Alpamayo 1.5 on TartanDrive 2.0.

Generates keyframes from all clips at a fixed stride, runs inference,
and computes minADE / FDE at multiple horizons, broken down by terrain type.

Run inside the alpamayo1_5_sft venv:
    CUDA_VISIBLE_DEVICES=0 \\
    /raid/home/ruchaa/projects/alpamayo-recipes/recipes/alpamayo1_5_sft/a1_5_sft/bin/python \\
    scripts/eval_ootb_td2.py \\
        --runs-root data/tartandrive \\
        --model /raid/home/ruchaa/data/Alpamayo-1.5-10B-A1-format \\
        --out-dir data/td2_eval_ootb

Results are written incrementally to --out-dir/results.jsonl so the run
is resumable. A summary.json is written/updated after all keyframes finish.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

# td2_loader lives in the same scripts/ directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from td2_loader import (  # noqa: E402
    FUTURE_STEPS,
    HISTORY_STEPS,
    STEP_US,
    clip_valid_range_us,
    load_td2_for_alpamayo,
)

# ---------------------------------------------------------------------------
# Terrain classification
# ---------------------------------------------------------------------------

def _terrain(clip_id: str) -> str:
    n = clip_id.lower()
    if "slag_heap" in n:        return "slag_heap"
    if "rough_rider" in n:      return "rough_rider"
    if "figure_8" in n:         return "figure_8"
    if "turnpike_flat" in n:    return "turnpike_flat"
    if "turnpike_warehouse" in n: return "turnpike_warehouse"
    if "turnpike_afternoon" in n or "turnpike_skydio" in n or "turnpike_to_gupta" in n:
        return "turnpike_misc"
    if "turnpike" in n:         return "turnpike"
    if "gupta" in n:            return "gupta"
    if "meadows" in n or "down_meadows" in n or "meadow_turnpike" in n:
        return "meadows"
    if "warehouse" in n:        return "warehouse"
    if "sam_loop" in n:         return "sam_loop"
    return "other"


# ---------------------------------------------------------------------------
# Keyframe generation
# ---------------------------------------------------------------------------

def generate_keyframes(runs_root: str, stride_us: int) -> list[dict]:
    """Enumerate valid (clip_id, t0_us) pairs across all clips at the given stride."""
    keyframes = []
    for clip_dir in sorted(Path(runs_root).iterdir()):
        if not clip_dir.is_dir():
            continue
        if not (clip_dir / "gps_odom" / "timestamps.txt").exists():
            continue
        if not (clip_dir / "image_left_color").exists():
            continue

        clip_id = clip_dir.name
        try:
            t0_min, t0_max = clip_valid_range_us(clip_id, runs_root)
        except Exception as e:
            print(f"[skip] {clip_id}: {e}")
            continue

        if t0_max <= t0_min:
            print(f"[skip] {clip_id}: too short for any keyframe")
            continue

        for t0 in range(t0_min, t0_max + 1, stride_us):
            keyframes.append({"clip_id": clip_id, "t0_us": t0, "terrain": _terrain(clip_id)})

    return keyframes


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

# Horizons to report at in addition to full 6.4s: 0.5s, 1s, 3s, 5s
HORIZON_STEPS = [5, 10, 30, 50, FUTURE_STEPS]
TIME_STEP = STEP_US / 1e6   # 0.1s


def compute_metrics(pred_xyz: torch.Tensor, gt_xyz: np.ndarray) -> dict:
    """Compute minADE and FDE at multiple horizons.

    Args:
        pred_xyz: (1, 1, K, T, 3) model output
        gt_xyz:   (1, 1, T, 3) ground-truth from data dict

    Returns dict with keys like minADE_m, FDE_m, minADE@0.5s_m, ...
    """
    # shapes: pred (K, T, 2),  gt (T, 2)  — XY only
    pred = pred_xyz.cpu().numpy()[0, 0, :, :, :2]   # (K, T, 2)
    gt = gt_xyz[0, 0, :, :2]                         # (T, 2)

    per_sample_ade = np.linalg.norm(pred - gt[None], axis=2).mean(axis=1)  # (K,)
    best = int(per_sample_ade.argmin())

    metrics = {
        "minADE_m": float(per_sample_ade.min()),
        "FDE_m":    float(np.linalg.norm(pred[best, -1] - gt[-1])),
    }
    for h in HORIZON_STEPS:
        if h >= FUTURE_STEPS:
            continue
        ade_h = np.linalg.norm(pred - gt[None], axis=2)[:, :h].mean(axis=1)
        fde_h = np.linalg.norm(pred[:, h - 1] - gt[h - 1], axis=1)
        t_label = f"{h * TIME_STEP:.1f}s"
        metrics[f"minADE@{t_label}_m"] = float(ade_h.min())
        metrics[f"FDE@{t_label}_m"] = float(fde_h[ade_h.argmin()])

    return metrics


# ---------------------------------------------------------------------------
# Aggregation and reporting
# ---------------------------------------------------------------------------

def _agg(values: list[float]) -> dict:
    a = np.array(values)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "n": len(a)}


def aggregate_and_print(results: list[dict]) -> dict:
    """Aggregate results by terrain and overall; return summary dict."""
    metric_keys = [k for k in results[0] if k.endswith("_m")]

    by_terrain: dict[str, list] = defaultdict(list)
    for r in results:
        by_terrain[r["terrain"]].append(r)
    by_terrain["OVERALL"] = results

    summary = {}
    rows = []
    for terrain in sorted(by_terrain) + (["OVERALL"] if "OVERALL" not in sorted(by_terrain) else []):
        group = by_terrain[terrain]
        if not group:
            continue
        row = {"terrain": terrain, "n": len(group)}
        for k in metric_keys:
            row[k] = _agg([r[k] for r in group])
        rows.append(row)
        summary[terrain] = row

    # Print table
    print(f"\n{'Terrain':<24} {'N':>5}  {'minADE(m)':>12}  {'FDE(m)':>10}")
    print("-" * 60)
    for row in rows:
        terrain = row["terrain"]
        n = row["n"]
        ade = row.get("minADE_m", {})
        fde = row.get("FDE_m", {})
        mean_ade = ade.get("mean", float("nan"))
        mean_fde = fde.get("mean", float("nan"))
        marker = " <--" if terrain == "OVERALL" else ""
        print(f"{terrain:<24} {n:>5}  {mean_ade:>12.3f}  {mean_fde:>10.3f}{marker}")

    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", default="data/tartandrive",
                    help="Directory with per-run subdirs (gps_odom + image_left_color)")
    ap.add_argument("--model",
                    default="/raid/home/ruchaa/data/Alpamayo-1.5-10B",
                    help="HuggingFace model name or local path")
    ap.add_argument("--out-dir", default="data/td2_eval_ootb",
                    help="Output directory for results.jsonl and summary.json")
    ap.add_argument("--stride-s", type=float, default=10.0,
                    help="Keyframe sampling stride in seconds (default: 10)")
    ap.add_argument("--keyframes-json", default=None,
                    help="Pre-built keyframe list JSON; skips generation if provided")
    ap.add_argument("--num-samples", type=int, default=1,
                    help="Number of trajectory samples per keyframe (K)")
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-keyframes", type=int, default=None,
                    help="Cap total keyframes (useful for quick smoke tests)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"

    # --- keyframes ---
    kf_path = out_dir / "keyframes.json"
    if args.keyframes_json:
        with open(args.keyframes_json) as f:
            keyframes = json.load(f)
        print(f"Loaded {len(keyframes)} keyframes from {args.keyframes_json}")
    elif kf_path.exists():
        with open(kf_path) as f:
            keyframes = json.load(f)
        print(f"Loaded {len(keyframes)} keyframes from {kf_path} (cached)")
    else:
        print(f"Generating keyframes (stride={args.stride_s}s) ...")
        keyframes = generate_keyframes(args.runs_root, stride_us=int(args.stride_s * 1e6))
        with open(kf_path, "w") as f:
            json.dump(keyframes, f, indent=2)
        print(f"  {len(keyframes)} keyframes -> {kf_path}")

    if args.max_keyframes:
        # Sample evenly across clips so smoke tests cover multiple terrains
        by_clip: dict[str, list] = defaultdict(list)
        for kf in keyframes:
            by_clip[kf["clip_id"]].append(kf)
        sampled, i = [], 0
        clips = sorted(by_clip)
        while len(sampled) < args.max_keyframes:
            for clip in clips:
                kfs = by_clip[clip]
                if i < len(kfs):
                    sampled.append(kfs[i])
                if len(sampled) >= args.max_keyframes:
                    break
            i += 1
            if all(i >= len(by_clip[c]) for c in clips):
                break
        keyframes = sampled

    # --- skip already done ---
    done: set[tuple] = set()
    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["clip_id"], r["t0_us"]))
    todo = [kf for kf in keyframes if (kf["clip_id"], kf["t0_us"]) not in done]
    print(f"{len(done)} already done, {len(todo)} remaining out of {len(keyframes)} total")

    # --- model ---
    if todo:
        from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
        from alpamayo1_5 import helper

        print(f"Loading model from {args.model} ...")
        model = Alpamayo1_5.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
        model.eval()
        processor = helper.get_processor(model.tokenizer)
        torch.cuda.manual_seed_all(42)
        print("Model loaded.\n")

        sampling = dict(
            top_p=args.top_p,
            temperature=args.temperature,
            num_traj_samples=args.num_samples,
        )

        with open(results_path, "a") as out_f:
            for i, kf in enumerate(todo):
                clip_id, t0_us = kf["clip_id"], kf["t0_us"]
                try:
                    data = load_td2_for_alpamayo(clip_id, t0_us, args.runs_root)
                except Exception as e:
                    print(f"[{i+1}/{len(todo)}] SKIP {clip_id}@{t0_us}: {e}")
                    continue

                # Build prompt and run inference
                messages = helper.create_message(
                    frames=data["image_frames"].flatten(0, 1),
                    camera_indices=data["camera_indices"],
                )
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=False,
                    continue_final_message=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                model_inputs = helper.to_device(
                    {
                        "tokenized_data": inputs,
                        "ego_history_xyz": data["ego_history_xyz"],
                        "ego_history_rot": data["ego_history_rot"],
                    },
                    "cuda",
                )

                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                        data=model_inputs,
                        max_generation_length=256,
                        return_extra=True,
                        **sampling,
                    )

                metrics = compute_metrics(pred_xyz, data["ego_future_xyz"].numpy())

                row = {
                    "clip_id": clip_id,
                    "t0_us": t0_us,
                    "terrain": kf.get("terrain", _terrain(clip_id)),
                    **metrics,
                    "cot": extra["cot"][0].tolist() if "cot" in extra and hasattr(extra["cot"][0], "tolist") else (str(extra["cot"][0]) if "cot" in extra else None),
                }
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()

                if (i + 1) % 20 == 0 or i == 0:
                    print(
                        f"[{i+1:4d}/{len(todo)}] {clip_id}  t0={t0_us//1_000_000}s  "
                        f"minADE={metrics['minADE_m']:.2f}m  FDE={metrics['FDE_m']:.2f}m"
                    )

    # --- aggregate ---
    if not results_path.exists():
        print("No results to aggregate.")
        return

    results = []
    with open(results_path) as f:
        for line in f:
            results.append(json.loads(line))

    if not results:
        return

    print(f"\nAggregating {len(results)} results ...")
    summary = aggregate_and_print(results)

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
