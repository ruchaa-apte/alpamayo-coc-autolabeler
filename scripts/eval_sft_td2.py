# SPDX-License-Identifier: Apache-2.0
"""Evaluate Stage 1 and Stage 2 SFT checkpoints on the TD2 val split.

Compares both SFT stages against the OOTB baseline (data/td2_eval_ootb/results.jsonl).

Stage 1: Alpamayo1_5 base + Stage-1 fine-tuned VLM overlaid (OOTB action expert)
Stage 2: TrainableAlpamayoR1 from Stage-2 checkpoint (fine-tuned VLM + action expert)

Run inside the alpamayo1_5_sft venv:
    CUDA_VISIBLE_DEVICES=X python scripts/eval_sft_td2.py --stage 1
    CUDA_VISIBLE_DEVICES=X python scripts/eval_sft_td2.py --stage 2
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from td2_loader import load_td2_for_alpamayo  # noqa: E402

# Repo roots
_RECIPES = "/raid/home/ruchaa/projects/alpamayo-recipes/recipes/alpamayo1_5_sft"
_COC     = "/raid/home/ruchaa/projects/alpamayo-coc-autolabeler"

STAGE1_VLM_CKPT  = f"{_RECIPES}/output_stage1_td2/checkpoint-755"
STAGE2_CKPT      = f"{_RECIPES}/output_stage2_td2/checkpoint-2255"
BASE_MODEL_15    = "/raid/home/ruchaa/data/Alpamayo-1.5-10B"
BASE_MODEL_A1    = "/raid/home/ruchaa/data/Alpamayo-1.5-10B-A1-format"
VAL_KEYFRAMES    = f"{_COC}/data/td2_sft/val_examples.json"
RUNS_ROOT        = f"{_COC}/data/tartandrive"
OOTB_RESULTS     = f"{_COC}/data/td2_eval_ootb/results.jsonl"


# ---------------------------------------------------------------------------
# Terrain helper
# ---------------------------------------------------------------------------

def _terrain(clip_id: str) -> str:
    n = clip_id.lower()
    if "slag_heap" in n:          return "slag_heap"
    if "rough_rider" in n:        return "rough_rider"
    if "figure_8" in n:           return "figure_8"
    if "turnpike_flat" in n:      return "turnpike_flat"
    if "turnpike_warehouse" in n: return "turnpike_warehouse"
    if "turnpike_afternoon" in n or "turnpike_skydio" in n or "turnpike_to_gupta" in n:
        return "turnpike_misc"
    if "turnpike" in n:           return "turnpike"
    if "gupta" in n:              return "gupta"
    if "meadows" in n or "down_meadows" in n or "meadow_turnpike" in n: return "meadows"
    if "warehouse" in n:          return "warehouse"
    if "sam_loop" in n:           return "sam_loop"
    return "other"


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(pred_xyz: torch.Tensor, gt_xyz: np.ndarray) -> dict:
    """minADE and FDE (XY only), matching test_inference.py convention."""
    pred = pred_xyz.cpu().numpy()[0, 0, :, :, :2]  # (K, T, 2)
    gt   = gt_xyz[0, 0, :, :2]                       # (T, 2)
    per_ade = np.linalg.norm(pred - gt[None], axis=2).mean(axis=1)  # (K,)
    best    = int(per_ade.argmin())
    return {
        "minADE_m": float(per_ade.min()),
        "FDE_m":    float(np.linalg.norm(pred[best, -1] - gt[-1])),
    }


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_checkpoint_keys(checkpoint_path: str, prefixes: tuple[str, ...]) -> dict:
    """Load safetensors keys matching given prefixes from a checkpoint directory."""
    import json
    from safetensors.torch import load_file as load_safetensors
    from collections import defaultdict

    idx_path = Path(checkpoint_path) / "model.safetensors.index.json"
    with idx_path.open() as f:
        weight_map = json.load(f)["weight_map"]

    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for key, shard in weight_map.items():
        if any(key.startswith(p) for p in prefixes):
            shard_to_keys[shard].append(key)

    state_dict: dict[str, torch.Tensor] = {}
    for shard, keys in shard_to_keys.items():
        sd = load_safetensors(str(Path(checkpoint_path) / shard), device="cpu")
        for k in keys:
            if k in sd:
                state_dict[k] = sd[k]
    return state_dict


def load_stage1_model():
    """Alpamayo1_5 base + Stage-1 VLM overlay. Action decoder stays OOTB."""
    sys.path.insert(0, f"{_RECIPES}")
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    print(f"Loading base Alpamayo 1.5 from {BASE_MODEL_15} ...")
    model = Alpamayo1_5.from_pretrained(BASE_MODEL_15, dtype=torch.bfloat16).to("cuda")

    print(f"Overlaying Stage-1 VLM from {STAGE1_VLM_CKPT} ...")
    vlm_sd = _load_checkpoint_keys(STAGE1_VLM_CKPT, ("vlm.",))
    result = model.load_state_dict(vlm_sd, strict=False, assign=True)
    print(f"  Loaded {len(vlm_sd)} VLM tensors (missing={len(result.missing_keys)}, "
          f"unexpected={len(result.unexpected_keys)})")
    model = model.to("cuda")  # re-pin after assign=True puts tensors on CPU
    model.eval()
    return model, "stage1"


def load_stage2_model():
    """Alpamayo1_5 base + Stage-2 VLM + Stage-2 expert overlay.

    Uses alpamayo1_5 inference path (correct traj token IDs) with Stage-2
    fine-tuned expert weights. Both vlm.* and expert.* keys are compatible
    between Alpamayo1_5 and the AlpamayoR1-format Stage-2 checkpoint.
    """
    sys.path.insert(0, f"{_RECIPES}")
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5

    print(f"Loading base Alpamayo 1.5 from {BASE_MODEL_15} ...")
    model = Alpamayo1_5.from_pretrained(BASE_MODEL_15, dtype=torch.bfloat16).to("cuda")

    print(f"Overlaying Stage-2 VLM + expert from {STAGE2_CKPT} ...")
    sd = _load_checkpoint_keys(STAGE2_CKPT, ("vlm.", "expert.", "action_in_proj.", "action_out_proj."))
    result = model.load_state_dict(sd, strict=False, assign=True)
    print(f"  Loaded {len(sd)} tensors (missing={len(result.missing_keys)}, "
          f"unexpected={len(result.unexpected_keys)})")
    model = model.to("cuda")  # re-pin after assign=True
    model.eval()
    return model, "stage2"


def get_helper_and_processor(model, stage: int):
    """Both stages use alpamayo1_5 helper — correct traj token IDs."""
    from alpamayo1_5 import helper
    processor = helper.get_processor(model.tokenizer)
    return helper, processor


def build_messages(helper, stage: int, data: dict) -> list:
    """Both stages use camera_indices for consistent prompting with OOTB eval."""
    return helper.create_message(
        frames=data["image_frames"].flatten(0, 1),
        camera_indices=data["camera_indices"],
    )


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(results: list[dict]) -> dict:
    by_terrain = defaultdict(list)
    for r in results:
        by_terrain[r["terrain"]].append(r)
    by_terrain["OVERALL"] = results

    summary = {}
    print(f"\n{'Terrain':<24} {'N':>5}  {'mean ADE':>10}  {'med ADE':>9}  {'mean FDE':>10}  {'med FDE':>9}")
    print("-" * 75)
    for terrain in sorted(by_terrain):
        group = by_terrain[terrain]
        ades = [r["minADE_m"] for r in group]
        fdes = [r["FDE_m"]    for r in group]
        marker = " <--" if terrain == "OVERALL" else ""
        print(f"{terrain:<24} {len(group):>5}  {np.mean(ades):>10.3f}  {np.median(ades):>9.3f}"
              f"  {np.mean(fdes):>10.3f}  {np.median(fdes):>9.3f}{marker}")
        summary[terrain] = {
            "n": len(group),
            "mean_minADE_m":   float(np.mean(ades)),
            "median_minADE_m": float(np.median(ades)),
            "mean_FDE_m":      float(np.mean(fdes)),
            "median_FDE_m":    float(np.median(fdes)),
        }
    return summary


def load_ootb_val_results() -> dict | None:
    """Return OOTB results filtered to val clips only."""
    if not os.path.exists(OOTB_RESULTS):
        return None
    with open(VAL_KEYFRAMES) as f:
        val_keys = {(e["clip_id"], e["t0_us"]) for e in json.load(f)}
    results = []
    with open(OOTB_RESULTS) as f:
        for line in f:
            r = json.loads(line)
            if (r["clip_id"], r["t0_us"]) in val_keys:
                results.append(r)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, required=True, choices=[1, 2],
                    help="Which SFT stage to evaluate")
    ap.add_argument("--out-dir", default=f"{_COC}/data/td2_eval_sft",
                    help="Output directory for results")
    ap.add_argument("--num-samples", type=int, default=1)
    ap.add_argument("--top-p",       type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--checkpoint",  default=None,
                    help="Override default checkpoint path")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"stage{args.stage}_results.jsonl"

    # Load keyframes
    with open(VAL_KEYFRAMES) as f:
        keyframes = json.load(f)
    print(f"Val keyframes: {len(keyframes)}")

    # Skip already done
    done: set[tuple] = set()
    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["clip_id"], r["t0_us"]))
    todo = [kf for kf in keyframes if (kf["clip_id"], kf["t0_us"]) not in done]
    print(f"{len(done)} already done, {len(todo)} remaining")

    if todo:
        # Load model
        if args.stage == 1:
            model, tag = load_stage1_model()
        else:
            model, tag = load_stage2_model()
        helper, processor = get_helper_and_processor(model, args.stage)
        torch.cuda.manual_seed_all(42)
        sampling = dict(top_p=args.top_p, temperature=args.temperature,
                        num_traj_samples=args.num_samples)
        print("Model ready.\n")

        with open(results_path, "a") as out_f:
            for i, kf in enumerate(todo):
                clip_id, t0_us = kf["clip_id"], kf["t0_us"]
                try:
                    data = load_td2_for_alpamayo(clip_id, t0_us, RUNS_ROOT)
                except Exception as e:
                    print(f"[{i+1}/{len(todo)}] SKIP {clip_id}@{t0_us}: {e}")
                    continue

                messages = build_messages(helper, args.stage, data)
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=False,
                    continue_final_message=True, return_dict=True, return_tensors="pt",
                )
                model_inputs = helper.to_device({
                    "tokenized_data": inputs,
                    "ego_history_xyz": data["ego_history_xyz"],
                    "ego_history_rot": data["ego_history_rot"],
                }, "cuda")

                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                        data=model_inputs, max_generation_length=256,
                        return_extra=True, **sampling,
                    )

                metrics = compute_metrics(pred_xyz, data["ego_future_xyz"].numpy())
                row = {
                    "clip_id": clip_id, "t0_us": t0_us,
                    "terrain": _terrain(clip_id),
                    **metrics,
                    "cot": extra["cot"][0].tolist() if hasattr(extra.get("cot", [None])[0], "tolist") else str(extra["cot"][0]) if "cot" in extra else None,
                }
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()

                if (i + 1) % 20 == 0 or i == 0:
                    print(f"[{i+1:4d}/{len(todo)}] {clip_id}  t0={t0_us//1_000_000}s"
                          f"  minADE={metrics['minADE_m']:.2f}m  FDE={metrics['FDE_m']:.2f}m")

    # Aggregate SFT results
    results = []
    with open(results_path) as f:
        for line in f:
            results.append(json.loads(line))

    print(f"\n{'='*75}")
    print(f"STAGE {args.stage} SFT  ({len(results)} val keyframes)")
    print("=" * 75)
    sft_summary = aggregate(results)

    # Print OOTB comparison on the same val clips
    ootb_results = load_ootb_val_results()
    if ootb_results:
        print(f"\n{'='*75}")
        print(f"OOTB BASELINE  ({len(ootb_results)} matching val keyframes)")
        print("=" * 75)
        ootb_summary = aggregate(ootb_results)

        # Delta table
        print(f"\n{'='*75}")
        print(f"DELTA (Stage {args.stage} SFT − OOTB)  [negative = improvement]")
        print("=" * 75)
        print(f"{'Terrain':<24} {'ΔADE':>10}  {'ΔFDE':>10}")
        print("-" * 48)
        for terrain in sorted(sft_summary):
            if terrain not in ootb_summary:
                continue
            d_ade = sft_summary[terrain]["mean_minADE_m"] - ootb_summary[terrain]["mean_minADE_m"]
            d_fde = sft_summary[terrain]["mean_FDE_m"]    - ootb_summary[terrain]["mean_FDE_m"]
            marker = " <--" if terrain == "OVERALL" else ""
            sign_a = "+" if d_ade >= 0 else ""
            sign_f = "+" if d_fde >= 0 else ""
            print(f"{terrain:<24} {sign_a}{d_ade:>9.3f}m  {sign_f}{d_fde:>9.3f}m{marker}")

    # Save summary
    summary_path = out_dir / f"stage{args.stage}_summary.json"
    with open(summary_path, "w") as f:
        json.dump(sft_summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
