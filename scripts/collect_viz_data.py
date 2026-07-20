# SPDX-License-Identifier: Apache-2.0
"""Collect trajectory predictions + camera frames for visualization.

Runs OOTB, Stage-1, Stage-2 models on ~24 representative val keyframes
(~2-3 per terrain) and saves waypoints + camera frames to data/td2_viz/samples.json.

Run on a single GPU:
    CUDA_VISIBLE_DEVICES=0 python scripts/collect_viz_data.py
"""
from __future__ import annotations

import base64, io, json, os, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from td2_loader import load_td2_for_alpamayo  # noqa: E402

_RECIPES = "/raid/home/ruchaa/projects/alpamayo-recipes/recipes/alpamayo1_5_sft"
_COC     = "/raid/home/ruchaa/projects/alpamayo-coc-autolabeler"
sys.path.insert(0, _RECIPES)

STAGE1_VLM_CKPT = f"{_RECIPES}/output_stage1_td2/checkpoint-755"
STAGE2_CKPT     = f"{_RECIPES}/output_stage2_td2/checkpoint-2255"
BASE_MODEL_15   = "/raid/home/ruchaa/data/Alpamayo-1.5-10B"
VAL_KEYFRAMES   = f"{_COC}/data/td2_sft/val_examples.json"
RUNS_ROOT       = f"{_COC}/data/tartandrive"
OUT_PATH        = f"{_COC}/data/td2_viz/samples.json"
OOTB_RESULTS    = f"{_COC}/data/td2_eval_ootb/results.jsonl"
S1_RESULTS      = f"{_COC}/data/td2_eval_sft/stage1_results.jsonl"
S2_RESULTS      = f"{_COC}/data/td2_eval_sft/stage2_results.jsonl"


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


def _load_results(path: str) -> dict[tuple, dict]:
    out = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("minADE_m", 999) < 500:
                out[(r["clip_id"], r["t0_us"])] = r
    return out


def _select_keyframes(n_per_terrain: int = 3) -> list[dict]:
    """Pick representative keyframes: best S2 improvement + median per terrain."""
    ootb = _load_results(OOTB_RESULTS)
    s2   = _load_results(S2_RESULTS)

    by_terrain: dict[str, list] = defaultdict(list)
    for key, r_s2 in s2.items():
        if key not in ootb:
            continue
        delta = r_s2["minADE_m"] - ootb[key]["minADE_m"]
        by_terrain[_terrain(r_s2["clip_id"])].append({
            "clip_id": r_s2["clip_id"],
            "t0_us":   r_s2["t0_us"],
            "terrain": _terrain(r_s2["clip_id"]),
            "ootb_ade": ootb[key]["minADE_m"],
            "s2_ade":   r_s2["minADE_m"],
            "delta":    delta,
        })

    selected = []
    per_terrain = {
        "figure_8": 3, "gupta": 3, "turnpike": 3,
        "turnpike_flat": 2, "turnpike_misc": 2, "turnpike_warehouse": 2,
        "meadows": 2, "slag_heap": 2, "sam_loop": 1,
    }
    for terrain, items in by_terrain.items():
        n = per_terrain.get(terrain, 2)
        # Sort by delta (most improvement first)
        items.sort(key=lambda x: x["delta"])
        # Pick: best improvement, median, best OOTB
        idxs = set()
        idxs.add(0)                         # most improved
        idxs.add(len(items) // 2)           # median
        if n > 2:
            idxs.add(len(items) - 1)        # worst improvement (still interesting)
        for idx in sorted(idxs)[:n]:
            selected.append(items[idx])

    print(f"Selected {len(selected)} keyframes across {len(by_terrain)} terrains")
    return selected


def _img_to_b64(frame_tensor: torch.Tensor) -> str:
    """Convert (3, H, W) uint8 tensor → base64 JPEG string."""
    arr = frame_tensor.permute(1, 2, 0).numpy()   # (H, W, 3)
    img = Image.fromarray(arr)
    img = img.resize((512, int(512 * arr.shape[0] / arr.shape[1])), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode()


def _load_checkpoint_keys(checkpoint_path: str, prefixes: tuple[str, ...]) -> dict:
    import json as _json
    from safetensors.torch import load_file as _load_sf
    from collections import defaultdict as _dd
    idx = _json.load(open(Path(checkpoint_path) / "model.safetensors.index.json"))["weight_map"]
    shard_to_keys: dict = _dd(list)
    for k, shard in idx.items():
        if any(k.startswith(p) for p in prefixes):
            shard_to_keys[shard].append(k)
    sd: dict = {}
    for shard, keys in shard_to_keys.items():
        raw = _load_sf(str(Path(checkpoint_path) / shard), device="cpu")
        for k in keys:
            if k in raw:
                sd[k] = raw[k]
    return sd


def _run_inference(model, helper, processor, data: dict, sampling: dict) -> dict:
    """Run inference and return pred_xyz (K,64,2), gt_xyz (64,2)."""
    frames = data["image_frames"].flatten(0, 1)
    messages = helper.create_message(frames=frames, camera_indices=data["camera_indices"])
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
            data=model_inputs, max_generation_length=256, return_extra=True, **sampling,
        )
    pred = pred_xyz.cpu().numpy()[0, 0, :, :, :2]   # (K, 64, 2)
    gt   = data["ego_future_xyz"].numpy()[0, 0, :, :2]  # (64, 2)
    hist = data["ego_history_xyz"].numpy()[0, 0, :, :2]  # (16, 2)
    per_ade = np.linalg.norm(pred - gt[None], axis=2).mean(axis=1)
    best = int(per_ade.argmin())
    cot = extra["cot"][0] if "cot" in extra else None
    if hasattr(cot, "tolist"):
        cot = cot.tolist()
    elif cot is not None:
        cot = str(cot)
    return {
        "pred_xy": pred[best].tolist(),     # best-sample (64, 2)
        "gt_xy":   gt.tolist(),             # (64, 2)
        "hist_xy": hist.tolist(),           # (16, 2)
        "minADE":  float(per_ade.min()),
        "FDE":     float(np.linalg.norm(pred[best, -1] - gt[-1])),
        "cot":     cot,
    }


def _make_model(ckpt_type: str):
    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from alpamayo1_5 import helper

    model = Alpamayo1_5.from_pretrained(BASE_MODEL_15, dtype=torch.bfloat16).to("cuda")

    if ckpt_type in ("stage1", "stage2"):
        prefixes = ("vlm.",)
        if ckpt_type == "stage2":
            prefixes = ("vlm.", "expert.", "action_in_proj.", "action_out_proj.")
        ckpt = STAGE1_VLM_CKPT if ckpt_type == "stage1" else STAGE2_CKPT
        sd = _load_checkpoint_keys(ckpt, prefixes)
        model.load_state_dict(sd, strict=False, assign=True)
        model = model.to("cuda")

    model.eval()
    processor = helper.get_processor(model.tokenizer)
    return model, helper, processor


def main():
    Path(OUT_PATH).parent.mkdir(parents=True, exist_ok=True)

    keyframes = _select_keyframes()
    sampling  = dict(top_p=0.98, temperature=0.6, num_traj_samples=1)

    samples: list[dict] = []

    for model_tag in ("ootb", "stage1", "stage2"):
        print(f"\n{'='*60}")
        print(f"Model: {model_tag.upper()}")
        print("="*60)
        torch.cuda.manual_seed_all(42)
        model, helper, processor = _make_model(
            "ootb" if model_tag == "ootb" else model_tag
        )

        for i, kf in enumerate(keyframes):
            clip_id, t0_us = kf["clip_id"], kf["t0_us"]
            try:
                data = load_td2_for_alpamayo(clip_id, t0_us, RUNS_ROOT)
            except Exception as e:
                print(f"  SKIP {clip_id}@{t0_us}: {e}")
                continue

            result = _run_inference(model, helper, processor, data, sampling)
            result["model"] = model_tag

            # Camera frame (t0 = index 3 of the 4 frames) — only store once per keyframe
            if model_tag == "ootb":
                frame_t0 = data["image_frames"][0, 3]   # (3, H, W) uint8
                img_b64  = _img_to_b64(frame_t0)
                samples.append({
                    "clip_id": clip_id,
                    "t0_us":   t0_us,
                    "terrain": kf["terrain"],
                    "img_b64": img_b64,
                    "ootb":    result,
                })
            else:
                # Find existing sample entry and attach result
                for s in samples:
                    if s["clip_id"] == clip_id and s["t0_us"] == t0_us:
                        s[model_tag] = result
                        break

            print(f"  [{i+1}/{len(keyframes)}] {clip_id}  t0={t0_us//1_000_000}s"
                  f"  minADE={result['minADE']:.2f}m")

        # Free GPU memory before loading next model
        del model
        torch.cuda.empty_cache()

    # Filter samples that have all 3 models
    complete = [s for s in samples if "ootb" in s and "stage1" in s and "stage2" in s]
    print(f"\n{len(complete)} complete samples (all 3 models)")

    with open(OUT_PATH, "w") as f:
        json.dump(complete, f)
    print(f"Saved to {OUT_PATH}")


if __name__ == "__main__":
    main()
