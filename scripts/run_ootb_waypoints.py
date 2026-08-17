# SPDX-License-Identifier: Apache-2.0
"""Run OOTB Alpamayo 1.5 on val keyframes, saving waypoints for trajectory plots.

    CUDA_VISIBLE_DEVICES=0 /raid/.../a1_5_sft/bin/python \
        scripts/run_ootb_waypoints.py \
        --segments-json data/td2_sft/val_shard_0.json \
        --out-dir data/td2_ootb_waypoints
"""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np
import torch

SFT_ROOT = "/raid/home/ruchaa/projects/alpamayo-recipes/recipes/alpamayo1_5_sft"
COC_ROOT = "/raid/home/ruchaa/projects/alpamayo-coc-autolabeler"
sys.path.insert(0, SFT_ROOT)
sys.path.insert(0, os.path.join(COC_ROOT, "scripts"))

from td2_loader import load_td2_for_alpamayo  # noqa: E402

RUNS_ROOT = os.path.join(COC_ROOT, "data/tartandrive")
MODEL_DIR = "/raid/home/ruchaa/data/Alpamayo-1.5-10B-A1-format"




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--segments-json", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-traj-samples", type=int, default=6)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=0.6)
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    segs = json.load(open(a.segments_json))

    from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5
    from alpamayo1_5 import helper

    print(f"Loading OOTB model from {MODEL_DIR} ...")
    model = Alpamayo1_5.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).cuda().eval()
    processor = helper.get_processor(model.tokenizer)

    sampling = dict(top_p=a.top_p, temperature=a.temperature,
                    num_traj_samples=a.num_traj_samples,
                    max_generation_length=256, return_extra=True)

    results = []
    for i, seg in enumerate(segs):
        clip_id, t0_us = seg["clip_id"], int(seg["t0_us"])
        out_path = os.path.join(a.out_dir, f"{clip_id}_{t0_us}.json")
        if os.path.exists(out_path):
            print(f"[{i+1}/{len(segs)}] SKIP (exists): {clip_id}@{t0_us//1_000_000}s")
            results.append(json.load(open(out_path)))
            continue

        print(f"[{i+1}/{len(segs)}] {clip_id} @ {t0_us//1_000_000}s")
        try:
            data = load_td2_for_alpamayo(clip_id, t0_us, RUNS_ROOT)
        except Exception as e:
            print(f"  SKIP (load error): {e}")
            continue

        try:
            messages = helper.create_message(
                frames=data["image_frames"].flatten(0, 1),
                camera_indices=data["camera_indices"],
            )
            inputs = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False,
                continue_final_message=True, return_dict=True, return_tensors="pt",
            )
            model_inputs = helper.to_device({
                "tokenized_data":  inputs,
                "ego_history_xyz": data["ego_history_xyz"],
                "ego_history_rot": data["ego_history_rot"],
            }, "cuda")

            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred_xyz, _, extra = model.sample_trajectories_from_data_with_vlm_rollout(
                    data=model_inputs, **sampling)
        except Exception as e:
            print(f"  SKIP (model error): {e}")
            continue

        # pred_xyz: (1, 1, K, T, 3) — take best-of-K by minADE
        pred = pred_xyz.cpu().numpy()[0, 0]          # (K, T, 3)
        gt   = data["ego_future_xyz"][0, 0].numpy()  # (T, 3)
        ades = np.linalg.norm(pred[:, :, :2] - gt[None, :, :2], axis=-1).mean(-1)
        best = int(ades.argmin())

        r = {
            "clip_id":    clip_id,
            "t0_us":      t0_us,
            "minADE_m":   float(ades.min()),
            "FDE_m":      float(np.linalg.norm(pred[best, -1, :2] - gt[-1, :2])),
            "waypoints":  pred[best, :, :2].tolist(),   # (T, 2) best trajectory
            "all_waypoints": pred[:, :, :2].tolist(),   # (K, T, 2) all samples
            "gt_waypoints":  gt[:, :2].tolist(),         # (T, 2) ground truth
        }
        print(f"  minADE={r['minADE_m']:.3f}m  FDE={r['FDE_m']:.3f}m")
        json.dump(r, open(out_path, "w"), indent=2)
        results.append(r)

    if results:
        ades = np.array([r["minADE_m"] for r in results])
        fdes = np.array([r["FDE_m"]    for r in results])
        print(f"\n=== AGGREGATE {len(results)}/{len(segs)} ===")
        print(f"  minADE  mean={ades.mean():.3f}  median={np.median(ades):.3f}")
        print(f"  FDE     mean={fdes.mean():.3f}  median={np.median(fdes):.3f}")


if __name__ == "__main__":
    main()
