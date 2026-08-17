# SPDX-License-Identifier: Apache-2.0
"""Run SFT-fine-tuned Alpamayo 1.5 trajectory prediction on TartanDrive clips.

Loads a TrainableReasoningVLA checkpoint (Stage-1 offroad SFT) and runs
trajectory inference on a list of (clip_id, t0_us) segments, saving per-clip
JSON files compatible with the HTML deck builder.

Run from alpamayo-coc-autolabeler project root using the SFT venv:
    cd /raid/home/ruchaa/projects/alpamayo-coc-autolabeler
    /raid/home/ruchaa/projects/alpamayo-recipes/recipes/alpamayo1_5_sft/a1_5_sft/bin/python \\
        scripts/run_sft_on_tartandrive.py \\
        --checkpoint /raid/.../output_stage1_offroad/checkpoint-350 \\
        --segments-json data/offroad_sft/val_examples.json \\
        --out-dir data/offroad_sft_phase1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial

import numpy as np
import torch

# SFT recipe is an editable install; these imports work when run with the a1_5_sft venv
SFT_RECIPE_ROOT = "/raid/home/ruchaa/projects/alpamayo-recipes/recipes/alpamayo1_5_sft"
sys.path.insert(0, SFT_RECIPE_ROOT)

from models.sft_base_model import TrainableReasoningVLA  # noqa: E402
from alpamayo1_5_sft.tartandrive_dataset import TartanDriveDataset  # noqa: E402
from alpamayo.processor.qwen_processor import collate_fn_from_model_config  # noqa: E402

def to_device(obj, device):
    """Recursively move all tensors in a dict/list to device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj


EGO_ZIP_DEFAULT = "data/offroad/labels/egomotion/egomotion.chunk_0000.zip"
VIDEO_DIR_DEFAULT = "data/offroad_videos/camera"

VLA_PREPROCESS_ARGS = {
    "_target_": "alpamayo.processor.qwen_processor.get_preprocess_data_fn_from_model_config",
    "generation_mode": True,
    "chat_template_version": "r1_5",
    "components_order": ["image", "traj_history", "prompt", "traj_future"],
    "components_prompt": ["traj_future"],
    "label_components": ["traj_future"],
    "include_camera_ids": False,
    "include_frame_nums": False,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="Path to SFT checkpoint dir")
    ap.add_argument("--segments-json", required=True, help='list of {"clip_id","t0_us"}')
    ap.add_argument("--runs-root", default="data/tartandrive")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-traj-samples", type=int, default=1)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=0.6)
    a = ap.parse_args()

    segs = json.load(open(a.segments_json))
    os.makedirs(a.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading checkpoint: {a.checkpoint}")
    model = TrainableReasoningVLA.from_alpamayo_checkpoint(
        checkpoint_path=a.checkpoint,
        vlm_name_or_path="Qwen/Qwen3-VL-8B-Instruct",
    ).to(device)
    model.eval()

    # Build dataset once with all segments — creates QwenProcessor only once.
    # For any skipped (degenerate) clip the dataset silently returns a different
    # item; we detect this by checking clip_id/t0_us in the returned sample.
    print(f"Building dataset for {len(segs)} segments...")
    ds = TartanDriveDataset(
        examples_path=a.segments_json,
        runs_root=a.runs_root,
        vla_preprocess_args=VLA_PREPROCESS_ARGS,
        model_config=model.config,
    )
    collate_fn = partial(collate_fn_from_model_config, model_config=model.config,
                         chat_template_version="r1_5")

    results = []
    for i, s in enumerate(segs):
        clip_id, t0_us = s["clip_id"], int(s["t0_us"])
        print(f"\n[{i+1}/{len(segs)}] {clip_id} @ t0={t0_us}")

        try:
            item = ds[i]
        except Exception as e:
            print(f"  SKIP (dataset error): {e!r}")
            continue

        # Verify the returned item is the clip we asked for (dataset skips bad clips)
        returned_clip = item.get("clip_id")
        returned_t0 = item.get("t0_us")
        if returned_clip != clip_id or int(returned_t0) != t0_us:
            print(f"  SKIP (clip mismatch: got {returned_clip}@{returned_t0})")
            continue

        batch = collate_fn([item])
        batch = to_device(batch, device)

        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                pred_xyz, pred_rot, extra = model.sample_trajectories_from_data(
                    batch,
                    top_p=a.top_p,
                    temperature=a.temperature,
                    num_traj_samples=a.num_traj_samples,
                    num_traj_sets=1,
                    max_generation_length=256,
                    return_extra=True,
                )
        except Exception as e:
            print(f"  SKIP (model error): {e!r}")
            continue

        # pred_xyz: (B=1, ns=1, nj=num_samples, T, 3)  ego-frame x=fwd y=left
        pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2]  # (S, T, 2)

        # GT from the data batch: ego_future_xyz shape (B=1, n_traj=1, T, 3)
        gt_xyz = batch["ego_future_xyz"].cpu().numpy()[0, 0, :, :]  # (T, 3)
        gt_xy = gt_xyz[:, :2]  # (T, 2)  x=fwd y=left

        T = min(pred_xy.shape[1], gt_xy.shape[0])
        per_sample_ade = np.linalg.norm(pred_xy[:, :T] - gt_xy[:T][None], axis=-1).mean(-1)
        per_sample_fde = np.linalg.norm(pred_xy[:, T-1] - gt_xy[T-1], axis=-1)
        best = int(per_sample_ade.argmin())

        cot_raw = extra.get("cot", np.full((1, 1, a.num_traj_samples), ""))
        cot = str(cot_raw[0, 0, best])

        r = {
            "clip_id": clip_id,
            "t0_us": t0_us,
            "dt_s": 0.1,
            "cot": [[cot]],
            "minADE_m": float(per_sample_ade.min()),
            "FDE_m": float(per_sample_fde[best]),
            "waypoints": pred_xy[best].tolist(),
        }
        print(f"  minADE: {r['minADE_m']:.3f} m   FDE: {r['FDE_m']:.3f} m")

        out_path = os.path.join(a.out_dir, f"{clip_id}_{t0_us}.json")
        json.dump(r, open(out_path, "w"), indent=2, default=str)
        results.append(r)

    if results:
        ade = np.array([r["minADE_m"] for r in results])
        fde = np.array([r["FDE_m"] for r in results])
        print(f"\n=== AGGREGATE over {len(results)}/{len(segs)} segments ===")
        print(f"  minADE  mean={ade.mean():.3f}  median={np.median(ade):.3f}  m")
        print(f"  FDE     mean={fde.mean():.3f}  median={np.median(fde):.3f}  m")
        json.dump(results, open(os.path.join(a.out_dir, "_aggregate.json"), "w"),
                  indent=2, default=str)


if __name__ == "__main__":
    main()
