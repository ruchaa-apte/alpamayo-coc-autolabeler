# SPDX-License-Identifier: Apache-2.0
"""Run Alpamayo 1.5 trajectory prediction on TartanDrive clips and score vs GT.

Mirrors alpamayo1.5/src/alpamayo1_5/test_inference.py, but loads inputs via our
`tartandrive_to_alpamayo` adapter instead of the PAI loader. Loads the model once,
then for each (clip_id, t0_us): runs the VLM rollout + diffusion expert, computes
minADE vs GT (ego_future_xyz), prints the chain-of-causation, and exports the
predicted trajectory to JSON compatible with scripts/compare_trajectories.py.

Run in the alpamayo1.5 venv, pinned to an A100:
    CUDA_VISIBLE_DEVICES=0 python scripts/run_alpamayo_on_tartandrive.py \
        --clip-id slag_heap_2023-09-14-12-23-05_000 --t0-us 12600000 \
        --out-dir data/offroad_alpamayo
A list of segments can be given via --segments-json [{"clip_id":..,"t0_us":..}, ...].
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find the adapter
from tartandrive_to_alpamayo import load_tartandrive_for_alpamayo  # noqa: E402

from alpamayo1_5 import helper  # noqa: E402
from alpamayo1_5.models.alpamayo1_5 import Alpamayo1_5  # noqa: E402


def run_one(model, processor, clip_id, t0_us, ego_zip, video_dir, sampling, smooth_history=0):
    data = load_tartandrive_for_alpamayo(clip_id, t0_us, ego_zip, video_dir, smooth_history=smooth_history)
    messages = helper.create_message(
        frames=data["image_frames"].flatten(0, 1), camera_indices=data["camera_indices"]
    )
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        continue_final_message=True, return_dict=True, return_tensors="pt",
    )
    model_inputs = helper.to_device(
        {"tokenized_data": inputs,
         "ego_history_xyz": data["ego_history_xyz"],
         "ego_history_rot": data["ego_history_rot"]},
        "cuda",
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=model_inputs, top_p=sampling["top_p"], temperature=sampling["temperature"],
            num_traj_samples=sampling["num_traj_samples"], max_generation_length=256, return_extra=True,
        )
    # minADE vs GT (ego frame at t0), mirroring test_inference.py
    gt_xy = data["ego_future_xyz"].cpu()[0, 0, :, :2].T.numpy()          # (2, 64)
    pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)   # (S, 2, 64)
    per_sample_ade = np.linalg.norm(pred_xy - gt_xy[None], axis=1).mean(-1)  # (S,)
    per_sample_fde = np.linalg.norm(pred_xy[:, :, -1] - gt_xy[:, -1], axis=1)  # (S,)
    best = int(per_sample_ade.argmin())
    cot = extra["cot"][0]
    cot = cot.tolist() if hasattr(cot, "tolist") else cot  # numpy -> json-safe
    return {
        "clip_id": clip_id,
        "t0_us": t0_us,
        "dt_s": 0.1,
        "cot": cot,
        "minADE_m": float(per_sample_ade.min()),
        "FDE_m": float(per_sample_fde[best]),
        "waypoints": pred_xyz.cpu().numpy()[0, 0, best, :, :2].tolist(),  # (64, 2) ego frame
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id"); ap.add_argument("--t0-us", type=int)
    ap.add_argument("--segments-json", help='list of {"clip_id","t0_us"}')
    ap.add_argument("--egomotion-zip", default="data/offroad/labels/egomotion/egomotion.chunk_0000.zip")
    ap.add_argument("--video-dir", default="data/offroad_videos/camera")
    ap.add_argument("--out-dir", default="data/offroad_alpamayo")
    ap.add_argument("--model", default="nvidia/Alpamayo-1.5-10B")
    ap.add_argument("--num-traj-samples", type=int, default=1)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--smooth-history", type=int, default=0, help="moving-avg window on ego-history positions (0/1=off)")
    a = ap.parse_args()

    if a.segments_json:
        segs = json.load(open(a.segments_json))
    elif a.clip_id and a.t0_us is not None:
        segs = [{"clip_id": a.clip_id, "t0_us": a.t0_us}]
    else:
        raise SystemExit("provide --clip-id/--t0-us or --segments-json")

    os.makedirs(a.out_dir, exist_ok=True)
    sampling = {"top_p": a.top_p, "temperature": a.temperature, "num_traj_samples": a.num_traj_samples}

    print(f"Loading {a.model} ...")
    model = Alpamayo1_5.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
    processor = helper.get_processor(model.tokenizer)
    torch.cuda.manual_seed_all(42)

    results = []
    for i, s in enumerate(segs):
        print(f"\n=== [{i+1}/{len(segs)}] {s['clip_id']} @ t0={s['t0_us']}us ({s.get('meta_action','?')}) ===")
        try:
            r = run_one(model, processor, s["clip_id"], int(s["t0_us"]),
                        a.egomotion_zip, a.video_dir, sampling, smooth_history=a.smooth_history)
        except Exception as e:  # keep the batch alive
            print(f"  ERROR: {e!r}")
            continue
        r["meta_action"] = s.get("meta_action")
        print(f"  CoC: {r['cot']}")
        print(f"  minADE: {r['minADE_m']:.3f} m   FDE: {r['FDE_m']:.3f} m")
        out = os.path.join(a.out_dir, f"{r['clip_id']}_{r['t0_us']}.json")
        json.dump(r, open(out, "w"), indent=2, default=str)
        results.append(r)

    if results:
        ade = np.array([r["minADE_m"] for r in results])
        fde = np.array([r["FDE_m"] for r in results])
        print(f"\n=== AGGREGATE over {len(results)} segments ===")
        print(f"  ADE  mean={ade.mean():.3f}  median={np.median(ade):.3f}  m")
        print(f"  FDE  mean={fde.mean():.3f}  median={np.median(fde):.3f}  m")
        print("  --- by meta_action ---")
        from collections import defaultdict
        by = defaultdict(list)
        for r in results:
            by[r.get("meta_action") or "?"].append((r["minADE_m"], r["FDE_m"]))
        for act in sorted(by, key=lambda k: -len(by[k])):
            a_arr = np.array(by[act])
            print(f"    {act:20s} n={len(by[act]):2d}  ADE={a_arr[:,0].mean():.2f}  FDE={a_arr[:,1].mean():.2f}")
        json.dump(results, open(os.path.join(a.out_dir, "_aggregate.json"), "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
