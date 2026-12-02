"""Extractor — run SAM 3D Body over a frame sequence and save EVERYTHING.

An earlier probe saved only five arrays. The conversion additionally needs:

  shape_params / mhr_model_params  -> to re-run MHR at rest and get the rest
                                      skeleton in the SAME frame as the pose
                                      output (see rest.py)
  global_rot                       -> body facing. pred_global_rots[:, 0] is
                                      IDENTITY on every frame; the root
                                      orientation lives here instead.
  pred_cam_t / focal_length / bbox -> everything root.py needs to
                                      solve world-space root motion.

Usage:
  mkdir -p pipeline/seq_aiming_004
  ffmpeg -i videos/aiming_004.mp4 -vsync 0 pipeline/seq_aiming_004/f%03d.png
  python pipeline/extract.py --frames pipeline/seq_aiming_004 --out pipeline/results
(pipeline/seq_*/ is ignored scratch; batch.sh does all of this per clip.)
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(REPO, "sam-3d-body"))

from sam_3d_body.build_models import load_sam_3d_body
from sam_3d_body.sam_3d_body_estimator import SAM3DBodyEstimator
from tools.build_detector import HumanDetector

CKPT = os.path.join(REPO, "weights", "3db-dinov3", "model.ckpt")
MHR = os.path.join(REPO, "weights", "assets", "mhr_model.pt")

KEYS = (
    "pred_global_rots", "pred_joint_coords", "pred_keypoints_3d",
    "mhr_model_params", "shape_params", "scale_params", "expr_params",
    "body_pose_params", "hand_pose_params",
    "global_rot", "pred_cam_t", "focal_length", "bbox",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True, nargs="+",
                    help="one or more frame directories. Several at once share a "
                         "single model load, which is ~1 min of the ~3 min a "
                         "short clip costs -- worth having for a batch.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default=None,
                    help="only valid with a single --frames directory; "
                         "otherwise each label is its directory name")
    ap.add_argument("--bbox-thr", type=float, default=0.8)
    ap.add_argument("--fps", type=float, default=None,
                    help="frame rate of THIS sequence (source rate / stride). "
                         "Stored in the npz so nothing downstream has to guess: "
                         "anything downstream reads Frame Time out of the BVH, and a "
                         "wrong value silently invalidates every cadence and "
                         "foot-skate number. Smoothing widths are in ms and are "
                         "converted using it too, so guessing 30 for a 10 fps "
                         "clip over-filters it threefold.")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.label and len(args.frames) > 1:
        raise SystemExit("--label takes a single --frames directory")

    device = torch.device("cuda")
    model, cfg = load_sam_3d_body(CKPT, device=device, mhr_path=MHR)
    detector = HumanDetector(name="vitdet", device=device, path="")
    est = SAM3DBodyEstimator(
        sam_3d_body_model=model, model_cfg=cfg,
        human_detector=detector, human_segmentor=None, fov_estimator=None,
    )

    failures = []
    for seq, frames_dir in enumerate(args.frames, 1):
        label = args.label or os.path.basename(frames_dir.rstrip("/"))
        if label.endswith("_frames"):
            label = label[:-len("_frames")]
        files = sorted(glob.glob(os.path.join(frames_dir, "*.png")) +
                       glob.glob(os.path.join(frames_dir, "*.jpg")))
        print(f"\n[{seq}/{len(args.frames)}] {label}: {len(files)} frames",
              flush=True)
        if not files:
            print("  no frames found — skipping")
            failures.append(label)
            continue

        t0 = time.time()
        rec = {k: [] for k in KEYS}
        kept = []
        for i, f in enumerate(files):
            out = est.process_one_image(f, bbox_thr=args.bbox_thr, use_mask=False)
            if not out:
                print(f"  frame {i}: NO DETECTION  (dropped)")
                continue
            o = out[0]
            kept.append(i)
            for k in KEYS:
                v = o[k]
                rec[k].append(v.detach().cpu().numpy() if torch.is_tensor(v)
                              else np.asarray(v))
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(files)}  "
                      f"({(time.time() - t0) / (i + 1):.2f} s/frame)", flush=True)

        if not kept:
            print("  NO DETECTIONS AT ALL — skipping")
            failures.append(label)
            continue

        arrs = {k: np.stack(v) for k, v in rec.items()}
        arrs["frame"] = np.array(kept)
        if args.fps:
            arrs["fps"] = np.array(args.fps)
        path = os.path.join(args.out, f"{label}_full.npz")
        np.savez_compressed(path, **arrs)
        print(f"  -> {path}   {len(kept)}/{len(files)} frames kept, "
              f"{time.time() - t0:.0f}s", flush=True)
        if len(kept) != len(files):
            print(f"  WARNING: {len(files) - len(kept)} frames had no detection "
                  f"and were DROPPED. convert.py refills them by slerp; the "
                  f"indices are in arrs['frame'].")

    if failures:
        print(f"\nFAILED: {', '.join(failures)}")


if __name__ == "__main__":
    main()
