"""Measure temporal jitter of a BVH, so two pipelines can be compared fairly.

The first spike deliberately excluded jitter as a fail condition, but single-image
inference is per-frame independent and has no temporal prior at all, so it is
the expected cost of the switch. This measures it instead of assuming it.

Works on any BVH, including the old mediapipe-to-bvh output, so the comparison
is apples to apples: same clip, same frame count, same analysis code.

Metrics, all per-second so frame rate cannot skew them:
  ang_speed   mean |world rotation change| per bone           deg/s
  ang_accel   mean |change in that| — the actual jitter term  deg/s^2
  pos_accel   mean |2nd difference of world position|         cm/s^2
  roughness   ang_accel / ang_speed — jitter per unit of motion, the only
              column that compares meaningfully across different clips

Smoothing shows up as low ang_accel. A pipeline that clamps and filters will
win on this metric while losing real motion, so read it next to the gait
numbers, never alone.

Usage:
  python pipeline/jitter.py a.bvh b.bvh ...
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import fk, read_bvh


def measure(path):
    names, parents, offsets, channels, motion, frame_time = read_bvh(path)
    pos, rot = fk(names, parents, offsets, channels, motion)
    fps = 1.0 / frame_time
    F = pos.shape[0]
    moving = [i for i, c in enumerate(channels) if c]

    # frame-to-frame world rotation change, per bone, in degrees
    rel = np.einsum("fbji,fbjk->fbik", rot[:-1, moving], rot[1:, moving])
    fro = np.linalg.norm(rel - np.eye(3), axis=(2, 3))
    ang = np.degrees(fro / np.sqrt(2))                     # (F-1, B)

    return dict(
        path=os.path.basename(path), frames=F, fps=fps,
        bones=len(moving),
        ang_speed=float(np.mean(ang) * fps),
        ang_accel=float(np.mean(np.abs(np.diff(ang, axis=0))) * fps * fps),
        pos_accel=float(np.mean(np.linalg.norm(
            np.diff(pos[:, moving], n=2, axis=0), axis=2)) * fps * fps),
        # ang_accel alone conflates jitter with how much the clip actually
        # moves. Dividing by ang_speed asks "per unit of motion, how ragged is
        # it" and is the column to compare across clips.
        roughness=float(np.mean(np.abs(np.diff(ang, axis=0))) * fps
                        / max(np.mean(ang), 1e-9)),
    )


if __name__ == "__main__":
    rows = [measure(p) for p in sys.argv[1:]]
    if not rows:
        raise SystemExit(__doc__)
    print(f"{'file':34s} {'frames':>6s} {'ang_speed':>10s} "
          f"{'ang_accel':>11s} {'pos_accel':>11s} {'roughness':>10s}")
    print(f"{'':34s} {'':>6s} {'deg/s':>10s} {'deg/s^2':>11s} "
          f"{'cm/s^2':>11s} {'1/s':>10s}")
    for r in rows:
        print(f"{r['path']:34s} {r['frames']:6d} "
              f"{r['ang_speed']:10.2f} {r['ang_accel']:11.1f} "
              f"{r['pos_accel']:11.1f} {r['roughness']:10.2f}")
