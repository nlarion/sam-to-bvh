"""Rotate a whole BVH clip about world Y so it faces the game's canonical yaw.

Why this exists: every clip in a game GLB is played on the same model node,
so the facings baked into the takes must agree — the engine crossfades
between clips and a facing mismatch is a visible spin. The author's idle /
walk / run cycles all sat at +4.5 to +5.8 deg of shoulder yaw (mean over each
cycle), so +5 became their canonical facing; pass your own with --target. backwardswalking001_cycle came out of capture
at -176 — the subject walked backward FACING the camera, so his world
facing is fine but opposite to the treadmill-forward takes; unrotated it
would 180-flip the mesh the moment the player backs up.

The whole clip rotates rigidly: root position XZ and root rotation get one
Ry premultiply; children inherit. Motion is untouched.

Evidence printed by re-MEASURING the shoulder yaw with FK after the write,
not by echoing the rotation applied.

    python pipeline/yaw_align.py cycles/backwardswalking001_cycle.bvh \\
        cycles/walk_back.bvh --target 5 --ref mean
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import fk, read_bvh


def shoulder_yaw(names, pos):
    sh = pos[:, names.index("LeftArm")] - pos[:, names.index("RightArm")]
    return np.degrees(np.unwrap(np.arctan2(-sh[:, 2], sh[:, 0])))


def rotate_clip(names, channels, motion, delta_deg):
    """Rigidly yaw the clip: root pos XZ and root rotation, in place."""
    Ry = Rotation.from_euler("y", delta_deg, degrees=True)
    rots = [c for c in channels[0] if c.endswith("rotation")]
    rstart = len(channels[0]) - len(rots)
    order = "".join(c[0] for c in rots).upper()
    motion[:, :3] = Ry.apply(motion[:, :3])
    R = Rotation.from_euler(order, motion[:, rstart:rstart + 3], degrees=True)
    motion[:, rstart:rstart + 3] = (Ry * R).as_euler(order, degrees=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--target", type=float, default=5.0,
                    help="canonical facing, deg (the shipped clips' +5)")
    ap.add_argument("--ref", choices=["first", "mean"], default="mean",
                    help="which yaw lands on target: cycles use mean, "
                         "one-shots use first")
    args = ap.parse_args()

    names, parents, offsets, channels, motion, ft = read_bvh(args.src)
    pos, _ = fk(names, parents, offsets, channels, motion)
    yaw = shoulder_yaw(names, pos)
    ref = yaw[0] if args.ref == "first" else float(yaw.mean())
    delta = args.target - ref
    delta = (delta + 180.0) % 360.0 - 180.0
    rotate_clip(names, channels, motion, delta)

    pos2, _ = fk(names, parents, offsets, channels, motion)
    yaw2 = shoulder_yaw(names, pos2)
    ref2 = yaw2[0] if args.ref == "first" else float(yaw2.mean())
    print(f"[yaw] {args.ref} facing {ref:+.1f} -> {ref2:+.1f} deg "
          f"(target {args.target:+.1f}, re-measured by FK)")

    lines = open(args.src).read().split("\n")
    mstart = next(k for k, l in enumerate(lines) if l.startswith("MOTION"))
    txt = lines[:mstart] + ["MOTION", f"Frames: {motion.shape[0]}",
                            f"Frame Time: {ft:.8f}"]
    txt += [" ".join(f"{v:.6f}" for v in row) for row in motion]
    open(args.out, "w").write("\n".join(txt) + "\n")
    side = os.path.splitext(args.src)[0] + ".json"
    if os.path.exists(side) and os.path.abspath(args.src) != \
            os.path.abspath(args.out):
        import shutil
        shutil.copy(side, os.path.splitext(args.out)[0] + ".json")
    print(f"[yaw] wrote {args.out}")


if __name__ == "__main__":
    main()
