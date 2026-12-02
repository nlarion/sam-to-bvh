"""Side-by-side source video and animated BVH skeleton, as an mp4.

The point is to answer "does the motion actually match the footage" by eye, at
full frame rate, which sparse stills cannot do. Left limbs are drawn blue and
right limbs orange, so a mirrored skeleton is obvious rather than subtle.

Reads the BVH with this package's own parser and forward kinematics — no
Blender, no MediaPipe — so it runs on any BVH, including the old
mediapipe-to-bvh output, and can put two pipelines beside each other.

Usage:
  python pipeline/preview.py --bvh results/walking_010.bvh \\
      --video videos/walking_010.mp4 \\
      --out results/walking_010_preview.mp4 --view side

  # two BVHs, no video
  python pipeline/preview.py --bvh a.bvh --bvh b.bvh --out compare.mp4
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import fk, read_bvh

VIEWS = {"front": (8, -90), "side": (8, 0), "quarter": (12, -50),
         "back": (8, 90)}

L_COLOR, R_COLOR, C_COLOR = "#2b7fff", "#ff7a2b", "#c8cdd6"


def bone_color(name):
    # Old mediapipe-to-bvh files prefix every bone with "mixamorig:", so match
    # on the part after the colon or the whole name would read as centre.
    n = name.split(":")[-1].lower()
    if n.startswith("left"):
        return L_COLOR
    if n.startswith("right"):
        return R_COLOR
    return C_COLOR


def render_bvh(path, out_dir, view="side", size=(300, 480), dpi=100,
               title=None):
    names, parents, offsets, channels, motion, frame_time = read_bvh(path)
    pos, _ = fk(names, parents, offsets, channels, motion)
    F = pos.shape[0]
    os.makedirs(out_dir, exist_ok=True)

    # matplotlib's 3rd axis is up; BVH's is Y. Remap (x, y, z) -> (x, z, y).
    P = pos[:, :, [0, 2, 1]]

    # One fixed box for the whole clip, so the figure does not breathe. A
    # standing human is far taller than wide, so scale the horizontal and
    # vertical extents separately and give the panel a portrait aspect —
    # a cube would spend most of the frame on empty floor and ceiling.
    lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
    ctr = (lo + hi) / 2
    horiz = max(float(max(hi[0] - lo[0], hi[1] - lo[1])), 1e-6) * 0.62
    vert = max(float(hi[2] - lo[2]), 1e-6) * 0.55
    elev, azim = VIEWS[view]

    bones = [(i, parents[i]) for i in range(len(names)) if parents[i] >= 0]
    colors = [bone_color(names[i]) for i, _ in bones]

    fig = plt.figure(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
    ax = fig.add_axes([-0.16, -0.14, 1.32, 1.28], projection="3d")
    # Orthographic, not the matplotlib default. Under perspective the near leg
    # is drawn larger than the far one and an upright torso reads as leaning
    # back — an illusion that invites bug-hunting for a defect that isn't there.
    ax.set_proj_type("ortho")
    if title:
        fig.text(0.5, 0.965, title, ha="center", va="top", fontsize=11,
                 color="#3a4048")
    for f in range(F):
        ax.clear()
        for (i, p), c in zip(bones, colors):
            seg = P[f, [p, i]]
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color=c, lw=2.6,
                    solid_capstyle="round")
        ax.set_xlim(ctr[0] - horiz, ctr[0] + horiz)
        ax.set_ylim(ctr[1] - horiz, ctr[1] + horiz)
        ax.set_zlim(ctr[2] - vert, ctr[2] + vert)
        ax.set_box_aspect([1, 1, vert / horiz])
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        fig.savefig(os.path.join(out_dir, f"f{f:05d}.png"),
                    facecolor="#f4f5f7")
    plt.close(fig)

    return F, 1.0 / frame_time


def render_video(video, out_dir, n_out, height):
    """Extract n_out frames, resampled to line up 1:1 with the BVH frames."""
    os.makedirs(out_dir, exist_ok=True)
    raw = os.path.join(out_dir, "raw")
    os.makedirs(raw, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vsync", "0",
                    "-vf", f"scale=-2:{height}", os.path.join(raw, "%05d.png"),
                    "-y"], check=True)
    src = sorted(glob.glob(os.path.join(raw, "*.png")))
    if not src:
        raise SystemExit(f"{video}: no frames decoded")
    for i in range(n_out):
        j = min(len(src) - 1, int(round(i * (len(src) - 1) / max(n_out - 1, 1))))
        shutil.copy(src[j], os.path.join(out_dir, f"f{i:05d}.png"))
    return len(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bvh", action="append", required=True,
                    help="repeatable; each becomes a panel")
    ap.add_argument("--label", action="append", default=None,
                    help="panel titles, one per --bvh")
    ap.add_argument("--video", default=None, help="source clip, leftmost panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--view", default="side", choices=sorted(VIEWS))
    ap.add_argument("--size", type=int, default=480, help="panel height, px")
    ap.add_argument("--aspect", type=float, default=0.62,
                    help="skeleton panel width / height; a standing figure is "
                         "much taller than wide, so the default is portrait")
    ap.add_argument("--fps", type=float, default=None,
                    help="override playback rate (default: the BVH's own)")
    args = ap.parse_args()

    labels = args.label or [os.path.basename(b) for b in args.bvh]
    if len(labels) != len(args.bvh):
        raise SystemExit("--label must be given once per --bvh")

    tmp = tempfile.mkdtemp(prefix="bvhprev_")
    panels, F, fps = [], None, None
    try:
        for k, (b, lab) in enumerate(zip(args.bvh, labels)):
            d = os.path.join(tmp, f"bvh{k}")
            n, f_rate = render_bvh(
                b, d, args.view,
                size=(int(args.size * args.aspect), args.size), title=lab)
            if F is None:
                F, fps = n, f_rate
            elif n != F:
                raise SystemExit(
                    f"{b} has {n} frames but {args.bvh[0]} has {F}; "
                    "panels must be the same length")
            panels.append(d)

        if args.video:
            d = os.path.join(tmp, "vid")
            n_src = render_video(args.video, d, F, args.size)
            print(f"video: {n_src} frames -> resampled to {F}")
            panels.insert(0, d)

        fps = args.fps or fps
        inputs, filters = [], []
        for i, d in enumerate(panels):
            inputs += ["-framerate", str(fps), "-i",
                       os.path.join(d, "f%05d.png")]
            filters.append(f"[{i}:v]scale=-2:{args.size},"
                           f"pad=iw+8:ih:0:0:color=white[p{i}]")
        # ffmpeg's hstack requires >=2 inputs; a single panel skips it
        stack = ("".join(f"[p{i}]" for i in range(len(panels)))
                 + f"hstack=inputs={len(panels)},") if len(panels) > 1 \
            else "[p0]"
        chain = ";".join(filters) + ";" + stack + \
            "pad=ceil(iw/2)*2:ceil(ih/2)*2[v]"
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", *inputs,
                        "-filter_complex", chain, "-map", "[v]",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "23", args.out, "-y"], check=True)
        print(f"wrote {args.out}  ({F} frames @ {fps:g} fps, "
              f"{len(panels)} panels, {os.path.getsize(args.out) / 1e6:.2f} MB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
