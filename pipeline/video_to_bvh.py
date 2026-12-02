"""video -> BVH, one command.

Exists mainly so the frame rate cannot be got wrong. `convert.py --fps` is the
rate of the EXTRACTED sequence, which is the source rate divided by --stride;
anything downstream reads Frame Time out of the BVH, so a wrong value silently
invalidates every cadence and foot-skate number downstream. Here it is derived
from ffprobe and the stride, never typed.

Usage:
  python pipeline/video_to_bvh.py path/to/clip.mp4 --out pipeline/results
  python pipeline/video_to_bvh.py clip.mp4 --out results --stride 3   # 30 -> 10 fps
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def probe_fps(video):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=r_frame_rate", "-of", "json", video],
        capture_output=True, text=True, check=True).stdout
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise SystemExit(f"{video}: no video stream (audio-only file?)")
    num, den = streams[0]["r_frame_rate"].split("/")
    return float(num) / float(den)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every Nth frame (1 = full rate)")
    ap.add_argument("--root", choices=("none", "camera", "world"),
                    default="world")
    ap.add_argument("--label", default=None)
    ap.add_argument("--fingers", action="store_true")
    ap.add_argument("--smooth-ms", type=float, default=None)
    ap.add_argument("--keep-frames", action="store_true",
                    help="keep the extracted PNGs. They are ~2 MB each at 1080p "
                         "and nothing downstream reads them -- preview.py works "
                         "from the source mp4 -- so they are deleted by default.")
    args = ap.parse_args()

    label = args.label or os.path.splitext(os.path.basename(args.video))[0]
    src_fps = probe_fps(args.video)
    out_fps = src_fps / args.stride
    frames = os.path.join(args.out, f"{label}_frames")
    os.makedirs(frames, exist_ok=True)

    print(f"[1/3] {args.video}: {src_fps:g} fps, stride {args.stride} "
          f"-> {out_fps:g} fps")
    vf = [] if args.stride == 1 else ["-vf", f"select='not(mod(n\\,{args.stride}))'"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", args.video, *vf,
                    "-vsync", "0", os.path.join(frames, "f%04d.png"), "-y"],
                   check=True)
    n = len(glob.glob(os.path.join(frames, "*.png")))
    print(f"      {n} frames")

    print("[2/3] SAM 3D Body")
    subprocess.run([PY, os.path.join(HERE, "extract.py"),
                    "--frames", frames, "--out", args.out, "--label", label,
                    "--fps", str(out_fps)], check=True)

    print("[3/3] BVH")
    cmd = [PY, os.path.join(HERE, "convert.py"),
           os.path.join(args.out, f"{label}_full.npz"),
           "--out", os.path.join(args.out, f"{label}.bvh"),
           "--root", args.root]
    if args.fingers:
        cmd.append("--fingers")
    if args.smooth_ms is not None:
        cmd += ["--smooth-ms", str(args.smooth_ms)]
    subprocess.run(cmd, check=True)

    if not args.keep_frames:
        shutil.rmtree(frames, ignore_errors=True)


if __name__ == "__main__":
    main()
