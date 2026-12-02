"""Trim an emote take (wave/punch/salute/...) out of a longer capture.

Why this exists: the action takes are shot per the shooting guide — hold
still ~1s, do the thing, hold still ~1s — so the raw BVH is hold+action+
hold plus a little root drift. A game plays an emote as a ONE-SHOT that
must start and end near the idle pose with the mesh exactly where the
capsule is. take_trim.py already does this for turn takes, but its active-
window detector is YAW RATE, which an emote does not have (a wave sustains
~0 deg/s of body yaw). The window here comes from pose-change rate instead;
the drift removal and the one-shot contract are take_trim's, unchanged.

WINDOW: rate[f] = mean over joints of the world-space speed of
(joint - root) — pose change, deliberately excluding whole-body travel so
capture drift cannot fake activity. Smoothed 0.3s. The threshold is not
absolute (BVH units are arbitrary and a punch moves ~10x what a shrug
does): it is lo + 0.25*(hi-lo) with lo = p10(rate) (the holds; the guide's
1s holds on a 3-8s take keep p10 inside them) and hi = p95(rate) (the
action). 0.25: on the first converted batch (2026-09-03) hold/action
separation was 4-20x, so any fraction 0.15-0.5 found the same window;
0.25 sits low to keep anticipation frames. Padded --pad s each side.

GATE [emote]: hi/lo separation must be >= 3x (else there is no clear
action to trim to — a continuous-motion take or a dead one) and the window
must hold >= 90% of the take's above-baseline activity, sum(rate-lo)+.
Root Y is untouched (squats and jumps ARE root-Y motion). Net shoulder yaw
is printed — an emote should read near 0; a big number means the subject
wandered and the clip will fight the engine's facing contract.

    python pipeline/emote_trim.py results/wave_008.bvh cycles/game/wave.bvh
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import fk, read_bvh


def shoulder_yaw(names, pos):
    sh = pos[:, names.index("LeftArm")] - pos[:, names.index("RightArm")]
    return np.degrees(np.unwrap(np.arctan2(-sh[:, 2], sh[:, 0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--pad", type=float, default=0.4,
                    help="seconds kept either side of the active window")
    ap.add_argument("--frac", type=float, default=0.25,
                    help="threshold = lo + frac*(hi-lo)")
    args = ap.parse_args()

    names, parents, offsets, channels, motion, ft = read_bvh(args.src)
    F = motion.shape[0]
    pos, _ = fk(names, parents, offsets, channels, motion)

    rel = pos - pos[:, 0:1]                       # pose only, travel removed
    rate = np.linalg.norm(np.diff(rel, axis=0), axis=2).mean(axis=1) / ft
    k = max(1, int(round(0.3 / ft)))
    rate = np.convolve(rate, np.ones(k) / k, "same")

    lo, hi = np.percentile(rate, [10, 95])
    sep = hi / max(lo, 1e-9)
    thresh = lo + args.frac * (hi - lo)
    act = np.nonzero(rate > thresh)[0]
    pad = int(round(args.pad / ft))
    i = max(0, int(act[0]) - pad) if act.size else 0
    j = min(F, int(act[-1]) + pad + 2) if act.size else F
    seg = motion[i:j].copy()
    N = seg.shape[0]

    above = np.clip(rate - lo, 0, None)
    frac_energy = above[i:j - 1].sum() / max(above.sum(), 1e-9)
    yaw = shoulder_yaw(names, pos)
    net_yaw = float(yaw[j - 1] - yaw[i])

    # drift removal: identical to take_trim — subtract the start-to-end
    # line from root XZ so first and last frame share one root XZ by
    # construction (the least-squares alternative left visible endpoint
    # snap on the turn takes; see take_trim.py)
    t = np.arange(N) / max(N - 1, 1)
    drift = {}
    for c, ax in ((0, "x"), (2, "z")):
        span = seg[-1, c] - seg[0, c]
        seg[:, c] -= seg[0, c] + span * t
        drift[ax] = float(span)
    p2, _ = fk(names, parents, offsets, channels, seg)
    exc = float(np.linalg.norm(p2[:, 0][:, [0, 2]], axis=1).max())

    ok = sep >= 3.0 and frac_energy >= 0.90 and act.size > 0
    print(f"[emote] {'OK' if ok else 'FAIL'} window {i}->{j} "
          f"({N * ft:.2f}s of {F * ft:.2f}s) hold p10 {lo:.2f} vs action "
          f"p95 {hi:.2f} units/s ({sep:.1f}x, need >=3); window holds "
          f"{frac_energy * 100:.0f}% of activity (need >=90); net yaw "
          f"{net_yaw:+.1f} deg; drift removed x {drift.get('x', 0):+.2f} "
          f"z {drift.get('z', 0):+.2f}, mid-clip excursion {exc:.2f} kept")
    if not ok:
        sys.exit(1)

    lines = open(args.src).read().split("\n")
    mstart = next(k2 for k2, l in enumerate(lines) if l.startswith("MOTION"))
    txt = lines[:mstart] + ["MOTION", f"Frames: {N}",
                            f"Frame Time: {ft:.8f}"]
    txt += [" ".join(f"{v:.6f}" for v in row) for row in seg]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write("\n".join(txt) + "\n")
    json.dump({"src": os.path.basename(args.src), "frames": int(N),
               "frame_time": ft, "duration_s": N * ft,
               "net_yaw_deg": net_yaw,
               "drift_removed_xz": [drift["x"], drift["z"]]},
              open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    print(f"[emote] wrote {args.out} ({N} frames, {N * ft:.2f}s) + .json")


if __name__ == "__main__":
    main()
