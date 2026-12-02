"""Trim a one-shot take (turn-in-place) out of a longer capture.

Why this exists: the turning takes (turning001..009) are 5-8s captures of
which the actual turn is ~1.5-2s, book-ended by standing holds and framed
with a few units of positional drift. A game plays the turn as a ONE-SHOT —
no loop seam — so loop_cut.py's machinery is wrong for it: this trims to
the active window, removes the drift, and records the clip's NET YAW in the
sidecar, because the engine's contract is "the clip rotates the mesh
visually; at clip end the node adds net_yaw and the pose snaps back to
idle" — double-rotating mid-clip is the bug this number exists to prevent.

WINDOW: mean |yaw rate| over a 0.3s smoothing window must exceed 15 deg/s
(a standing hold reads ~1-3 deg/s of sway; the turns sustain 40-90 deg/s —
an order of magnitude of separation), padded by --pad seconds each side so
the anticipation and the settle survive.

DRIFT: root XZ gets the START-TO-END line subtracted (not loop_cut's
least-squares fit: a one-shot's contract is that the mesh ends exactly
where the capsule is, and the least-squares line left 8-14 units of
endpoint mismatch on turning006/009 — a visible snap back to idle).
Mid-clip excursion survives, as sway does in loop_cut; root Y untouched.

GATE [trim]: the window must capture >= 90% of the take's total net yaw
(else the threshold cut the turn itself), and the trimmed clip's residual
net XZ travel is printed against the take's original drift.

    python pipeline/take_trim.py results/turning006.bvh cycles/turn_r.bvh --fps 30
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import fk, read_bvh


def shoulder_yaw(names, pos):
    li = names.index("LeftArm")
    ri = names.index("RightArm")
    sh = pos[:, li] - pos[:, ri]
    return np.degrees(np.unwrap(np.arctan2(-sh[:, 2], sh[:, 0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--pad", type=float, default=0.4,
                    help="seconds kept either side of the active window")
    ap.add_argument("--rate", type=float, default=15.0,
                    help="deg/s of smoothed yaw rate that counts as turning")
    args = ap.parse_args()

    names, parents, offsets, channels, motion, ft = read_bvh(args.src)
    F = motion.shape[0]
    pos, _ = fk(names, parents, offsets, channels, motion)
    yaw = shoulder_yaw(names, pos)
    total = yaw[-1] - yaw[0]

    rate = np.abs(np.diff(yaw)) / ft
    k = max(1, int(round(0.3 / ft)))
    rate = np.convolve(rate, np.ones(k) / k, "same")
    act = np.nonzero(rate > args.rate)[0]
    assert act.size, "no turning activity found — is this a turn take?"
    pad = int(round(args.pad / ft))
    i = max(0, int(act[0]) - pad)
    j = min(F, int(act[-1]) + pad + 2)
    seg = motion[i:j].copy()
    N = seg.shape[0]
    net = yaw[j - 1] - yaw[i]

    # drift removal: subtract the line from the start position to the end
    # position, so first and last frame share one root XZ by construction
    t = np.arange(N) / max(N - 1, 1)
    drift = {}
    for c, ax in ((0, "x"), (2, "z")):
        span = seg[-1, c] - seg[0, c]
        seg[:, c] -= seg[0, c] + span * t
        drift[ax] = span / (N * ft)
    # endpoint match is 0 by construction, so the number worth reading is
    # the mid-clip excursion (real stepping-around arc that survives)
    p2, _ = fk(names, parents, offsets, channels, seg)
    exc = float(np.linalg.norm(p2[:, 0][:, [0, 2]], axis=1).max())
    orig = float(np.linalg.norm(pos[j - 1, 0, [0, 2]] - pos[i, 0, [0, 2]]))

    ok = abs(net) >= 0.9 * abs(total)
    print(f"[trim] {'OK' if ok else 'FAIL'} window {i}->{j} "
          f"({N * ft:.2f}s of {F * ft:.2f}s) net yaw {net:+.1f} deg "
          f"of take total {total:+.1f} (need >=90%); endpoint drift "
          f"{orig:.2f} units removed, mid-clip excursion {exc:.2f} kept")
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
               "net_yaw_deg": float(net),
               "drift_removed_xz": [drift["x"], drift["z"]]},
              open(os.path.splitext(args.out)[0] + ".json", "w"), indent=1)
    print(f"[trim] wrote {args.out} ({N} frames, {N * ft:.2f}s) + .json")


if __name__ == "__main__":
    main()
