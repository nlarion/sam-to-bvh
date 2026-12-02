"""Cut a loopable in-place cycle (walk/run/idle) out of a captured BVH.

Why this exists: a WASD-driven game character needs cycles that (a) loop
without a pop and (b) play in place, with code moving the capsule. Captured
takes do neither — they travel, and their first/last frames are unrelated
poses. This tool finds the best-matching frame pair, trims to it, removes
the travel, and closes the residual seam.

How each piece works, and why:

  LOOP SEARCH   pose distance between frames = weighted per-bone geodesic
    quaternion angle, legs weighted 3x (a walk loop lives or dies on the
    legs; finger noise must not outvote them) + the same distance on the
    one-frame VELOCITY (matching poses with mismatched velocities still
    pop — the foot is in the same place but moving the other way).
    Windows are constrained to [min,max] seconds and, in cycle mode, to
    windows whose mean leg angular speed is at least 60% of the clip's —
    otherwise the two stillest frames of the lead-in hold always win and
    the "cycle" is 4 seconds of standing.

  IN-PLACE      root XZ gets a straight line (least squares over the
    segment) subtracted, not zeroed: zeroing kills the real lateral sway;
    subtracting the fitted travel line keeps sway and bounce while the
    character stays put. The removed slope is reported as travel_speed
    and written to the .json sidecar — the game moves the capsule at
    exactly that speed (times any speed_scale) so the feet do not skate
    by construction. Root Y is untouched.

  SEAM CLOSE    after the cut a small first/last mismatch remains. The
    last `--blend` seconds are eased (smoothstep) onto the backward
    extrapolation of the loop start (frame "-1" = start pose stepped back
    by one frame of start velocity), per bone in quaternion space, root
    translation linearly. Blending toward frame 0 itself would freeze the
    last frame; extrapolating keeps the velocity through the wrap.

  --still MODE  for idle: instead of a loop pair it finds the window of
    given duration with the LEAST motion energy (the shooting guide's
    "hold still 1s at ends" is the source material), then loops it with a
    generous blend. Same in-place + seam machinery.

GATE [loop]: seam continuity measured by FK world-joint jump across the
wrap versus the median intra-clip frame-to-frame jump (the control: what
a normal frame step moves). Fails above 2x. Measured over ALL joints via
fk(), not just the ones the blend touched.

  python pipeline/loop_cut.py results/walking_010.bvh cycles/walk.bvh
  python pipeline/loop_cut.py results/walking_012.bvh cycles/idle.bvh \
      --still --dur 2.5 --blend 0.6
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import fk, read_bvh

LEG = ("Hips", "UpLeg", "Leg", "Foot", "ToeBase")


def bone_quats(names, channels, motion):
    """(F, B, 4) scipy-order quats for every channel-bearing bone; columns
    consumed in file order, rotations composed in channel order (matches
    fk())."""
    F = motion.shape[0]
    col = 0
    quats, qbones = [], []
    for i, ch in enumerate(channels):
        rots = [c for c in ch if c.endswith("rotation")]
        start = col + (len(ch) - len(rots))
        col += len(ch)
        if not rots:
            continue
        R = np.broadcast_to(np.eye(3), (F, 3, 3)).copy()
        for k, cname in enumerate(rots):
            R = R @ Rotation.from_euler(
                cname[0], motion[:, start + k], degrees=True).as_matrix()
        quats.append(Rotation.from_matrix(R).as_quat())
        qbones.append(i)
    return np.stack(quats, axis=1), qbones


def geo_angle(qa, qb):
    """(...,4)x(...,4) -> radians between rotations."""
    d = np.abs(np.sum(qa * qb, axis=-1)).clip(0, 1)
    return 2 * np.arccos(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--min", type=float, default=1.0, help="min cycle, s")
    ap.add_argument("--max", type=float, default=4.2, help="max cycle, s")
    ap.add_argument("--blend", type=float, default=0.3, help="seam blend, s")
    ap.add_argument("--fps", type=float, default=0,
                    help="resample output to this rate. The game GLBs carry "
                         "several clips in one file and glTF export times "
                         "them all by ONE scene fps — a 24fps clip among "
                         "30fps ones would play 25%% fast, so cycles get "
                         "standardized here, wrap-aware (slerp against "
                         "frame 0 past the end), not in Blender")
    ap.add_argument("--unlean", type=float, default=None, metavar="TARGET",
                    help="rotate the whole pose so the mean hips->neck lean "
                         "from vertical equals TARGET degrees. Frontal "
                         "captures overstate forward lean (it lives in the "
                         "depth axis a frontal camera cannot see): "
                         "walking015 tracked at 6.0 deg vs the same "
                         "person's 2.7 deg standing in waiting001, and the "
                         "cycle read as walking uphill. Rotation is about "
                         "the axis perpendicular to the lean, per frame "
                         "about the root, then the root is re-floored")
    ap.add_argument("--gaze", nargs=2, type=float, default=None,
                    metavar=("NECK_DEG", "HEAD_DEG"),
                    help="level the head: rotate the Neck joint until the "
                         "mean neck->head direction sits NECK_DEG off "
                         "vertical, then the Head joint until the skull "
                         "segment sits HEAD_DEG off. Take the targets from "
                         "the same subject's idle capture (waiting001: "
                         "29.8 9.0). Exists because a treadmill walker "
                         "watches the belt — walking015's skull read 27.9 "
                         "deg vs 9.0 standing, and the character stared at "
                         "its feet in-engine")
    ap.add_argument("--still", action="store_true",
                    help="idle mode: stillest window instead of loop pair")
    ap.add_argument("--dur", type=float, default=2.5,
                    help="--still window length, s")
    args = ap.parse_args()

    names, parents, offsets, channels, motion, ft = read_bvh(args.src)
    F = motion.shape[0]
    quats, qbones = bone_quats(names, channels, motion)
    w = np.array([3.0 if any(t in names[b] for t in LEG) else
                  (0.2 if "Hand" in names[b] else 1.0) for b in qbones])
    w /= w.sum()

    vel = geo_angle(quats[1:], quats[:-1])            # (F-1, B) rad/frame
    legs = [k for k, b in enumerate(qbones)
            if any(t in names[b] for t in LEG) and "Hips" not in names[b]]
    leg_speed = vel[:, legs].mean(axis=1)             # per-frame leg activity

    if args.still:
        # stillness must be judged on the WHOLE body: the first cut used
        # legs only and happily picked a window in the middle of a hand
        # wave (control said 5.3 cm/frame of "stillness")
        body_speed = (vel * w).sum(axis=1)
        L = int(round(args.dur / ft))
        assert L < F, "clip shorter than requested idle window"
        energy = np.convolve(body_speed, np.ones(L - 1), "valid")
        i = int(np.argmin(energy))
        j = i + L
        print(f"[cut] still window frames {i}..{j} "
              f"(body speed {energy[i] / (L - 1):.4f} rad/f wtd, "
              f"clip mean {body_speed.mean():.4f})")
    else:
        lo, hi = int(args.min / ft), min(int(args.max / ft), F - 2)
        pose_d = None
        best = (np.inf, None, None)
        active = leg_speed >= 0.6 * leg_speed.mean()
        for i in range(0, F - lo - 1):
            for j in range(i + lo, min(i + hi, F - 1)):
                if np.mean(active[i:j]) < 0.6:
                    continue
                d = (geo_angle(quats[i], quats[j]) * w).sum() \
                    + (np.abs(vel[i] - vel[j]) * w).sum() * 2.0 \
                    + abs(motion[i, 1] - motion[j, 1]) * 0.01
                if d < best[0]:
                    best = (d, i, j)
        assert best[1] is not None, \
            "no active window found — clip may be all hold, try --still"
        _, i, j = best
        print(f"[cut] loop pair frames {i}->{j} "
              f"({(j - i) * ft:.2f}s cycle, match {best[0]:.4f} rad wtd)")

    seg = motion[i:j].copy()
    N = seg.shape[0]

    # travel removal: subtract the least-squares line through root XZ
    t = np.arange(N)
    speed = {}
    for c, ax in ((0, "x"), (2, "z")):
        A = np.stack([t, np.ones(N)], 1)
        slope, icpt = np.linalg.lstsq(A, seg[:, c], rcond=None)[0]
        seg[:, c] -= slope * t + icpt
        speed[ax] = slope / ft                        # units/s removed
    trav = float(np.hypot(speed["x"], speed["z"]))
    print(f"[cut] travel removed: {trav:.2f} units/s "
          f"(x {speed['x']:.2f}, z {speed['z']:.2f})")

    if args.unlean is not None:
        p0, _ = fk(names, parents, offsets, channels, seg)
        hips_i, neck_i = names.index("Hips"), names.index("Neck")
        u = (p0[:, neck_i] - p0[:, hips_i]).mean(0)
        u /= np.linalg.norm(u)
        lean = np.degrees(np.arccos(np.clip(u[1], -1, 1)))
        delta = lean - args.unlean
        if abs(delta) > 0.1:
            axis = np.cross(u, [0.0, 1.0, 0.0])
            axis /= max(np.linalg.norm(axis), 1e-9)
            Rc = Rotation.from_rotvec(np.radians(delta) * axis)
            rr = [c for c in channels[0] if c.endswith("rotation")]
            rstart = len(channels[0]) - len(rr)
            order = "".join(c[0] for c in rr).upper()
            Rf = Rotation.from_euler(order, seg[:, rstart:rstart + 3],
                                     degrees=True)
            seg[:, rstart:rstart + 3] = (Rc * Rf).as_euler(order,
                                                           degrees=True)
            # pitching about the root moves the feet; restore floor level
            p1, _ = fk(names, parents, offsets, channels, seg)
            seg[:, 1] += float(p0[..., 1].min(1).mean()
                               - p1[..., 1].min(1).mean())
            print(f"[cut] unleaned {delta:.1f} deg "
                  f"({lean:.1f} -> target {args.unlean:.1f})")
        else:
            print(f"[cut] unlean: already at {lean:.1f} deg, no change")

    if args.gaze is not None:
        # world-pitch a joint so a reference direction hits a target
        # off-vertical angle. The correction is one mean rotation (motion
        # detail survives), applied in LOCAL channel space through the
        # parent's world rotation per frame.
        def level(joint, vec_of, target_deg):
            pos_g, rot_g = fk(names, parents, offsets, channels, seg)
            d = vec_of(pos_g).mean(0)
            d /= max(np.linalg.norm(d), 1e-9)
            cur = np.degrees(np.arccos(np.clip(d[1], -1, 1)))
            delta = cur - target_deg
            if abs(delta) < 0.3:
                return cur, 0.0
            ax = np.cross(d, [0.0, 1.0, 0.0])
            ax /= max(np.linalg.norm(ax), 1e-9)
            Rc = Rotation.from_rotvec(np.radians(delta) * ax).as_matrix()
            j = names.index(joint)
            pj = parents[j]
            start, rots = slots0[j]
            order = "".join(c[0] for c in rots).upper()
            Rl = Rotation.from_euler(order, seg[:, start:start + 3],
                                     degrees=True).as_matrix()
            Rp = rot_g[:, pj]
            Rnew = np.transpose(Rp, (0, 2, 1)) @ Rc @ Rp @ Rl
            seg[:, start:start + 3] = Rotation.from_matrix(Rnew).as_euler(
                order, degrees=True)
            return cur, delta

        slots0 = {}
        col0 = 0
        for bi, ch in enumerate(channels):
            rr = [c for c in ch if c.endswith("rotation")]
            slots0[bi] = (col0 + len(ch) - len(rr), rr)
            col0 += len(ch)
        hn = names.index("Head")
        nk = names.index("Neck")
        hend = [i for i, n in enumerate(names) if n == "Head_EndSite"]
        c1, d1 = level("Neck", lambda p: p[:, hn] - p[:, nk], args.gaze[0])
        c2, d2 = level("Head",
                       (lambda p: p[:, hend[0]] - p[:, hn]) if hend
                       else (lambda p: p[:, hn] - p[:, nk]), args.gaze[1])
        print(f"[cut] gaze leveled: neck {c1:.1f}->{args.gaze[0]:.1f} "
              f"(rot {d1:.1f}), head {c2:.1f}->{args.gaze[1]:.1f} "
              f"(rot {d2:.1f})")

    # seam close: ease the tail onto the backward-extrapolated start
    sq, qb = bone_quats(names, channels, seg)
    step = Rotation.from_quat(sq[1]) * Rotation.from_quat(sq[0]).inv()
    target = (step.inv() * Rotation.from_quat(sq[0])).as_quat()  # frame "-1"
    B = max(2, int(args.blend / ft))
    B = min(B, N - 1)
    root_tgt = 2 * seg[0, :3] - seg[1, :3]
    col = 0
    slots = {}
    for bi, ch in enumerate(channels):
        rots = [c for c in ch if c.endswith("rotation")]
        slots[bi] = (col + len(ch) - len(rots), rots)
        col += len(ch)
    for k in range(B):
        f = N - B + k
        s = (k + 1) / B
        s = s * s * (3 - 2 * s)                       # smoothstep
        for bidx, bone in enumerate(qb):
            q = Rotation.from_quat(np.stack([sq[f, bidx], target[bidx]]))
            from scipy.spatial.transform import Slerp
            r = Slerp([0, 1], q)(s)
            start, rots = slots[bone]
            eul = r.as_euler("".join(c[0] for c in rots).upper(),
                             degrees=True)
            for kk in range(len(rots)):
                seg[f, start + kk] = eul[kk]
        seg[f, :3] = (1 - s) * seg[f, :3] + s * (
            root_tgt + (seg[f, 1] - root_tgt[1]) * np.array([0, 1, 0]))

    if args.fps and abs(args.fps - 1.0 / ft) > 0.01:
        from scipy.spatial.transform import Slerp
        cyc = N * ft                                  # loop period incl. wrap
        M = int(round(cyc * args.fps))
        ext = np.vstack([seg, seg[:1]])               # frame N = frame 0
        eq, eqb = bone_quats(names, channels, ext)
        t_old = np.arange(N + 1) * ft
        t_new = (np.arange(M) * (1.0 / args.fps)).clip(0, t_old[-1])
        new = np.zeros((M, seg.shape[1]))
        for c in range(3):                            # root translation
            new[:, c] = np.interp(t_new, t_old, ext[:, c])
        for bidx, bone in enumerate(eqb):
            r = Slerp(t_old, Rotation.from_quat(eq[:, bidx]))(t_new)
            start, rots = slots[bone]
            eul = r.as_euler("".join(c[0] for c in rots).upper(),
                             degrees=True)
            new[:, start:start + len(rots)] = eul
        seg, N, ft = new, M, 1.0 / args.fps
        print(f"[cut] resampled to {args.fps:g} fps ({N} frames)")

    # ---- gate: FK seam jump vs intra-clip control --------------------------
    looped = np.vstack([seg, seg[:1]])
    pos, _ = fk(names, parents, offsets, channels, looped)
    intra = np.linalg.norm(np.diff(pos[:-1], axis=0), axis=2)
    ctrl = float(np.median(intra.max(axis=1)))        # per-frame worst joint
    seam = np.linalg.norm(pos[-1] - pos[-2], axis=1)
    worst = float(seam.max())
    wname = names[int(seam.argmax())]
    verdict = worst <= 2.0 * ctrl
    print(f"[loop] {'OK' if verdict else 'FAIL'} seam worst-joint jump "
          f"{worst:.2f} ({wname}) vs intra-clip median worst {ctrl:.2f} "
          f"(limit 2.0x, {N} frames)")
    if not verdict:
        sys.exit(1)

    # write by textual splice: keep the source HIERARCHY verbatim so nothing
    # about the skeleton can change in transit
    lines = open(args.src).read().split("\n")
    mstart = next(k for k, l in enumerate(lines) if l.startswith("MOTION"))
    out = lines[:mstart] + ["MOTION", f"Frames: {N}",
                            f"Frame Time: {ft:.8f}"]
    out += [" ".join(f"{v:.6f}" for v in row) for row in seg]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write("\n".join(out) + "\n")
    meta = {"src": os.path.basename(args.src), "frames": int(N),
            "frame_time": ft, "cycle_s": N * ft,
            "travel_speed_units_s": trav,
            "travel_dir_xz": [speed["x"], speed["z"]],
            "seam_jump": worst, "intra_median": ctrl}
    json.dump(meta, open(os.path.splitext(args.out)[0] + ".json", "w"),
              indent=1)
    print(f"[cut] wrote {args.out} ({N} frames, {N * ft:.2f}s) + .json")


if __name__ == "__main__":
    main()
