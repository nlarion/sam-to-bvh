"""Mirror a BVH clip across the sagittal plane — strafe-left in, strafe-right out.

Why this exists: the capture library has ONE strafe take (strafing001, a
treadmill strafe to the subject's LEFT — direction confirmed 2026-08-28 from
the take's start transient, before the belt equilibrium hides it, and by the
stance-foot velocity measurement calibrated against the video-verified turn
takes). A game needs both directions. Mirroring is the standard trick and is
exact up to skeleton asymmetry, which the gate below measures.

How: for every bone, local rotation R becomes S·R·S with S = diag(-1,1,1)
(negate the matrix elements with exactly one x index — still a proper
rotation), data swapped between Left*/Right* partner bones; root X
translation is negated. The HIERARCHY block is spliced through verbatim like
loop_cut.py does, so the skeleton cannot change in transit — which also
means Left/Right OFFSETS keep their captured asymmetry. The mirrored motion
on the unmirrored skeleton is therefore off by exactly that asymmetry, and
the gate prints both numbers side by side.

GATE [mirror]: FK the mirrored clip, reflect it back (x -> -x, swap L/R
joints), and compare against the original FK. The control is the skeleton's
own Left/Right offset asymmetry accumulated down the worst chain: on a
perfectly symmetric skeleton the residual is 0; here it may not exceed the
asymmetry the offsets already carry (2x margin for accumulation down a
chain). A residual past that means the rotation math is wrong, not the
skeleton.

    python pipeline/mirror_bvh.py cycles/strafing001_cycle.bvh cycles/strafing001_cycle_mirror.bvh
"""
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bvh import fk, read_bvh

S = np.diag([-1.0, 1.0, 1.0])


def partner(name):
    if name.startswith("Left"):
        return "Right" + name[4:]
    if name.startswith("Right"):
        return "Left" + name[5:]
    return name


def main():
    src, out = sys.argv[1], sys.argv[2]
    names, parents, offsets, channels, motion, ft = read_bvh(src)
    F = motion.shape[0]

    # column slots per bone, in file order (duplicate names — the three
    # Spines — are fine: everything below works on indices)
    col = 0
    slots = []
    for ch in channels:
        rots = [c for c in ch if c.endswith("rotation")]
        npos = len(ch) - len(rots)
        slots.append((col, npos, col + npos, rots))
        col += len(ch)

    # partner index per bone: Left<->Right matched by name (unique in this
    # skeleton), centre bones map to themselves. Duplicate centre names
    # (Spine x3) self-map via identity, never via name lookup.
    pidx = []
    for i, n in enumerate(names):
        p = partner(n)
        if p == n:
            pidx.append(i)
        else:
            js = [j for j, m in enumerate(names) if m == p]
            assert len(js) == 1, f"no unique partner for {n}"
            pidx.append(js[0])
    for i, j in enumerate(pidx):
        if channels[i] or channels[j]:
            assert len(channels[i]) == len(channels[j]), \
                f"channel layout differs: {names[i]} vs {names[j]}"

    new = np.empty_like(motion)
    for i, (pstart, npos, rstart, rots) in enumerate(slots):
        if not rots:
            continue
        j = pidx[i]
        jpstart, jnpos, jrstart, jrots = slots[j]
        order_j = "".join(c[0] for c in jrots).upper()
        order_i = "".join(c[0] for c in rots).upper()
        R = Rotation.from_euler(
            order_j, motion[:, jrstart:jrstart + 3], degrees=True).as_matrix()
        Rm = S[None] @ R @ S[None]
        new[:, rstart:rstart + 3] = Rotation.from_matrix(Rm).as_euler(
            order_i, degrees=True)
        if npos:                       # root translation: partner's, x negated
            new[:, pstart:pstart + npos] = motion[:, jpstart:jpstart + jnpos]
            new[:, pstart] = -motion[:, jpstart]

    # ---- gate: FK round trip vs the offsets' own asymmetry -----------------
    pos0, _ = fk(names, parents, offsets, channels, motion)
    pos1, _ = fk(names, parents, offsets, channels, new)
    refl = pos1.copy()
    refl[..., 0] = -refl[..., 0]
    refl = refl[:, pidx]               # swap L/R joints back for comparison
    resid = float(np.linalg.norm(refl - pos0, axis=2).max())
    # control: worst accumulated |offset - mirrored partner offset| down any
    # chain — what the skeleton itself is off by
    asym = np.abs(offsets - (offsets[pidx] * np.array([-1, 1, 1])))
    chain = np.zeros(len(names))
    for i in range(len(names)):
        chain[i] = np.linalg.norm(asym[i]) + (chain[parents[i]]
                                              if parents[i] >= 0 else 0.0)
    ctrl = float(chain.max())
    ok = resid <= max(2.0 * ctrl, 1e-6)
    print(f"[mirror] {'OK' if ok else 'FAIL'} FK round-trip residual "
          f"{resid:.3f} units vs skeleton L/R offset asymmetry {ctrl:.3f} "
          f"(limit 2.0x, {F} frames)")
    if not ok:
        sys.exit(1)

    lines = open(src).read().split("\n")
    mstart = next(k for k, l in enumerate(lines) if l.startswith("MOTION"))
    txt = lines[:mstart] + ["MOTION", f"Frames: {F}",
                            f"Frame Time: {ft:.8f}"]
    txt += [" ".join(f"{v:.6f}" for v in row) for row in new]
    open(out, "w").write("\n".join(txt) + "\n")
    # carry the sidecar through with the travel direction mirrored, so the
    # game reads speed from the same place for both directions
    side = os.path.splitext(src)[0] + ".json"
    if os.path.exists(side):
        meta = json.load(open(side))
        meta["src"] = os.path.basename(src) + " (mirrored)"
        if "travel_dir_xz" in meta:
            meta["travel_dir_xz"][0] = -meta["travel_dir_xz"][0]
        json.dump(meta, open(os.path.splitext(out)[0] + ".json", "w"),
                  indent=1)
    print(f"[mirror] wrote {out} ({F} frames)")


if __name__ == "__main__":
    main()
