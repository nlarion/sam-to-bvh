"""MHR pose output -> Mixamo-named BVH.

The whole conversion, in four lines of algebra. For each Mixamo bone b with
source MHR joint s(b):

    W[f,b] = R_pose[f, s(b)] @ R_rest[s(b)].T        world delta from rest
    L[f,b] = W[f, parent(b)].T @ W[f,b]              BVH local rotation
    OFFSET[b] = mean_f  R_rest[p] @ R_pose[f,p].T @ (pos[f,b] - pos[f,p])
    root_trans[f] = pose_pos[f, s(root)]

This is the same world-space-delta idea as `UniRig/retarget_bvh.py`'s
`bake_world_delta()`, minus Blender: we have both skeletons' rest and posed
rotations as plain matrices, so there is nothing to read out of a pose bone.

R_rest above is the REFERENCE pose, not necessarily MHR's own rest — see
reference.py. BVH has no bone rolls and no rest orientations: the rest pose is
the OFFSETs and nothing else, so R_target_rest is forced to the identity, which
is why the formula has no target-rest term. Both the OFFSETs and the deltas must
therefore be expressed against the SAME reference, and R_ref cancels out of the
posed geometry entirely — the animation is identical whichever reference you
pick, only the declared rest pose changes.

That choice is not cosmetic downstream. `retarget_bvh.py` applies
`src_world @ src_rest_world.inverted()` to the target's own rest, which is only
correct when the two rest poses are the same pose. MHR rests in a hard A-pose
and UniRig/Mixamo characters rig to a T-pose, so declaring MHR's rest put the
retargeted character's arms 48 degrees too high while the BVH itself was
correct. Default is therefore --reference tpose.

Usage:
  python pipeline/convert.py pipeline/results/aiming_004_full.npz \
      --out pipeline/results/aiming_004.bvh --fps 10
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bvh as bvhlib
import root as rootlib
import smooth as smoothlib
from reference import describe, reference_pose
from rest import joint_parents, rest_state
from skeleton import END_SITES, MHR_FLIP, bone_table, compressed_bones

M_TO_CM = 100.0


def resolve_fps(npz, override=None, label=""):
    """Frame rate of the sequence: the one recorded at extraction, or an override.

    `extract.py` stores it so nothing downstream has to guess. Guessing is not a
    harmless default: smoothing widths are specified in ms and converted with it,
    so assuming 30 for a 10 fps clip filters it three times too hard, and
    every retargeter and gait analysis reads Frame Time straight out of the BVH.
    """
    stored = float(npz["fps"]) if "fps" in getattr(npz, "files", npz) else None
    if override is not None:
        if stored is not None and abs(stored - override) > 1e-6:
            print(f"WARNING: --fps {override:g} overrides the {stored:g} fps "
                  f"recorded in {label or 'the npz'}")
        return float(override)
    if stored is None:
        raise SystemExit(
            f"{label or 'npz'}: no frame rate recorded (extracted before "
            f"extract.py stored one). Pass --fps explicitly -- it is the source "
            f"video's rate divided by the stride used.")
    return stored


def build(npz, root_mode="world", rest_frame=0, reference="tpose", fps=30.0,
          level=True, smooth_ms=smoothlib.DEFAULT_SIGMA_MS, resample=True,
          fingers=False):
    """-> (names, parents, offsets_cm, local_rots, root_trans_cm, debug)"""
    names, parents, mhr = bone_table(fingers)
    B = len(names)

    if resample:
        npz = smoothlib.resample_dropped(npz, fps)

    flip = np.array(MHR_FLIP)
    raw_pos = np.asarray(npz["pred_joint_coords"], float)   # estimator frame
    pose_rot = np.asarray(npz["pred_global_rots"], float)   # already MHR frame
    F = pose_rot.shape[0]

    # Smooth BEFORE the root solve, and in the estimator's own frame, so the
    # ground fit sees the same feet the BVH will render. Filtering the feet after
    # fitting the floor to the unfiltered ones would leave the two disagreeing.
    smooth_rep = None
    if smooth_ms and smooth_ms > 0 and F >= 3:
        sm = smoothlib.smooth_rotations(pose_rot, fps, smooth_ms)
        smooth_rep = smoothlib.report(pose_rot, sm)
        pose_rot = sm
        raw_pos = smoothlib.smooth_positions(raw_pos, fps, smooth_ms)

    pose_pos = raw_pos * flip                               # -> MHR frame, Y-up

    # Root motion and gravity. G levels the scene using the floor the feet
    # describe; it is a world-space rotation of the whole body, so it multiplies
    # the pose rotations and positions here. The BVH OFFSETs are invariant under
    # it (G cancels between R_pose.T and the position difference below), so this
    # rotates the animation without touching the declared rest skeleton.
    root_j = mhr[parents.index(-1)]
    src = dict(npz)
    src["pred_joint_coords"] = raw_pos
    G, root_trans, root_info = rootlib.solve(
        src, root_j, fps, mode=root_mode, level=level)
    if not np.allclose(G, np.eye(3)):
        pose_rot = np.einsum("ij,fbjk->fbik", G, pose_rot)
        pose_pos = pose_pos @ G.T

    mhr_pos, mhr_rot = rest_state(npz, frame=rest_frame)
    rest_pos, rest_rot = reference_pose(mhr_pos, mhr_rot, joint_parents(),
                                        mode=reference)

    # OFFSETs are NOT rest_pos differences. Zeroing the 136 pose parameters to
    # get a rest pose also zeroes MHR's per-joint length parameters, so the
    # rest skeleton comes back with different bone lengths than the posed one
    # (6.6% short on the thigh, measured). Instead, pull each offset out of the
    # posed data by undoing the parent's world delta, which is exactly the
    # quantity the BVH needs:
    #     OFFSET[b] = R_rest[p] @ R_pose[f,p].T @ (pos[f,b] - pos[f,p])
    # frame-independent by construction, so averaging over frames both fixes
    # the lengths and reports how rigid the estimator actually is.
    offsets = np.zeros((B, 3))
    offset_std = np.zeros(B)
    for b in range(B):
        p = parents[b]
        if p < 0:
            continue
        vec = pose_pos[:, mhr[b]] - pose_pos[:, mhr[p]]
        local_vec = np.einsum("ij,fkj,fk->fi", rest_rot[mhr[p]],
                              pose_rot[:, mhr[p]], vec) * M_TO_CM
        offsets[b] = local_vec.mean(0)
        offset_std[b] = np.linalg.norm(local_vec - offsets[b], axis=1).mean()

    W = np.einsum("fbij,bkj->fbik", pose_rot[:, mhr], rest_rot[mhr])
    local = np.empty_like(W)
    for b in range(B):
        p = parents[b]
        local[:, b] = W[:, b] if p < 0 else np.einsum(
            "fji,fjk->fik", W[:, p], W[:, b])

    debug = dict(rest_pos=rest_pos, rest_rot=rest_rot, pose_pos=pose_pos,
                 mhr=mhr, W=W, offset_std=offset_std, mhr_pos=mhr_pos,
                 reference=reference, root_info=root_info, G=G,
                 smooth=smooth_rep, fingers=fingers,
                 dropped=np.asarray(npz.get("dropped", [])))
    return names, parents, offsets, local, root_trans, debug


def reconstruction_error(names, parents, offsets, local, root_trans, debug):
    """Per-bone world-position error of the BVH skeleton vs the MHR source.

    Bones whose MHR parent is their BVH parent should come out at machine
    precision. Compressed chains (see skeleton.py) carry a small real error.
    """
    pose_pos, mhr = debug["pose_pos"], debug["mhr"]
    F, B = local.shape[0], len(names)
    pos = np.zeros((F, B, 3))
    Wr = np.zeros((F, B, 3, 3))
    for b in range(B):
        p = parents[b]
        if p < 0:
            pos[:, b] = root_trans
            Wr[:, b] = local[:, b]
        else:
            pos[:, b] = pos[:, p] + np.einsum("fij,j->fi", Wr[:, p], offsets[b])
            Wr[:, b] = np.einsum("fij,fjk->fik", Wr[:, p], local[:, b])
    truth = pose_pos[:, mhr] * M_TO_CM
    truth = truth - truth[:, parents.index(-1)][:, None] + root_trans[:, None]
    return np.linalg.norm(pos - truth, axis=2)      # (F, B) in cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=None,
                    help="frame rate of the EXTRACTED sequence, not the source "
                         "video. Defaults to the rate `extract.py` recorded in "
                         "the npz, which is what you want; pass it only for "
                         "legacy npz files saved before that was stored.")
    ap.add_argument("--reference", choices=("tpose", "mhr"), default="tpose",
                    help="rest pose the BVH declares. tpose matches how "
                         "UniRig/Mixamo characters are rigged, which is what "
                         "retarget_bvh.py assumes; mhr keeps MHR's own A-pose "
                         "and WILL retarget with the arms ~48 deg too high. "
                         "The animation itself is identical either way.")
    ap.add_argument("--root", choices=("none", "camera", "world"),
                    default="world",
                    help="world = solved world travel: pred_cam_t (which IS "
                         "full-image metric camera translation, see root.py), "
                         "depth-filtered, gravity-leveled against the floor the "
                         "feet describe. none = in place, but still leveled and "
                         "standing on that floor. camera = raw, unfiltered, "
                         "unleveled; diagnostic only.")
    ap.add_argument("--no-level", action="store_true",
                    help="skip gravity alignment. The character will inherit the "
                         "camera's tilt (3.8 deg on walking_010).")
    ap.add_argument("--smooth-ms", type=float, default=smoothlib.DEFAULT_SIGMA_MS,
                    help="temporal smoothing width in ms (0 = off). Applied to "
                         "world ROTATIONS, never to Euler channels.")
    ap.add_argument("--no-resample", action="store_true",
                    help="do not refill frames the detector dropped. Leaving "
                         "them out compresses time across the gap and "
                         "invalidates cadence and foot-skate numbers.")
    ap.add_argument("--fingers", action="store_true",
                    help="include the 40 finger bones. Off by default: "
                         "UniRig-rigged characters have none, so they retarget "
                         "to nothing.")
    args = ap.parse_args()

    d = np.load(args.npz)
    args.fps = resolve_fps(d, args.fps, args.npz)
    names, parents, offsets, local, root_trans, debug = build(
        d, args.root, reference=args.reference, fps=args.fps,
        level=not args.no_level, smooth_ms=args.smooth_ms,
        resample=not args.no_resample, fingers=args.fingers)
    err = reconstruction_error(names, parents, offsets, local, root_trans, debug)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    bvhlib.write_bvh(args.out, names, parents, offsets, local, root_trans,
                     frame_time=1.0 / args.fps, end_sites=END_SITES)

    print(f"wrote {args.out}")
    print(f"  {local.shape[0]} frames @ {args.fps} fps   "
          f"{len(names)} bones   root={args.root}   rest={args.reference}")
    if len(debug["dropped"]):
        print(f"  refilled {len(debug['dropped'])} dropped frame(s) "
              f"(slerp): {debug['dropped'][:10]}")
    print(rootlib.describe(debug["root_info"]))
    if debug["smooth"]:
        print(smoothlib.describe(debug["smooth"]))
    if args.reference == "tpose":
        print(describe(debug["mhr_pos"], debug["rest_pos"]))
    print(f"\n{'bone':16s} {'recon err (cm)':>22s}   {'bone-len wobble':>15s}")
    print(f"{'':16s} {'mean':>10s} {'max':>11s}   {'mean (cm)':>15s}")
    comp = compressed_bones(args.fingers)
    for b, n in enumerate(names):
        mark = "  <- compressed chain" if n in comp else ""
        print(f"  {n:16s} {err[:, b].mean():8.4f} {err[:, b].max():10.4f}   "
              f"{debug['offset_std'][b]:13.4f}{mark}")
    print("\n  recon err  = BVH skeleton vs the estimator's own joint positions.\n"
          "               Two sources: chain compression, and the fact that a BVH\n"
          "               skeleton is rigid while the estimator's bone lengths\n"
          "               are not. Orientation is exact either way.\n"
          "  bone-len wobble = how much the estimator's own bone vector moves in\n"
          "               the parent's frame across the clip. Pure model noise;\n"
          "               a rigid skeleton would be 0.")
    if args.root == "camera":
        print("\nWARNING: --root camera is raw and unleveled. Diagnostic only.")


if __name__ == "__main__":
    main()
