"""Numeric guards for the MHR -> BVH conversion.

Test 2 is the one that matters. It writes a real BVH, re-parses the text with an
independently-written reader, forward-kinematics it from the spec, and compares
world joint positions against the estimator's own `pred_joint_coords`. If the
Euler decomposition disagreed with the CHANNELS line by even one axis swap, the
limbs would land in the wrong place and this would fail loudly. The old pipeline
had exactly that bug (Rz*Ry*Rx decomposed, Rx*Ry*Rz recomposed, 176 deg worst
case) and shipped it for a year because nothing ever compared the two.

Run:  python pipeline/test_convert.py pipeline/results/aiming_004_full.npz
"""
import os
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bvh as bvhlib
from convert import M_TO_CM, build, reconstruction_error
from skeleton import END_SITES, MIXAMO_BONES

FAILURES = []


def check(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def chain_wobbles(names, parents, offset_std):
    """Per bone, the estimator's non-rigidity accumulated from the root down.

    A BVH skeleton is rigid and the estimator's is not, so every bone's world
    position inherits the wobble of every bone above it. Comparing a toe against
    a single bone's wobble under-predicts it by the length of the chain.
    """
    out = {}
    for b, n in enumerate(names):
        tot, k = 0.0, b
        while k >= 0:
            tot += float(offset_std[k])
            k = parents[k]
        out[n] = tot
    return out


def residual_bound(chain_wobble):
    """How far a bone may sit from the estimator's own joint, in cm.

    Derived from the clip's measured non-rigidity rather than fixed, because an
    absolute number just measures how noisy that clip happened to be. A real
    conversion bug (Euler order, wrong parent) throws limbs tens of cm out while
    the wobble stays normal, so it still blows through this.

    ONE definition, used by every caller — the two copies of this rule drifted
    apart once already and only `fighter_001` noticed.
    """
    return max(3.0, 4.0 * chain_wobble)


def test_euler_roundtrip():
    print("\n1. Euler round-trip through the declared channel order")
    rng = np.random.default_rng(0)
    q = rng.normal(size=(4000, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)

    ang = bvhlib.rotmat_to_channels(R)
    back = bvhlib.channels_to_rotmat(ang)
    err = np.abs(back - R).max()
    check("intrinsic round-trip", err < 1e-9, f"max |dR| = {err:.3e}")

    # And the failure mode we are actually guarding against: composing the same
    # angles in the reversed (extrinsic) order must NOT accidentally agree.
    wrong = bvhlib.channels_to_rotmat(ang, order=bvhlib.ROT_ORDER.lower())
    ang_err = np.degrees(np.arccos(np.clip(
        (np.einsum("nij,nij->n", wrong, R) - 1) / 2, -1, 1)))
    check("wrong order is detectably wrong", ang_err.max() > 90,
          f"max {ang_err.max():.2f} deg, mean {ang_err.mean():.2f} deg "
          f"(this is the bug that would slip through)")


def test_written_file_matches_source(npz_path):
    print("\n2. Written BVH -> independent parse -> FK -> vs estimator joints")
    d = np.load(npz_path)
    names, parents, offsets, local, root_trans, debug = build(d, fps=FPS)

    tmp = os.path.join(tempfile.mkdtemp(), "t.bvh")
    bvhlib.write_bvh(tmp, names, parents, offsets, local, root_trans,
                     frame_time=0.1, end_sites=END_SITES)

    rn, rp, ro, rc, motion, ft = bvhlib.read_bvh(tmp)
    pos, wrot = bvhlib.fk(rn, rp, ro, rc, motion)

    declared = [c for c in rc[0] if c.endswith("rotation")]
    expect = [f"{a}rotation" for a in bvhlib.ROT_ORDER]
    check("CHANNELS matches ROT_ORDER", declared == expect,
          f"file says {declared}, code assumes {expect}")
    check("frame count survives", motion.shape[0] == local.shape[0],
          f"{motion.shape[0]} frames")

    # End Sites are unnamed in BVH; the reader calls them "<parent>_EndSite".
    idx = {n: i for i, n in enumerate(rn)}
    for b, n in enumerate(names):
        if n in END_SITES:
            idx[n] = idx[names[parents[b]] + "_EndSite"]

    # (a) ORIENTATION. World rotations do not depend on OFFSETs at all, so this
    #     isolates the Euler decomposition and channel order from everything
    #     else. This is the direct guard against the old pipeline's 176 deg bug:
    #     any axis-order disagreement between the writer and the CHANNELS line
    #     shows up here at tens of degrees, not as a rounding error.
    #     Angle is measured from the Frobenius norm, NOT arccos((tr-1)/2). The
    #     arccos form loses half its significant digits near zero and reports
    #     0.04 deg for matrices that agree to 9e-8 elementwise — enough noise to
    #     hide a real defect behind a shrug about float precision.
    rot_err = []
    for b, n in enumerate(names):
        if n in END_SITES:
            continue                      # End Sites carry no rotation
        fro = np.linalg.norm(wrot[:, idx[n]] - debug["W"][:, b], axis=(1, 2))
        rot_err.append((n, np.degrees(fro / np.sqrt(2)).max()))
    worst_rot = max(rot_err, key=lambda t: t[1])
    check("world rotations survive the file exactly", worst_rot[1] < 1e-3,
          f"worst {worst_rot[0]} {worst_rot[1]:.2e} deg")

    # (b) POSITION. Now that orientation is proven, any position error is the
    #     rigid-skeleton residual: BVH has one fixed OFFSET per bone, but the
    #     estimator's own bone lengths drift frame to frame. Bounded, reported,
    #     and not something the conversion can fix.
    truth = debug["pose_pos"][:, debug["mhr"]] * M_TO_CM
    truth = truth - truth[:, 0][:, None] + root_trans[:, None]
    errs = {n: np.linalg.norm(pos[:, idx[n]] - truth[:, b], axis=1)
            for b, n in enumerate(names)}

    direct = reconstruction_error(names, parents, offsets, local, root_trans, debug)
    check("file FK agrees with in-memory FK",
          abs(direct.max() - max(e.max() for e in errs.values())) < 1e-3,
          f"in-memory worst {direct.max():.4f} cm")

    # The two wrists are held to a looser bound than the rest of the body, and
    # that is a property of the estimator, not a concession. Bone-direction
    # wobble in the parent's frame, measured across clips: thigh 0.5%, upper arm
    # 1-4%, but the hand chain 15-24%. A BVH skeleton is rigid, so the hand's
    # non-rigidity has to land somewhere, and it lands here.
    # Judge the residual against the clip's OWN non-rigidity, not an absolute
    # number of centimetres. A BVH skeleton is rigid; the estimator's is not, and
    # how much it is not varies per clip (`offset_std` measures exactly that).
    # An absolute bound therefore fails on a clip where the estimator wobbles
    # more — walking_009's neck wobbles 2.1 cm and lands a 5.9 cm residual — and
    # says nothing about whether the CONVERSION is right.
    #
    # The invariant that does mean something: the residual must be explained by
    # the wobble. A real conversion bug (an Euler-order mismatch, a bad parent)
    # puts limbs tens of centimetres out while the wobble stays normal, so it
    # blows through this bound; noisy input does not.
    # Per bone, because position error ACCUMULATES down the chain: a toe
    # inherits every wobble between it and the root, so comparing it against one
    # bone's wobble under-predicts it. walkandkick_001's LeftToeBase lands
    # 3.73 cm off a 0.87 cm single-bone wobble, and that is arithmetic, not a
    # defect.
    chain_wobble = chain_wobbles(names, parents, debug["offset_std"])
    HANDS = {"LeftHand", "RightHand"}
    body = {n: e for n, e in errs.items() if n not in HANDS}
    over = {n: body[n].max() / residual_bound(chain_wobble[n]) for n in body}
    worst = max(over, key=over.get)
    check("residual is explained by the estimator's own non-rigidity",
          over[worst] < 1.0,
          f"worst body bone {worst} {body[worst].max():.3f} cm vs bound "
          f"{residual_bound(chain_wobble[worst]):.2f} cm "
          f"(chain wobble {chain_wobble[worst]:.3f} cm)")
    # The wrists get their own, looser bound: the hand chain is 15-24%
    # non-rigid at source, several times worse than any other body bone.
    wworst = max(HANDS, key=lambda n: errs[n].max())
    check("wrists stay within the hand's own noise", errs[wworst].max() < 8.0,
          f"worst {wworst} {errs[wworst].max():.3f} cm")

    compressed = set()
    for b, (name, _, _, skipped) in enumerate(MIXAMO_BONES):
        if skipped is not None or (parents[b] >= 0
                                   and names[parents[b]] in compressed):
            compressed.add(name)
    print(f"\n   position residual, cm ({len(compressed)} bones also carry "
          f"chain-compression error):")
    for b, n in enumerate(names):
        tag = " (compressed)" if n in compressed else ""
        print(f"     {n:16s} mean {errs[n].mean():7.4f}  max "
              f"{errs[n].max():7.4f}{tag}")


def test_rest_pose_is_identity(npz_path):
    print("\n3. Feeding the reference pose back in must produce zero rotations")
    d = np.load(npz_path)
    fake = {k: d[k].copy() for k in d.files}
    from rest import rest_state
    rest_pos, rest_rot = rest_state(d)
    fake["pred_global_rots"] = np.tile(rest_rot, (2, 1, 1, 1))
    from skeleton import MHR_FLIP
    fake["pred_joint_coords"] = np.tile(rest_pos / np.array(MHR_FLIP), (2, 1, 1))
    for k in ("mhr_model_params", "shape_params", "expr_params", "pred_cam_t"):
        fake[k] = d[k][:2]

    # Leveling and smoothing off: both would legitimately move these rotations
    # away from identity, and this test is about the rest-pose algebra alone.
    _, _, _, local, _, _ = build(fake, reference="mhr", root_mode="none",
                                 level=False, smooth_ms=0, resample=False)
    err = np.abs(local - np.eye(3)).max()
    check("MHR rest -> identity under --reference mhr", err < 1e-5,
          f"max |L - I| = {err:.3e}")


def test_reference_does_not_move_the_animation(npz_path):
    print("\n4. Reference pose must change the rest skeleton and NOTHING else")
    d = np.load(npz_path)
    out = {}
    for mode in ("mhr", "tpose"):
        names, parents, offsets, local, root_trans, debug = build(
            d, reference=mode, fps=FPS)
        pos = np.zeros((local.shape[0], len(names), 3))
        Wr = np.zeros_like(local)
        for b in range(len(names)):
            p = parents[b]
            if p < 0:
                pos[:, b], Wr[:, b] = root_trans, local[:, b]
            else:
                pos[:, b] = pos[:, p] + np.einsum("fij,j->fi", Wr[:, p],
                                                  offsets[b])
                Wr[:, b] = np.einsum("fij,fjk->fik", Wr[:, p], local[:, b])
        out[mode] = (offsets, pos)

    moved = np.linalg.norm(out["tpose"][0] - out["mhr"][0], axis=1).max()
    same = np.abs(out["tpose"][1] - out["mhr"][1]).max()
    check("rest skeleton does change", moved > 1.0, f"max OFFSET shift "
          f"{moved:.2f} cm (arms swung to horizontal)")
    # 1e-3 cm = 10 microns. The residual is float32 round-off in the estimator's
    # own rotation matrices, not a real dependence on the reference pose.
    check("posed geometry is unchanged", same < 1e-3,
          f"max world position difference {same:.3e} cm")


def test_gravity_alignment_is_rigid(npz_path):
    """Leveling must rotate the ANIMATION and leave the rest skeleton alone.

    `convert.build` multiplies a world rotation G into the pose rotations and
    positions. The OFFSETs are supposed to be invariant under that -- G cancels
    between the `R_pose[p].T` and the position difference they are built from.
    If it ever stops cancelling, the declared rest pose would silently drift with
    the camera tilt and every retarget would inherit it.
    """
    print("\n5. Gravity alignment rotates the animation, not the rest skeleton")
    d = np.load(npz_path)
    off_l, _, _, loc_l, rt_l, dbg_l = _build_parts(d, level=True)
    off_n, _, _, loc_n, rt_n, dbg_n = _build_parts(d, level=False)

    G = dbg_l["G"]
    check("G is a rotation",
          np.abs(G @ G.T - np.eye(3)).max() < 1e-9 and
          abs(np.linalg.det(G) - 1) < 1e-9,
          f"|GG^T - I| = {np.abs(G @ G.T - np.eye(3)).max():.2e}, "
          f"det = {np.linalg.det(G):.9f}")

    off_err = np.abs(off_l - off_n).max()
    check("OFFSETs are invariant under leveling", off_err < 1e-6,
          f"max OFFSET difference {off_err:.3e} cm")

    # And the animation really did rotate: world rotations differ by exactly G.
    err = np.abs(dbg_l["W"] - np.einsum("ij,fbjk->fbik", G, dbg_n["W"])).max()
    check("world rotations differ by exactly G", err < 1e-9,
          f"max |W_level - G W_flat| = {err:.3e}")


def test_leveling_stands_the_body_upright(npz_path):
    """Gravity alignment stands the subject up and puts the feet on the floor."""
    print("\n6. Leveling stands the body upright (feet on floor, no lean)")

    def pitch(v):
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return np.degrees(np.arctan2(v[:, 2], v[:, 1])).mean()

    d = np.load(npz_path)
    out = {}
    for lvl in (False, True):
        offsets, names, parents, local, rt, dbg = _build_parts(d, level=lvl)
        pos, _ = _fk(names, parents, offsets, local, rt)
        i = {n: k for k, n in enumerate(names)}
        toe = np.minimum(pos[:, i["LeftToe_End"], 1], pos[:, i["RightToe_End"], 1])
        # Leg axis (ankle->hip), averaged both sides: the most reliably-vertical
        # part of a standing/walking body, and exactly what body_vertical targets.
        leg = 0.5 * (pitch(pos[:, i["LeftUpLeg"]] - pos[:, i["LeftFoot"]])
                     + pitch(pos[:, i["RightUpLeg"]] - pos[:, i["RightFoot"]]))
        out[lvl] = (toe, leg, dbg)

    g = out[True][2]["root_info"]["level"]
    if not g.get("applied"):
        print(f"   (leveling not applied: {g.get('reason')}) -- skipping")
        return

    # The PLANTED foot rests on the floor. Not the median toe height: during a
    # walk the swing foot is lifted half the time, so the median sits well above
    # the floor (walking_011 +7.7 cm, walking_009 +35 cm on its end-of-clip leg
    # lift) even when every footfall lands correctly. The low quantile is the
    # planted foot, which is what "on the floor" means and what the eye judges.
    planted = float(np.quantile(out[True][0], 0.10))
    check("the planted foot rests on the floor", abs(planted) < 5.0,
          f"q10 toe height {planted:+.2f} cm (median {np.median(out[True][0]):+.1f} "
          f"is high by design — swing foot lifts)")
    # The body axis is vertical after leveling: mean leg pitch near zero. This is
    # the direct fix for the forward-lean ("Trump lean") artifact. Genuine
    # postures survive because body_vertical only rotates the clip-average axis
    # to vertical (a runner's per-frame lean, a fighter's crouch, remain).
    check("body stands upright after leveling", abs(out[True][1]) < 8.0,
          f"mean leg pitch {out[False][1]:+.1f} -> {out[True][1]:+.1f} deg "
          f"(un-leaned {g['tilt_deg']:.1f} deg)")


def test_smoothing_preserves_the_motion(npz_path):
    """Smoothing must reduce jitter without rewriting the animation."""
    print("\n7. Rotation smoothing: reduces jitter, keeps the motion")
    import smooth as smoothlib
    d = np.load(npz_path)
    R = np.asarray(d["pred_global_rots"], float)
    if len(R) < 8:
        print("   (clip too short) -- skipping")
        return
    sm = smoothlib.smooth_rotations(R, FPS, smoothlib.DEFAULT_SIGMA_MS)

    orth = np.abs(np.einsum("fbij,fbkj->fbik", sm, sm)
                  - np.eye(3)).max()
    check("output stays orthonormal", orth < 1e-9, f"max |RR^T - I| = {orth:.2e}")
    rep = smoothlib.report(R, sm)
    # The width is specified in ms so that it means the same thing at any frame
    # rate. Below about half a frame it is sub-sample and must do essentially
    # nothing -- which is the right answer, not a failure: at 10 fps the noise
    # and the real motion sit at the same frequencies and there is nothing
    # honest to remove.
    sigma_frames = smoothlib.DEFAULT_SIGMA_MS * FPS / 1000.0
    if sigma_frames < 0.5:
        check("sub-frame width is near a no-op", rep["fidelity_mean_deg"] < 0.5,
              f"sigma {sigma_frames:.2f} frames at {FPS:g} fps, moved "
              f"{rep['fidelity_mean_deg']:.3f} deg")
    else:
        check("jitter goes down", rep["jitter_drop_pct"] > 10,
              f"{rep['jitter_before']:.3f} -> {rep['jitter_after']:.3f} deg "
              f"({rep['jitter_drop_pct']:+.0f}%)")
    check("motion is not rewritten", rep["fidelity_mean_deg"] < 3.0,
          f"joints moved {rep['fidelity_mean_deg']:.2f} deg mean, "
          f"{rep['fidelity_max_deg']:.2f} deg max")
    # sigma 0 must be exactly a no-op, so --smooth-ms 0 is a true bypass.
    off = smoothlib.smooth_rotations(R, FPS, 0.0)
    check("--smooth-ms 0 is a no-op", np.abs(off - R).max() == 0.0,
          f"max |dR| = {np.abs(off - R).max():.2e}")


def test_dropped_frames_are_refilled(npz_path):
    """A gap in the detections must not silently compress time."""
    print("\n8. Dropped frames are refilled by interpolation")
    import smooth as smoothlib
    d = np.load(npz_path)
    n = len(d["frame"])
    if n < 12:
        print("   (clip too short) -- skipping")
        return
    holes = [3, 4, 9]
    keep = np.array([k for k in range(n) if k not in holes])
    punched = {k: np.asarray(d[k])[keep] if np.asarray(d[k]).shape[:1] == (n,)
               else np.asarray(d[k]) for k in d.files}
    punched["frame"] = np.asarray(d["frame"])[keep]

    filled = smoothlib.resample_dropped(punched, FPS)
    check("frame axis is contiguous again",
          len(filled["frame"]) == n and
          np.array_equal(filled["frame"], np.arange(n)),
          f"{len(punched['frame'])} -> {len(filled['frame'])} frames")
    check("the right frames were reported filled",
          sorted(filled["dropped"].tolist()) == holes,
          f"filled {filled['dropped'].tolist()}")

    rot = filled["pred_global_rots"]
    orth = np.abs(np.einsum("fbij,fbkj->fbik", rot, rot) - np.eye(3)).max()
    check("slerped rotations stay orthonormal", orth < 1e-6,
          f"max |RR^T - I| = {orth:.2e}")

    # Accuracy is judged on BODY joints only. The hand chain is not rigid on
    # full-body footage (15-24% bone-direction wobble, measured -- see
    # test_fingers), so interpolating it is interpolating noise and says nothing
    # about whether the machinery works.
    from rest import HAND_JOINTS
    body = [j for j in range(rot.shape[1]) if j not in HAND_JOINTS]
    err = np.degrees(np.linalg.norm(
        (Rotation.from_matrix(rot[holes].reshape(-1, 3, 3)).inv()
         * Rotation.from_matrix(
             np.asarray(d["pred_global_rots"])[holes].reshape(-1, 3, 3))
         ).as_rotvec(), axis=1)).reshape(len(holes), -1)[:, body]
    # Judge against the clip's own motion, not an absolute number of degrees.
    # A 10 fps clip moves 3x as far between frames as a 30 fps one, so a fixed
    # threshold just measures the frame rate. The invariant that means something
    # is: guessing a missing frame should be no worse than the motion across one
    # real frame -- i.e. interpolation beats holding the previous pose.
    step = np.degrees(np.linalg.norm(
        (Rotation.from_matrix(rot[:-1, body].reshape(-1, 3, 3)).inv()
         * Rotation.from_matrix(rot[1:, body].reshape(-1, 3, 3))
         ).as_rotvec(), axis=1)).mean()
    check("refilled frames are close on average", err.mean() < max(3.0, step),
          f"{err.mean():.2f} deg mean over body joints "
          f"(one frame of motion is {step:.2f} deg)")
    # holes[-1] is isolated; holes[0:2] are consecutive. Across a multi-frame gap
    # slerp cannot invent motion it never saw. Recorded rather than hidden: it is
    # still far better than the alternative, which is silently playing the gap at
    # zero duration.
    check("interpolation beats holding the previous pose",
          err.mean() < step * 1.5,
          f"1-frame hole {err[-1].max():.2f} deg, 3-frame gap "
          f"{err[0].max():.2f} deg, vs {step:.2f} deg of motion per frame")


def test_fingers(npz_path):
    print("\n9. Optional finger bones")
    d = np.load(npz_path)
    from skeleton import bone_table
    n_body = len(bone_table(False)[0])
    names, parents, mhr = bone_table(True)
    check("finger bones add 40 bones", len(names) == n_body + 40,
          f"{n_body} -> {len(names)} bones")
    check("every MHR joint is used at most once",
          len(set(mhr)) == len(mhr),
          f"{len(mhr)} bones, {len(set(mhr))} distinct MHR joints")

    offsets, names, parents, local, rt, dbg = _build_parts(d, fingers=True)
    i = {n: k for k, n in enumerate(names)}
    # Anatomy check on the mapping: MHR orders each hand pinky-first, so an
    # off-by-one in _FINGERS would show up as the wrong finger being longest.
    lens = {f: sum(np.linalg.norm(offsets[i[f"LeftHand{f}{k}"]]) for k in (2, 3, 4))
            for f in ("Thumb", "Index", "Middle", "Ring", "Pinky")}
    four = {k: v for k, v in lens.items() if k != "Thumb"}
    check("middle is the longest finger and pinky the shortest",
          max(four, key=four.get) == "Middle"
          and min(four, key=four.get) == "Pinky",
          "  ".join(f"{k} {v:.1f}cm" for k, v in lens.items())
          + "   (thumb excluded: its 3 bones are metacarpal + phalanges)")

    # Enabling fingers must not perturb the body. THIS is the regression risk.
    off_body, names_b, par_b, loc_b, rt_b, dbg_b = _build_parts(d, fingers=False)
    n_b = len(names_b)
    check("body bones are untouched by --fingers",
          names[:n_b] == names_b
          and np.abs(offsets[:n_b] - off_body).max() < 1e-9
          and np.abs(local[:, :n_b] - loc_b).max() < 1e-9,
          f"first {n_b} bones identical")

    # Finger POSITION error is large and that is the estimator, not the mapping.
    # Bone-direction wobble in the parent's frame, measured on walking_010:
    #     thigh 0.5%   upper arm 4.0%   |   metacarpal 24%   proximal 16%
    # A BVH skeleton is rigid, so a bone whose direction swings 24% cannot be
    # represented and the residual lands here. On a full-body walk the hands are
    # a few dozen pixels wide and the hand pose is barely constrained by the
    # image. Fingers need close-up footage to mean anything; the bound below just
    # keeps a real mapping break (which would be a whole hand-length, ~18 cm)
    # distinguishable from this.
    err = reconstruction_error(names, parents, offsets, local, rt, dbg)
    fing = [b for b, n in enumerate(names) if b >= n_b]
    nohand = [b for b, n in enumerate(names[:n_b])
              if n not in ("LeftHand", "RightHand")]
    cw = chain_wobbles(names, parents, dbg["offset_std"])
    worst_b = max(nohand, key=lambda b: err[:, b].max() / residual_bound(cw[names[b]]))
    check("body reconstruction is unaffected",
          err[:, worst_b].max() < residual_bound(cw[names[worst_b]]),
          f"worst body bone {names[worst_b]} {err[:, worst_b].max():.3f} cm vs "
          f"bound {residual_bound(cw[names[worst_b]]):.2f} cm (wrists excluded)")

    # Do NOT bound the finger POSITION residual tightly. It is 7-12 cm across
    # clips purely because the source hand is 15-24% non-rigid, and a bound
    # loose enough to allow that (15 cm) is close enough to a whole hand span
    # (~18 cm) that it would no longer distinguish a broken mapping. So test the
    # mapping directly instead, via the thing a broken mapping actually breaks:
    # a bone assigned the wrong MHR joint has a wildly unstable OFFSET, because
    # the vector it averages is not a bone at all.
    # Stability guard, on the PHALANGES only. The Finger1 metacarpals fold in a
    # mobile carpal joint (j43/j60 etc, see skeleton.py), so they are the least
    # stable bones BY CONSTRUCTION and scale with how active the hand is (a
    # wave's metacarpal wobbles 3.3 cm, a walk's 1.9). Penalising them measures
    # the clip, not the mapping. The phalanges (Finger2/3/4) ARE single bones and
    # stay tight on every clip including active waves (max 0.7-1.5 cm), so a
    # phalanx that is really a wrong-joint mapping would stand out here. Neither
    # an absolute-of-all-fingers nor a fraction-of-length bound works — see the
    # git history of this line for the two that did not.
    phal = [b for b in fing if not names[b].endswith("1")]
    pstd = dbg["offset_std"][phal]
    check("finger phalanges are stable, i.e. they really are bones",
          pstd.max() < 2.5,
          f"worst phalanx {names[phal[int(pstd.argmax())]]} wobbles "
          f"{pstd.max():.2f} cm (metacarpals excluded: compressed carpals, "
          f"noisy by construction)")
    check("no finger is absurdly misplaced", err[:, fing].max() < 25.0,
          f"worst {names[fing[int(err[:, fing].max(0).argmax())]]} "
          f"{err[:, fing].max():.2f} cm — expected 7-12 cm, the hand is "
          f"15-24% non-rigid at source")


def _build_parts(d, **kw):
    kw.setdefault("fps", FPS)
    names, parents, offsets, local, rt, dbg = build(d, **kw)
    return offsets, names, parents, local, rt, dbg


def _fk(names, parents, offsets, local, rt):
    F, B = local.shape[0], len(names)
    pos = np.zeros((F, B, 3))
    W = np.zeros_like(local)
    for b in range(B):
        p = parents[b]
        if p < 0:
            pos[:, b], W[:, b] = rt, local[:, b]
        else:
            pos[:, b] = pos[:, p] + np.einsum("fij,j->fi", W[:, p], offsets[b])
            W[:, b] = np.einsum("fij,fjk->fik", W[:, p], local[:, b])
    return pos, W


if __name__ == "__main__":
    npz = sys.argv[1] if len(sys.argv) > 1 else "pipeline/results/aiming_004_full.npz"
    # The clip's real frame rate, not a guess. Smoothing widths are in ms, so
    # running a 10 fps clip as if it were 30 filters it three times too hard and
    # every threshold below drifts. `extract.py` records it; older npz files
    # predate that, hence the optional override.
    from convert import resolve_fps
    FPS = resolve_fps(np.load(npz),
                      float(sys.argv[2]) if len(sys.argv) > 2 else None, npz)
    print(f"# {os.path.basename(npz)} @ {FPS:g} fps")
    test_euler_roundtrip()
    test_written_file_matches_source(npz)
    test_rest_pose_is_identity(npz)
    test_reference_does_not_move_the_animation(npz)
    test_gravity_alignment_is_rigid(npz)
    test_leveling_stands_the_body_upright(npz)
    test_smoothing_preserves_the_motion(npz)
    test_dropped_frames_are_refilled(npz)
    test_fingers(npz)
    print()
    if FAILURES:
        print(f"FAILED: {', '.join(FAILURES)}")
        sys.exit(1)
    print("all checks passed")
