"""Rest skeleton for a clip, in EXACTLY the frame the pose output lives in.

Why this exists
---------------
The obvious approach — read `joint_translation_offsets` / `joint_prerotations`
off the TorchScript skeleton and forward-kinematic a rest pose — does NOT
reproduce the estimator's own numbers. Empirically the best of all 24
signed-permutation frame conventions still leaves a 0.52 mean direction cosine
across the body, i.e. nonsense. The raw skeleton buffers are in a different
frame/scale than the estimator output, and guessing the transform is exactly the
kind of unverifiable coordinate archaeology that sank the old pipeline.

So don't guess. `pred_joint_coords` and `pred_global_rots` both come from ONE
momentum skel-state (mhr_head.py:230). Re-run that same TorchScript module with
the clip's own shape/scale parameters and a ZERO pose vector, and the rest
positions and rest global rotations come back in the identical frame, at the
identical scale, for the identical subject. Nothing to reconcile.

Layout of `mhr_model_params` (204) = [pose(136), scale(68)]. Verified by
`verify()` below, which reproduces the saved per-frame joint coords to <1e-4 m.
"""
import os

import numpy as np
import torch

N_POSE = 136
N_SCALE = 68
N_JOINTS = 127

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
MHR_PT = os.path.join(REPO, "weights", "assets", "mhr_model.pt")


def load_mhr(device="cpu"):
    return torch.jit.load(MHR_PT, map_location=device)


def _skel_state(mhr, shape, model_params, expr, device):
    """-> (joint_coords_m (127,3), joint_global_rots (127,3,3))"""
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32,
                                  device=device)[None]
    with torch.no_grad():
        _, skel = mhr(t(shape), t(model_params), t(expr))
    coords, quats, _ = torch.split(skel, [3, 4, 1], dim=2)
    # roma convention: quaternions are xyzw, same call mhr_head.py uses
    import roma
    R = roma.unitquat_to_rotmat(quats)
    return (coords[0].cpu().numpy() / 100.0, R[0].cpu().numpy())


def joint_parents(mhr=None, device="cpu"):
    """(127,) int parent index per MHR joint; -1 at the root."""
    mhr = mhr or load_mhr(device)
    return mhr.character_torch.skeleton.joint_parents.cpu().numpy().astype(int)


def rest_state(npz, frame=0, device="cpu", mhr=None):
    """Rest skeleton for the clip: zero pose, clip's own shape + scale.

    Returns (rest_pos_m (127,3), rest_rot (127,3,3)).
    """
    mhr = mhr or load_mhr(device)
    mp = np.asarray(npz["mhr_model_params"][frame]).copy()
    mp[:N_POSE] = 0.0                      # zero the pose, keep the scales
    expr = np.zeros_like(npz["expr_params"][frame])
    return _skel_state(mhr, npz["shape_params"][frame], mp, expr, device)


# Joints whose rotations this module CANNOT reproduce from the saved params: the
# wrists and everything below them. The hand pose is refined by a separate head
# (sam3d_body.py `camera_project_hand`) whose result never lands back in
# `mhr_model_params`, so re-running the module with those params returns the
# unrefined hand. Positions still match to 1e-7 and the body is unaffected.
#
# This does NOT compromise the conversion. Pose always comes from
# `pred_global_rots` directly; the module is only ever re-run at ZERO pose, to
# get a rest skeleton, and a rest hand is a rest hand either way. Checked: the
# resulting wrist local rotations run 9-11 deg from rest across walking_010,
# which is a wrist, not a corrupted frame.
HAND_JOINTS = frozenset(range(41, 69)) | frozenset(range(77, 105))


def verify(npz, device="cpu", frames=(0, 7, 15, 29)):
    """Re-run MHR with the SAVED params and check we reproduce saved joints.

    This is the load-bearing check: it proves the 204-vector split, the
    quaternion convention, and the /100 scaling are all understood correctly.

    NOTE the flip. `pred_joint_coords` comes back Y-down (mhr_head.py:344) and
    this module's output does not, so the comparison has to undo it. Without
    that this check failed by 3.46 m on every clip it was ever run against —
    while the underlying reconstruction was correct to 1.3e-07 m.
    """
    from skeleton import MHR_FLIP
    flip = np.array(MHR_FLIP)
    body = np.array([j for j in range(N_JOINTS) if j not in HAND_JOINTS])
    mhr = load_mhr(device)
    errs = []
    for f in frames:
        if f >= len(npz["mhr_model_params"]):
            continue
        pos, rot = _skel_state(mhr, npz["shape_params"][f],
                               npz["mhr_model_params"][f],
                               npz["expr_params"][f], device)
        dp = np.abs(pos * flip - npz["pred_joint_coords"][f]).max()
        dr = np.abs(rot[body] - npz["pred_global_rots"][f][body]).max()
        errs.append((f, dp, dr))
    return errs


if __name__ == "__main__":
    import sys
    d = np.load(sys.argv[1] if len(sys.argv) > 1
                else "pipeline/results/aiming_004_full.npz")
    print("=== reproduce saved skel state from saved params ===")
    for f, dp, dr in verify(d):
        flag = "OK" if (dp < 1e-4 and dr < 1e-4) else "MISMATCH"
        print(f"  frame {f:3d}  max |dpos| {dp:.3e} m   max |dR| {dr:.3e}   {flag}")

    P, R = rest_state(d)
    print("\n=== rest state (zero pose, clip's shape+scale) ===")
    print(f"  joints {P.shape}  height {P[:, 1].max() - P[:, 1].min():.3f} m")
    print(f"  bbox min {P.min(0).round(3)}  max {P.max(0).round(3)}")
    print(f"  root pos {P[0].round(4)}   root R diag {np.diag(R[0]).round(4)}")
