"""Choose the rest pose the BVH declares.

Why this file exists
--------------------
A BVH's posed geometry does not depend on which rest pose you declare. Working
through the algebra: the rendered bone vector is

    W[p] @ OFFSET[b]  =  (R_pose[p] @ R_ref[p].T) @ (R_ref[p] @ off_local[b])
                      =   R_pose[p] @ off_local[b]

with R_ref cancelling out. So the choice of reference pose changes the OFFSETs
and the rotation channel values, and leaves the animation bit-for-bit identical.

It matters anyway, because retargeting is defined relative to the rest pose.
`UniRig/retarget_bvh.py` computes `src_world @ src_rest_world.inverted()` and
applies it to the target's own rest — which is correct only if the two rest
poses are the SAME POSE. They were not: MHR's rest is a hard A-pose (upper arm
48 degrees below horizontal) and UniRig/Mixamo characters rig to a T-pose
(measured on z61_facedetail_rigged: LeftArm rest direction +0.996 X). The
retargeted character came out with its arms pinned horizontally, even though
the BVH itself was correct — visible in a stick-figure preview of the same file.

So we build a T-pose reference and declare that instead. Only the arm chain
needs moving; MHR's rest legs already sit within a few degrees of the target's.

The swing used here is minimal-arc, so it adds no twist. The forearm's axial
roll in the reference is therefore inherited from MHR's rest rather than matched
to the target character's, which is unknowable from our side. If a retargeted
forearm ever comes out rolled, this is the line to revisit.
"""
import numpy as np


def _minimal_arc(u, v):
    """Rotation matrix taking unit vector u to unit vector v, no twist."""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    c = float(np.dot(u, v))
    if c > 1 - 1e-9:
        return np.eye(3)
    if c < -1 + 1e-9:                      # antiparallel: any perpendicular axis
        axis = np.cross(u, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(u, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * K @ K
    a = np.cross(u, v)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


# (joint, child joint, desired world direction). +X is the subject's LEFT in the
# MHR frame — j75 (left shoulder) sits at x = +17.6 cm in the rest pose.
TPOSE_TARGETS = [
    (75, 76, (+1.0, 0.0, 0.0)),      # LeftArm     upper arm -> horizontal
    (76, 77, (+1.0, 0.0, 0.0)),      # LeftForeArm
    (39, 40, (-1.0, 0.0, 0.0)),      # RightArm
    (40, 41, (-1.0, 0.0, 0.0)),      # RightForeArm
]


def reference_pose(rest_pos, rest_rot, parents, mode="tpose"):
    """-> (ref_pos, ref_rot) — the pose the BVH will declare as its rest.

    mode "mhr"   : MHR's own rest pose, unmodified (A-pose).
    mode "tpose" : arms swung out to horizontal.
    """
    if mode == "mhr":
        return rest_pos.copy(), rest_rot.copy()
    if mode != "tpose":
        raise ValueError(f"unknown reference mode {mode!r}")

    n = len(parents)
    children = [[] for _ in range(n)]
    for j, p in enumerate(parents):
        if 0 <= p < n:
            children[p].append(j)

    def subtree(j):
        out, stack = [], [j]
        while stack:
            k = stack.pop()
            out.append(k)
            stack.extend(children[k])
        return out

    pos, rot = rest_pos.copy(), rest_rot.copy()
    for joint, child, target in TPOSE_TARGETS:
        cur = pos[child] - pos[joint]
        if np.linalg.norm(cur) < 1e-9:
            continue
        A = _minimal_arc(cur, np.asarray(target, dtype=float))
        idx = subtree(joint)
        pos[idx] = pos[joint] + (pos[idx] - pos[joint]) @ A.T
        rot[idx] = A @ rot[idx]
    return pos, rot


def describe(rest_pos, ref_pos):
    """Human-readable before/after for the joints we moved."""
    lines = []
    for joint, child, target in TPOSE_TARGETS:
        def ang(P):
            v = P[child] - P[joint]
            v = v / np.linalg.norm(v)
            return np.degrees(np.arcsin(np.clip(-v[1], -1, 1)))
        lines.append(f"  j{joint}->j{child}: {ang(rest_pos):+6.1f} deg below "
                     f"horizontal -> {ang(ref_pos):+6.1f}")
    return "\n".join(lines)
