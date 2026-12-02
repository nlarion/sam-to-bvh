"""MHR (127 joints) -> Mixamo bone mapping.

Joint indices were identified by nearest-position matching against the named
mhr70 keypoints (see NOTES below), not by guessing from the hierarchy. Match
distances are recorded so a future reader can tell a solid identification from
a loose one.

FRAME CONVENTION — read this before touching anything
-----------------------------------------------------
The estimator returns positions and rotations in DIFFERENT frames:

    pred_joint_coords   has  [..., [1, 2]] *= -1  applied  (mhr_head.py:344)
    pred_global_rots    does NOT

So `pred_joint_coords` is Y-DOWN and `pred_global_rots` is Y-UP. Mixing them
silently produces a plausible-looking, wrong skeleton. Everything here works in
the MHR frame (Y-up, Z-forward, +X = subject's left), so positions get flipped
back on load via `MHR_FLIP`. `rest.py` returns raw skel-state values and is
already in the MHR frame.

CHAIN COMPRESSION
-----------------
MHR has more joints than Mixamo in three places. Where a Mixamo bone's source
joint is not a direct child of its parent's source joint, the skipped joint's
rotation is still captured (we take the deeper joint's GLOBAL rotation, which
includes it) but its position contribution is folded into a single straight
offset. Marked `compressed` below.
"""

# name, parent (None = root), mhr joint index, compressed-through
MIXAMO_BONES = [
    ("Hips",           None,        1,   None),
    ("Spine",          "Hips",      34,  None),
    ("Spine1",         "Spine",     36,  35),      # MHR spine is 4 long, Mixamo is 3
    ("Spine2",         "Spine1",    37,  None),

    ("Neck",           "Spine2",    110, None),
    ("Head",           "Neck",      113, 111),     # j111 is a neck twist helper
    ("HeadTop_End",    "Head",      126, None),

    ("LeftShoulder",   "Spine2",    74,  None),
    ("LeftArm",        "LeftShoulder", 75, None),
    ("LeftForeArm",    "LeftArm",   76,  None),
    ("LeftHand",       "LeftForeArm", 77, None),

    ("RightShoulder",  "Spine2",    38,  None),
    ("RightArm",       "RightShoulder", 39, None),
    ("RightForeArm",   "RightArm",  40,  None),
    ("RightHand",      "RightForeArm", 41, None),

    ("LeftUpLeg",      "Hips",      2,   None),
    ("LeftLeg",        "LeftUpLeg", 3,   None),
    ("LeftFoot",       "LeftLeg",   5,   4),       # j4/j5 are coincident
    ("LeftToeBase",    "LeftFoot",  7,   6),       # j6 is the heel, not in Mixamo
    ("LeftToe_End",    "LeftToeBase", 8, None),

    ("RightUpLeg",     "Hips",      18,  None),
    ("RightLeg",       "RightUpLeg", 19, None),
    ("RightFoot",      "RightLeg",  21,  20),
    ("RightToeBase",   "RightFoot", 23,  22),
    ("RightToe_End",   "RightToeBase", 24, None),
]

# --------------------------------------------------------------- fingers ----
# Opt-in (`--fingers`). Off by default because UniRig-rigged characters have no
# finger bones, so 40 extra bones would triple the file for nothing; retarget
# just skips names the target lacks.
#
# Identified the same way as the body: nearest-position match against the named
# mhr70 keypoints, which include every finger joint. Every match was 0.00 cm, so
# these are exact, not approximate. The keypoint names also settle the anatomy:
# "third-joint" is the knuckle (MCP), "second" the PIP, "first" the DIP.
#
# MHR orders each hand PINKY, RING, MIDDLE, INDEX, THUMB — not the other way
# round, which is what a reasonable person guesses and what a first pass here
# assumed. Left is right + 36 throughout.
#
# Two MHR joints per hand have no Mixamo counterpart and are compressed away:
# the zero-length wrist helper (j42 / j78) and the mobile outer metacarpal base
# of the pinky and thumb (j43 / j60, j79 / j96). Mixamo's Finger1 starts at the
# knuckle, so those carpals fold into the Finger1 OFFSET.
_FINGERS = [
    # name,   knuckle(=Finger1), compressed-through
    ("Pinky",  44, 43),
    ("Ring",   48, None),
    ("Middle", 52, None),
    ("Index",  56, None),
    ("Thumb",  61, 60),      # Thumb1 = CMC; j60 is a carpal helper
]


def _finger_bones():
    out = []
    for side, delta in (("Right", 0), ("Left", 36)):
        hand = f"{side}Hand"
        for finger, knuckle, skipped in _FINGERS:
            j = knuckle + delta
            base = f"{hand}{finger}"
            out.append((f"{base}1", hand, j,
                        (skipped + delta) if skipped is not None else 42 + delta))
            out.append((f"{base}2", f"{base}1", j + 1, None))
            out.append((f"{base}3", f"{base}2", j + 2, None))
            out.append((f"{base}4", f"{base}3", j + 3, None))   # tip -> End Site
    return out


FINGER_BONES = _finger_bones()

# Bones with no rotation channels — BVH End Site. Mixamo names them *_End.
END_SITES = ({"HeadTop_End", "LeftToe_End", "RightToe_End"}
             | {b[0] for b in FINGER_BONES if b[0].endswith("4")})

# Positions come out of the estimator Y-down; rotations do not. Undo the flip.
MHR_FLIP = (1.0, -1.0, -1.0)

# How the mhr70 keypoint match resolved, in cm, on aiming_004. Anything above
# ~2 cm is an approximate identification, not a wrong one — the mhr70 keypoints
# are surface landmarks (acromion, heel) while these are skeleton joints.
IDENTIFICATION_NOTES = {
    2: "left-hip 0.00", 3: "left-knee 0.00", 5: "left-ankle 0.26",
    6: "left-heel 4.11", 8: "left-big-toe-tip 5.08",
    18: "right-hip 0.00", 19: "right-knee 0.00", 21: "right-ankle 0.50",
    39: "right-shoulder 0.00", 40: "right-elbow 1.92", 41: "right-wrist 0.00",
    75: "left-shoulder 0.00", 76: "left-elbow 1.90", 77: "left-wrist 0.00",
    110: "neck 2.43 (matched j112, a zero-offset child of j110)",
}


def bone_list(fingers=False):
    return MIXAMO_BONES + (FINGER_BONES if fingers else [])


def compressed_bones(fingers=False):
    """Bones whose world position carries chain-compression error.

    Includes descendants: the error propagates down the chain even when the
    child itself maps one-to-one.
    """
    out = set()
    for name, par, _, skipped in bone_list(fingers):
        if skipped is not None or par in out:
            out.add(name)
    return out


def bone_table(fingers=False):
    """-> (names, parent_index, mhr_index) with parents guaranteed before children."""
    bones = bone_list(fingers)
    names = [b[0] for b in bones]
    index = {n: i for i, n in enumerate(names)}
    parents, mhr = [], []
    for name, par, j, _ in bones:
        p = -1 if par is None else index[par]
        assert p < len(parents), f"{name}: parent {par} must be declared first"
        parents.append(p)
        mhr.append(j)
    return names, parents, mhr
