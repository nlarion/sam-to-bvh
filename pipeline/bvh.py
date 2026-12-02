"""Minimal BVH writer + independent reader/FK.

The reader is not here for convenience — it exists so `test_convert.py` can
re-derive world joint positions from the written text file and compare them
against the source. That check is the only thing standing between us and the
Euler-order class of bug that cost the previous pipeline a year (it decomposed
under Rz*Ry*Rx and recomposed under Rx*Ry*Rz — 176 degrees worst case).

Channel-order semantics used throughout, and verified by that test:

    CHANNELS Zrotation Xrotation Yrotation   ==>   R_local = Rz @ Rx @ Ry

which is scipy's INTRINSIC (uppercase) 'ZXY' with angles listed in channel
order. Lowercase 'zxy' would be extrinsic and give the reversed product. If you
change ROT_ORDER, change nothing else — the writer and reader both derive from
it, and the test will catch you if the two ever disagree.
"""
import numpy as np
from scipy.spatial.transform import Rotation

ROT_ORDER = "ZXY"          # scipy intrinsic; channels are written in this order
_AXIS_CHANNEL = {"X": "Xrotation", "Y": "Yrotation", "Z": "Zrotation"}


def rotmat_to_channels(R):
    """(..., 3, 3) -> (..., 3) degrees, ordered to match ROT_ORDER's channels."""
    return Rotation.from_matrix(R).as_euler(ROT_ORDER, degrees=True)


def channels_to_rotmat(angles, order=ROT_ORDER):
    return Rotation.from_euler(order, angles, degrees=True).as_matrix()


def write_bvh(path, names, parents, offsets, local_rots, root_trans,
              frame_time, end_sites=frozenset()):
    """Write a BVH.

    names/parents/offsets   describe the rest skeleton; offsets are in the
                            file's units (cm here) and define the rest pose,
                            which in BVH always has every rotation at zero.
    local_rots  (F, B, 3, 3) rotation of each bone relative to its parent.
    root_trans  (F, 3)       world position of the root joint.
    end_sites   names to emit as `End Site` (no channels, no motion data).
    """
    B = len(names)
    children = [[] for _ in range(B)]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)

    rot_channels = [_AXIS_CHANNEL[a] for a in ROT_ORDER]
    lines = ["HIERARCHY"]
    motion_bones = []

    def emit(i, depth):
        pad = "\t" * depth
        if names[i] in end_sites:
            lines.append(f"{pad}End Site")
            lines.append(f"{pad}{{")
            lines.append(f"{pad}\tOFFSET {offsets[i][0]:.6f} "
                         f"{offsets[i][1]:.6f} {offsets[i][2]:.6f}")
            lines.append(f"{pad}}}")
            return
        kind = "ROOT" if parents[i] < 0 else "JOINT"
        lines.append(f"{pad}{kind} {names[i]}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}\tOFFSET {offsets[i][0]:.6f} "
                     f"{offsets[i][1]:.6f} {offsets[i][2]:.6f}")
        if parents[i] < 0:
            lines.append(f"{pad}\tCHANNELS 6 Xposition Yposition Zposition "
                         + " ".join(rot_channels))
        else:
            lines.append(f"{pad}\tCHANNELS 3 " + " ".join(rot_channels))
        motion_bones.append(i)
        for c in children[i]:
            emit(c, depth + 1)
        if not children[i]:
            # A channel-bearing leaf still needs an End Site. It must NOT be
            # zero-length: Blender's BVH importer reports "zero length node
            # found" and drops the bone, so a hand with no fingers mapped would
            # silently vanish from the rig. Continue the bone's own direction by
            # a quarter of its length — for LeftHand that is the forearm axis,
            # which is roughly where the knuckles are.
            stub = np.asarray(offsets[i], dtype=float)
            n = np.linalg.norm(stub)
            stub = stub / n * (0.25 * n) if n > 1e-6 else np.array([0.0, 1.0, 0.0])
            lines.append(f"{pad}\tEnd Site")
            lines.append(f"{pad}\t{{")
            lines.append(f"{pad}\t\tOFFSET {stub[0]:.6f} {stub[1]:.6f} "
                         f"{stub[2]:.6f}")
            lines.append(f"{pad}\t}}")
        lines.append(f"{pad}}}")

    roots = [i for i, p in enumerate(parents) if p < 0]
    assert len(roots) == 1, f"BVH needs exactly one root, got {roots}"
    emit(roots[0], 0)

    F = local_rots.shape[0]
    lines += ["MOTION", f"Frames: {F}", f"Frame Time: {frame_time:.8f}"]

    eul = rotmat_to_channels(local_rots.reshape(-1, 3, 3)).reshape(F, B, 3)
    for f in range(F):
        row = [f"{root_trans[f][0]:.6f}", f"{root_trans[f][1]:.6f}",
               f"{root_trans[f][2]:.6f}"]
        for i in motion_bones:
            row += [f"{eul[f, i, 0]:.6f}", f"{eul[f, i, 1]:.6f}",
                    f"{eul[f, i, 2]:.6f}"]
        lines.append(" ".join(row))

    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    return motion_bones


# ---------------------------------------------------------------- reader ----

def read_bvh(path):
    """Parse a BVH into (names, parents, offsets, channels, motion, frame_time).

    `channels[i]` is the list of channel names for bone i, in file order.
    End Sites are returned as bones named "<parent>_EndSite" with no channels.
    """
    tokens = open(path).read().split("\n")
    names, parents, offsets, channels = [], [], [], []
    stack, i = [], 0

    while i < len(tokens):
        t = tokens[i].split()
        i += 1
        if not t:
            continue
        if t[0] in ("ROOT", "JOINT"):
            names.append(t[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(None)
            channels.append([])
            stack.append(len(names) - 1)
        elif t[0] == "End" and len(t) > 1 and t[1] == "Site":
            names.append(names[stack[-1]] + "_EndSite")
            parents.append(stack[-1])
            offsets.append(None)
            channels.append([])
            stack.append(len(names) - 1)
        elif t[0] == "OFFSET":
            offsets[stack[-1]] = np.array([float(v) for v in t[1:4]])
        elif t[0] == "CHANNELS":
            channels[stack[-1]] = t[2:]
        elif t[0] == "}":
            stack.pop()
        elif t[0] == "MOTION":
            break

    n_frames = int(tokens[i].split()[1]); i += 1
    frame_time = float(tokens[i].split()[2]); i += 1
    rows = []
    for line in tokens[i:]:
        if line.strip():
            rows.append([float(v) for v in line.split()])
    motion = np.array(rows[:n_frames])
    return (names, np.array(parents), np.stack(offsets), channels,
            motion, frame_time)


def fk(names, parents, offsets, channels, motion):
    """Forward-kinematic a parsed BVH. -> (positions (F,B,3), world_rots (F,B,3,3))

    Deliberately written from the BVH spec rather than reusing the writer's
    helpers, so that agreement between the two is evidence rather than tautology.
    """
    F, B = motion.shape[0], len(names)
    pos = np.zeros((F, B, 3))
    rot = np.zeros((F, B, 3, 3))
    col = 0
    slots = []
    for i in range(B):
        slots.append((col, channels[i]))
        col += len(channels[i])

    for f in range(F):
        for i in range(B):
            start, ch = slots[i]
            trans = np.zeros(3)
            R = np.eye(3)
            for k, name in enumerate(ch):
                v = motion[f, start + k]
                if name == "Xposition":
                    trans[0] = v
                elif name == "Yposition":
                    trans[1] = v
                elif name == "Zposition":
                    trans[2] = v
                else:
                    axis = name[0]
                    R = R @ Rotation.from_euler(axis, v, degrees=True).as_matrix()
            p = parents[i]
            if p < 0:
                pos[f, i] = offsets[i] + trans
                rot[f, i] = R
            else:
                pos[f, i] = pos[f, p] + rot[f, p] @ offsets[i]
                rot[f, i] = rot[f, p] @ R
    return pos, rot
