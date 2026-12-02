"""World-space root motion, and gravity alignment.

A common misreading of the estimator
-----------------------------------
`--root camt` was documented as "crop-relative camera translation, NOT world
travel". That is not what `pred_cam_t` is. Read `camera_head.py:84-99`:

    bs = bbox_size * s * default_scale_factor
    tz = 2 * focal_length / bs
    cx = 2 * (bbox_center_x - img_w / 2) / bs          <- FULL image, not crop
    pred_cam_t = [tx + cx, ty + cy, tz]
    j3d_cam    = points_3d + pred_cam_t                <- then projected with
                                                          the real intrinsics

The bbox-centre and image-centre terms are exactly what takes it out of the crop
and into the full image, and `tz` carries metric depth. `pred_cam_t` is therefore
the camera-space position, in metres, of the estimator's origin joint j0. It is
world travel, up to the (unknown, constant) pose of the camera.

Two independent checks that the scale is real, on walking_010:

    bbox height * Z / focal = 1.84 m subject height at frame 0
                              1.85 m at frame 142        (self-consistent)
    lateral travel           1.40 m
    an older MediaPipe pipeline   travel_ratio 1.515 leg-lengths ~= 1.36 m

Two pipelines that share no code agree to 3%. The travel was in the data the
whole time.

What still had to be solved
---------------------------
1. **Gravity.** The estimator works in CAMERA space. A camera tilted down (a
   phone at chest height angled at a walker) tips the whole scene forward, so the
   character leans — the "Trump lean", measured at +8 to +21 deg across our
   clips. We recover UP from the body itself (`body_vertical`): over a clip the
   subject's dominant body axis is vertical. An earlier version fit a plane to
   the foot contacts, but a walk's contacts are nearly 1-D so it under-corrected
   and refused on in-place/treadmill clips; the body is the better, always-
   available reference. The floor contacts are still used, but only for HEIGHT.
2. **Depth noise.** Depth comes from apparent size, so it is far noisier than
   the image-plane axes -- measured on walking_010, residual against a 9-tap
   mean: X 0.33 cm, Y 0.18 cm, **Z 1.46 cm**, with 10x the acceleration. Filter
   the axes separately or you either keep the depth jitter or destroy the real
   lateral motion.
3. **Floor height.** j0 sits ~7 cm above the lowest foot, so putting j0 at Y=0
   buries the feet. We offset by the measured contact height instead.

Gravity alignment is a rotation of the whole body, not just the root, so
`convert.py` applies the returned `G` to `pred_global_rots` AND
`pred_joint_coords`. The BVH OFFSETs are invariant under it -- they are built as
`R_rest[p] @ R_pose[f,p].T @ (pos[f,b] - pos[f,p])`, and a global G cancels
between the `R_pose.T` and the position difference -- so leveling changes the
animation and leaves the rest skeleton alone. `test_convert.py` asserts this.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from skeleton import MHR_FLIP

M_TO_CM = 100.0

# MHR joints that touch the floor: ankles and toe tips, both sides. Identified
# in skeleton.py by keypoint matching (left-ankle 0.26 cm, left-big-toe-tip
# 5.08 cm -- the toe is a surface landmark, hence the looser match).
FOOT_JOINTS = (5, 8, 21, 24)

# Cutoffs in Hz. Z is the depth axis and gets a much harder filter; see the
# noise measurement above.
#
# CUTOFF_Z was chosen by sweeping it against stance-foot skate on walking_010 --
# the right target, because a correct root trajectory holds the planted foot
# still in world space. Skate is in cm/frame at 30 fps; netZ is real depth
# travel, the signal we must not eat:
#
#     cutoff Hz    off   4.0   3.0   2.0   1.5   1.0   0.7   0.4
#     skate       2.00  1.27  1.22  1.18  1.16  1.12  0.86  0.70
#     netZ (m)    0.68  0.67  0.66  0.65  0.65  0.64  0.62  0.58
#     netX (m)    1.40  1.40  1.40  1.40  1.40  1.40  1.40  1.40
#
# Note there is NO knee: skate improves all the way down, because a frozen depth
# has no skate at all. That is the trap described above, in miniature.
# What decides it is the exchange rate. Down to 2 Hz we buy -41% skate for -4%
# of the real depth travel; below ~1 Hz it flattens into a straight trade of
# signal for smoothness. So: 2 Hz, the point where the bargain stops being
# lopsided, not the point where the metric stops improving.
#
# netX is untouched throughout, which is the control -- the lateral axis is not
# filtered by CUTOFF_Z, and it does not move.
CUTOFF_XY = 6.0
CUTOFF_Z = 2.0


def _lowpass(x, fps, cutoff):
    """Zero-phase Gaussian low-pass along axis 0.

    Gaussian rather than Butterworth on purpose: `filtfilt` needs the signal to
    be several times the filter order and silently raises on short clips, and we
    convert 30-frame clips. `gaussian_filter1d(mode="nearest")` is zero-phase,
    has no startup transient, and degrades gracefully on any length.
    """
    if cutoff is None or cutoff <= 0:
        return np.asarray(x, dtype=float)
    sigma = fps / (2.0 * np.pi * cutoff)
    if sigma < 1e-3:
        return np.asarray(x, dtype=float)
    return gaussian_filter1d(np.asarray(x, dtype=float), sigma, axis=0,
                             mode="nearest")


def camera_space(npz, joints=None):
    """Absolute camera-space joint positions, in the MHR frame (Y-up), metres.

    `pred_joint_coords` is j0-centred; `pred_cam_t` is where j0 actually is.
    Both arrive Y-down (mhr_head.py:344 flips the coords but not the rotations),
    so MHR_FLIP is applied once, to the sum.
    """
    cam = np.asarray(npz["pred_cam_t"], dtype=float)          # (F, 3)
    jc = np.asarray(npz["pred_joint_coords"], dtype=float)    # (F, J, 3)
    if joints is not None:
        jc = jc[:, joints]
    return (cam[:, None, :] + jc) * np.array(MHR_FLIP)


def _minimal_arc(u, v):
    """Rotation taking unit vector u to unit vector v, with no twist about it."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.asarray(v, float) / np.linalg.norm(v)
    c = float(np.dot(u, v))
    if c > 1 - 1e-12:
        return np.eye(3)
    a = np.cross(u, v)
    s = np.linalg.norm(a)
    if s < 1e-12:                       # antiparallel; never happens for a floor
        return -np.eye(3)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))


def contact_points(npz, fps, speed_q=0.8):
    """The planted foot, one point per frame. -> (N, 3) m

    Take the LOWEST of the four foot joints on each frame. During a walk that is
    the stance foot by definition, so it needs no contact classifier and it
    yields one point per frame spread along the whole path — which is what
    constrains the plane's tilt.

    A first version instead selected "slow AND low" frames per joint and pooled
    all four. It works, but it mixes ankles (~7 cm above the sole) with toe tips
    in one plane fit, which inflated the residual to 3.4 cm rms and biased the
    floor height upward by ~5 cm, burying the feet.

    The speed gate only drops frames where even the lowest foot is moving fast —
    a running flight phase, where nothing is planted.
    """
    pos = camera_space(npz, FOOT_JOINTS)                # (F, 4, 3) Y-up
    if len(pos) < 3:
        return pos.reshape(-1, 3)
    lowest = np.argmin(pos[:, :, 1], axis=1)            # (F,)
    stance = pos[np.arange(len(pos)), lowest]           # (F, 3)
    speed = np.linalg.norm(np.gradient(stance, axis=0), axis=1) * fps
    sel = speed <= np.quantile(speed, speed_q)
    return stance[sel] if sel.sum() >= 6 else stance


# Where the floor sits among the stance-foot heights. Not the median: a walk
# spends part of every stride with the "lowest" foot mid-swing, and the median
# over those sits a few cm high, which drives the whole character into the
# ground. A low quantile takes the planted frames without chasing one outlier.
FLOOR_Q = 0.15

# MHR joints of the torso-and-legs core, used to estimate which way is up. Arms
# and hands are excluded on purpose: they spread horizontally and swing, which
# would tilt the estimate. Indices from skeleton.py (hips, spine chain, neck,
# head, both legs).
CORE_MHR = (1, 34, 36, 37, 110, 113, 2, 3, 5, 18, 19, 21)

# Refuse the body-vertical estimate past this. A standing/walking subject's body
# axis is within ~20 deg of vertical; a larger number means the subject is not
# upright on average (lying down, deep crouch) and the "upright" prior is wrong.
MAX_BODY_TILT_DEG = 35.0


def body_vertical(npz, joints=CORE_MHR):
    """Gravity from the body itself: the subject's mean long axis is 'up'.

    Why not the floor. Camera tilt (a phone at chest height angled down at a
    walker) pitches the WHOLE scene forward, so the character leans -- measured
    at +8 to +21 deg of forward lean across our clips, the "Trump lean". The
    floor-plane fit that used to correct this needs the feet to span a 2-D patch
    of ground; a walk gives a nearly 1-D line, so it under-corrected (left ~8 deg
    on walking_010) and refused outright on in-place clips. It also cannot help a
    treadmill, where there is no travel at all.

    The body is a better gravity reference than the floor here, and it is always
    available. Over a whole clip the dominant axis of the torso-and-legs joint
    cloud is the subject's vertical: a full stride is fore/aft symmetric, so the
    swing averages out and the tall body axis (~1.7 m) dwarfs any horizontal
    spread. PCA (SVD) finds it; rotate it onto +Y.

    This assumes the subject is UPRIGHT ON AVERAGE. That is exactly the prior we
    want -- the complaint is characters leaning when they should stand straight
    -- and it is safe for flat-ground walking. It deliberately does NOT flatten
    a genuine posture: a runner's forward lean and a fighter's crouch survive,
    because their per-frame lean sits around a body axis that is itself still
    near-vertical (verified: running keeps +6 deg torso, fighter +11 deg).

    -> (G (3,3) taking the body axis onto +Y, tilt_deg, info)
    """
    P = camera_space(npz, joints)                # (F, C, 3) camera frame, Y-up
    P = P - P[:, :1]                             # hips-relative, per frame
    X = P.reshape(-1, 3)
    X = X - X.mean(0)
    _, s, Vt = np.linalg.svd(X, full_matrices=False)
    up = Vt[0]
    if up[1] < 0:                                # PCA sign is arbitrary; head-up
        up = -up
    tilt = float(np.degrees(np.arccos(np.clip(up[1], -1, 1))))
    info = {"method": "body-vertical", "tilt_deg": tilt,
            "axis_dominance": float(s[0] / (s[1] + 1e-9))}
    # A clearly non-vertical body (dominance low, or absurd tilt) means the
    # upright prior does not hold; decline rather than invent a rotation.
    if tilt > MAX_BODY_TILT_DEG or info["axis_dominance"] < 1.3:
        info["applied"] = False
        info["reason"] = (f"body axis not clearly vertical (tilt {tilt:.1f} deg, "
                          f"dominance {info['axis_dominance']:.2f}); left as-is")
        return np.eye(3), tilt, info
    info["applied"] = True
    return _minimal_arc(up, [0.0, 1.0, 0.0]), tilt, info


def solve(npz, root_joint, fps, mode="world", level=True,
          cutoff_xy=CUTOFF_XY, cutoff_z=CUTOFF_Z):
    """-> (G, root_trans_cm, info)

    G            (3,3) gravity alignment; caller must apply it to the pose
                 rotations and positions too, not just to the root.
    root_trans   (F, 3) cm, world position of the BVH root bone.

    mode "none"    in place: the root is pinned at its own mean ground position.
                   Body is still leveled and still stands on the floor.
    mode "camera"  raw camera translation, unfiltered, unleveled. Diagnostic.
    mode "world"   filtered, leveled, floor at Y=0.
    """
    info = {"mode": mode}
    F = len(np.asarray(npz["pred_cam_t"]))

    if mode == "camera":
        raw = camera_space(npz, [root_joint])[:, 0]
        info["level"] = {"applied": False, "reason": "mode=camera"}
        return np.eye(3), raw * M_TO_CM, info

    # Filter the camera translation BEFORE anything geometric. Depth is the
    # noisy axis and it is a camera-frame axis, so it has to be filtered here,
    # while the axes still mean what the measurement said they mean.
    cam = np.asarray(npz["pred_cam_t"], dtype=float).copy()
    if mode != "camera":
        cam[:, 0] = _lowpass(cam[:, 0], fps, cutoff_xy)
        cam[:, 1] = _lowpass(cam[:, 1], fps, cutoff_xy)
        cam[:, 2] = _lowpass(cam[:, 2], fps, cutoff_z)
    info["depth_smoothing_cm"] = float(np.abs(
        cam[:, 2] - np.asarray(npz["pred_cam_t"], float)[:, 2]).mean() * M_TO_CM)

    filtered = dict(npz)
    filtered["pred_cam_t"] = cam

    # TILT from the body, not the floor (see body_vertical). HEIGHT from the
    # feet: once the body is upright, put the floor under the lowest foot.
    G = np.eye(3)
    if level:
        G, tilt, ginfo = body_vertical(filtered)
        info["level"] = ginfo
    else:
        info["level"] = {"applied": False, "reason": "--no-level"}

    pts = contact_points(filtered, fps) @ G.T
    ground_h = float(np.quantile(pts[:, 1], FLOOR_Q)) if len(pts) else 0.0

    root = camera_space(filtered, [root_joint])[:, 0] @ G.T     # (F, 3) m, Y-up
    root[:, 1] -= ground_h                                      # floor at Y=0

    if mode == "none":
        root[:, 0] = root[:, 0].mean()
        root[:, 2] = root[:, 2].mean()

    # Recentre horizontally. These are camera-space coordinates, so the subject
    # sits at whatever the camera distance was -- 4.2 to 4.8 m of Z on
    # walking_010 -- and a character that spawns 4.5 m from the origin is
    # awkward to frame and to retarget. Centre on the MEAN of the path, not the
    # first frame, so a fixed preview camera sees the whole walk rather than the
    # subject leaving frame. Y is deliberately untouched: it is height above the
    # fitted floor and 0 means standing on it.
    root[:, 0] -= root[:, 0].mean()
    root[:, 2] -= root[:, 2].mean()

    travel = float(np.linalg.norm(root[-1, [0, 2]] - root[0, [0, 2]]))
    info["travel_m"] = travel
    info["path_length_m"] = float(np.linalg.norm(
        np.diff(root[:, [0, 2]], axis=0), axis=1).sum())
    info["root_height_m"] = float(np.median(root[:, 1]))
    return G, root * M_TO_CM, info


def describe(info):
    g = info.get("level", {})
    out = [f"  root mode        {info['mode']}"]
    if "depth_smoothing_cm" in info:
        out.append(f"  depth filter     moved Z by "
                   f"{info['depth_smoothing_cm']:.2f} cm mean")
    if g.get("applied"):
        out.append(f"  gravity align    body-vertical, un-leaned "
                   f"{g['tilt_deg']:.1f} deg (dominance "
                   f"{g.get('axis_dominance', 0):.1f})")
    else:
        out.append(f"  gravity align    NOT applied ({g.get('reason', '?')})")
    if "travel_m" in info:
        out.append(f"  travel           {info['travel_m']:.2f} m net, "
                   f"{info['path_length_m']:.2f} m along the path")
        out.append(f"  root height      {info['root_height_m']:.2f} m "
                   f"above the floor")
    return "\n".join(out)
