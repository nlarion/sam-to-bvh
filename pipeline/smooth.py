"""Temporal smoothing, in rotation space, plus dropped-frame repair.

Single-image inference has no temporal prior at all: every frame is estimated
independently, so the per-frame error is independent too and shows up as jitter.
That is where the occlusion shakiness comes from.

Smooth in ROTATION space, never on Euler channels. Euler is a lossy, gimbal-prone
intermediate and filtering it mixes axes that are not commutative; the entire
point of this rewrite was to stop treating Euler as a representation. Everything
here works on the world rotation matrices, before `convert.py` ever decomposes.

Method
------
Naively low-passing quaternion components and renormalising is only correct to
first order and drifts on fast motion. Instead:

  1. hemisphere-align the quaternion track (q and -q are the same rotation, and
     a sign flip mid-clip looks like a 360 deg spike to any linear filter);
  2. Gaussian-filter the components and renormalise -- a good *base point*, not
     the answer;
  3. re-express every raw sample in the tangent space at that base point,
     filter the tangent vectors, and map back.

Step 3 is one Karcher-mean iteration about a nearby point, so the result is
correct to second order in the angular deviation. At 30 fps the deviations are a
few degrees and this is exact for our purposes.

Reading the numbers
-------------------
Smoothing ALWAYS improves a jitter metric, including when it is destroying real
motion -- a constant pose scores perfectly. So `report()` prints jitter reduction
next to **fidelity**, the mean angular distance moved from the raw estimate. A
run that cuts jitter 40% while moving joints 8 deg is not a win, it is a
different animation. Judge on `preview.py`, use these to catch over-filtering.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

# Default filter width. 33 ms is one frame at 30 fps: enough to knock down
# per-frame independent error, short enough that a footfall stays a footfall.
DEFAULT_SIGMA_MS = 33.0


def _sigma_frames(sigma_ms, fps):
    return max(float(sigma_ms) * fps / 1000.0, 0.0)


def _hemisphere_align(q):
    """(F, N, 4) -> same rotations, sign-continuous along axis 0."""
    q = np.asarray(q, float).copy()
    flip = np.cumprod(np.where(
        np.sum(q[1:] * q[:-1], axis=-1, keepdims=True) < 0, -1.0, 1.0), axis=0)
    q[1:] *= flip
    return q


def smooth_rotations(R, fps, sigma_ms=DEFAULT_SIGMA_MS):
    """(F, N, 3, 3) -> (F, N, 3, 3), Gaussian-smoothed along time."""
    R = np.asarray(R, float)
    sigma = _sigma_frames(sigma_ms, fps)
    F, N = R.shape[0], R.shape[1]
    if sigma <= 1e-6 or F < 3:
        return R.copy()

    q = _hemisphere_align(
        Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(F, N, 4))

    base = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    base /= np.linalg.norm(base, axis=-1, keepdims=True)

    # Tangent-space refinement about `base`.
    Rb = Rotation.from_quat(base.reshape(-1, 4))
    delta = (Rb.inv() * Rotation.from_quat(q.reshape(-1, 4))).as_rotvec()
    delta = gaussian_filter1d(delta.reshape(F, N, 3), sigma, axis=0,
                             mode="nearest")
    out = Rb * Rotation.from_rotvec(delta.reshape(-1, 3))
    return out.as_matrix().reshape(F, N, 3, 3)


def smooth_positions(P, fps, sigma_ms=DEFAULT_SIGMA_MS):
    """(F, ...) -> Gaussian-smoothed along time. Same width as the rotations."""
    sigma = _sigma_frames(sigma_ms, fps)
    P = np.asarray(P, float)
    if sigma <= 1e-6 or len(P) < 3:
        return P.copy()
    return gaussian_filter1d(P, sigma, axis=0, mode="nearest")


# ------------------------------------------------------------- dropped frames

def resample_dropped(npz, fps):
    """Restore frames the detector dropped, so the timeline is uniform.

    `extract.py` skips frames with no detection and records the surviving source
    indices in `frame`. Everything downstream then writes those frames out at a
    constant Frame Time, which silently COMPRESSES time across a gap: a clip that
    lost 10 frames mid-stride plays those 10 frames' worth of motion instantly,
    and the root velocity spikes. Any cadence or foot-skate number computed on
    such a file is wrong.

    Rotations are interpolated with slerp, everything else linearly. Returns a
    plain dict; `frame` becomes contiguous and `dropped` records what was filled.
    """
    idx = np.asarray(npz["frame"]).astype(int)
    out = {k: np.asarray(npz[k]) for k in (npz.files if hasattr(npz, "files")
                                           else npz)}
    if len(idx) < 2:
        out["dropped"] = np.zeros(0, int)
        return out
    full = np.arange(idx[0], idx[-1] + 1)
    missing = np.setdiff1d(full, idx)
    out["dropped"] = missing
    if len(missing) == 0:
        return out

    for key, val in list(out.items()):
        if key in ("frame", "dropped") or not isinstance(val, np.ndarray):
            continue
        if val.ndim == 0 or val.shape[0] != len(idx):
            continue
        if val.ndim >= 3 and val.shape[-2:] == (3, 3):
            shp = val.shape
            flat = val.reshape(len(idx), -1, 3, 3)
            filled = np.empty((len(full),) + flat.shape[1:])
            for n in range(flat.shape[1]):
                filled[:, n] = Slerp(idx, Rotation.from_matrix(flat[:, n]))(
                    full).as_matrix()
            out[key] = filled.reshape((len(full),) + shp[1:])
        else:
            out[key] = np.stack([
                np.interp(full, idx, val.reshape(len(idx), -1)[:, c])
                for c in range(val.reshape(len(idx), -1).shape[1])
            ], axis=1).reshape((len(full),) + val.shape[1:])
    out["frame"] = full
    return out


# ------------------------------------------------------------------- metrics

def _jitter(R):
    """Mean per-frame angular acceleration, degrees. Lower = smoother."""
    q = _hemisphere_align(
        Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(R.shape[:2] + (4,)))
    F, N = q.shape[0], q.shape[1]
    if F < 3:
        return 0.0
    a = Rotation.from_quat(q[:-1].reshape(-1, 4))
    b = Rotation.from_quat(q[1:].reshape(-1, 4))
    step = np.degrees(np.linalg.norm((a.inv() * b).as_rotvec(), axis=1))
    step = step.reshape(F - 1, N)
    return float(np.abs(np.diff(step, axis=0)).mean())


def report(raw, smoothed):
    """Jitter reduction vs fidelity cost. Both, always -- see module docstring."""
    j0, j1 = _jitter(raw), _jitter(smoothed)
    a = Rotation.from_matrix(raw.reshape(-1, 3, 3))
    b = Rotation.from_matrix(smoothed.reshape(-1, 3, 3))
    moved = np.degrees(np.linalg.norm((a.inv() * b).as_rotvec(), axis=1))
    return {
        "jitter_before": j0,
        "jitter_after": j1,
        "jitter_drop_pct": 100.0 * (j0 - j1) / j0 if j0 > 0 else 0.0,
        "fidelity_mean_deg": float(moved.mean()),
        "fidelity_max_deg": float(moved.max()),
    }


def describe(rep):
    return (f"  smoothing        jitter {rep['jitter_before']:.3f} -> "
            f"{rep['jitter_after']:.3f} deg ({rep['jitter_drop_pct']:+.0f}%), "
            f"moved {rep['fidelity_mean_deg']:.2f} deg mean / "
            f"{rep['fidelity_max_deg']:.2f} deg max")
