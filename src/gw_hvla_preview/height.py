"""Pure NumPy geometry for packed XPolicyLab RGB-D. Coordinates are metres."""

import numpy as np


def observations(batch, role="head"):
    """Return HxWx3 float32 world points, HxW valid bool and HxWx3 uint8 RGB."""
    rgb = np.asarray(batch["observation.images." + role][0])
    dep = np.asarray(batch["observation.images." + role + "_depth"][0], dtype=np.float32)
    if dep.ndim == 3 and dep.shape[-1] == 1:
        dep = dep[..., 0]
    K = np.asarray(batch["observation.camera_intrinsics." + role][0], dtype=np.float32)
    E = np.asarray(batch["observation.camera_from_world." + role][0], dtype=np.float32)
    if dep.ndim != 2 or rgb.shape != dep.shape + (3,) or rgb.dtype != np.uint8:
        raise ValueError("Expected aligned HxW metric depth and HxWx3 uint8 RGB")
    if (
        K.shape != (3, 3)
        or E.shape not in ((3, 4), (4, 4))
        or not np.isfinite(K).all()
        or not np.isfinite(E).all()
    ):
        raise ValueError("Invalid intrinsics or extrinsics")
    if K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Invalid focal length")
    h, w = dep.shape
    near, far = np.asarray(
        batch.get("observation.camera_depth_range." + role, [[0.10, 8.0]])[0], dtype=np.float32
    )
    valid = np.isfinite(dep) & (dep > 0) & (dep >= near) & (dep <= far)
    d = np.where(valid, dep, np.float32(0))
    yn = (np.arange(h, dtype=np.float32)[:, None] + np.float32(0.5) - K[1, 2]) / K[1, 1]
    xn = (np.arange(w, dtype=np.float32)[None, :] + np.float32(0.5) - K[0, 2] - K[0, 1] * yn) / K[
        0, 0
    ]
    cam = np.empty((h, w, 3), dtype=np.float32)
    cam[..., 0] = d * xn
    cam[..., 1] = d * yn
    cam[..., 2] = d
    # E maps column vectors from world to camera. Invert rigid pose on row vectors.
    xyz = (cam - E[:3, 3]) @ E[:3, :3]
    xyz[~valid] = 0
    return xyz, valid, rgb


def table(xyz, valid):
    """Estimate the dominant horizontal support; failure returns (nan,0).
    Quality is a support score in [0,1], not a calibrated posterior.
    """
    z = np.asarray(xyz)[::2, ::2, 2]
    good = np.asarray(valid, dtype=bool)[::2, ::2] & np.isfinite(z)
    v = z[good]
    if v.size < max(24, 0.15 * z.size):
        return float("nan"), 0.0
    low = float(v.min())
    high = float(v.max())
    if not np.isfinite(high - low) or high - low > 100.0:
        return float("nan"), 0.0
    step = 0.002
    bins = np.rint((v - low) / step).astype(np.int32)
    counts = np.bincount(bins)
    init = low + step * int(np.argmax(counts))
    cand = v[np.abs(v - init) <= 0.002]
    if cand.size < max(20, 0.075 * z.size):
        return float("nan"), 0.0
    med = np.median(cand)
    sel = good & (np.abs(z - med) <= 0.0013)
    if sel.sum() < max(20, 0.075 * z.size):
        return float("nan"), 0.0
    med = np.median(z[sel])
    residual = np.abs(z - med)
    sel = good & (residual <= 0.0013)
    area = sel.mean()
    span_x = sel.any(axis=0).mean()
    span_y = sel.any(axis=1).mean()
    if area < 0.075 or span_x < 0.45 or span_y < 0.18:
        return float("nan"), 0.0
    mad = np.median(residual[sel])
    quality = (
        min(1.0, area / 0.30)
        * min(1.0, span_x / 0.8)
        * min(1.0, span_y / 0.5)
        * min(1.0, 0.0006 / max(float(mad), 1.0e-9))
    )
    return float(med), float(quality)


def masks(xyz, valid, z, rgb=None):
    """Return disjoint boolean masks for support, foreground and ambiguous pixels.
    The elevated set includes arms and distractors. Preserve ambiguous points.
    """
    valid = np.asarray(valid, dtype=bool) & np.isfinite(xyz[..., 2])
    if not np.isfinite(z):
        return np.zeros_like(valid), np.zeros_like(valid), valid.copy()
    dz = xyz[..., 2] - z
    support = valid & (np.abs(dz) <= 0.0007)
    fg = valid & (dz > 0.002)
    if rgb is not None:
        im = np.asarray(rgb, dtype=np.int16)
        edge = np.zeros_like(valid)
        for axis in (0, 1):
            delta = np.max(np.abs(np.diff(im, axis=axis)), axis=-1) >= 24
            if axis == 0:
                edge[:-1] |= delta
                edge[1:] |= delta
            else:
                edge[:, :-1] |= delta
                edge[:, 1:] |= delta
        support &= ~edge
    return support, fg, valid & ~(support | fg)
