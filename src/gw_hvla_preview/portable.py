"""RGB-D initial-pose estimates for horizontal bottles and mouse/pad placement.

Accept the observed head camera's reconstructed metric XYZ at pixel centers,
validity, RGB and estimated table height. Uses no environment state, object
IDs, camera masks, decisions from previous trials or demonstration metadata.
"""

from __future__ import annotations
import numpy as np

_PI = np.pi
_C = np.array([-0.032, -0.45, 1.35])  # public Aloha-AgileX head calibration


def _ax(a):
    return (a + _PI / 2.0) % _PI - _PI / 2.0


def _components(mask, nmin=45):
    # Run-length components in a binary image; no OpenCV required.
    ys, xs = np.nonzero(np.diff(np.pad(mask.astype("int8"), ((0, 0), (1, 1))), axis=1))
    spans = {}
    parents = []
    all_runs = []

    def root(k):
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    for y, a, b in zip(ys[::2].tolist(), xs[::2].tolist(), xs[1::2].tolist()):
        i = len(parents)
        parents.append(i)
        for lo, hi, j in spans.get(y - 1, ()):
            if hi < a:
                continue
            if lo > b:
                break
            parents[root(i)] = root(j)
        spans.setdefault(y, []).append((a, b, i))
        all_runs.append((y, a, b))
    groups = {}
    for i, run in enumerate(all_runs):
        groups.setdefault(root(i), []).append(run)
    for runs in groups.values():
        if sum(b - a for _, a, b in runs) < nmin:
            continue
        ys = np.repeat([y for y, _, _ in runs], [b - a for _, a, b in runs])
        xs = np.concatenate([np.arange(a, b) for _, a, b in runs])
        yield ys, xs


def _shape(points, z):
    p = np.asarray(points, dtype=np.float64)
    h = np.percentile(p[:, 2] - z, 98.5)
    # A visible-surface centroid is biased toward the camera. Reproject the
    # silhouette to the median height plane, then find its principal axes.
    uv = _C[:2] + (p[:, :2] - _C[:2]) * ((z + h * 0.50 - _C[2]) / (p[:, 2:] - _C[2]))
    mid = np.mean(uv, axis=0)
    xy = uv - mid
    mat = xy.T @ xy
    a = 0.5 * np.arctan2(2 * mat[0, 1], mat[0, 0] - mat[1, 1])
    c, s = np.cos(a), np.sin(a)
    rot = np.array([[c, -s], [s, c]])
    q = xy @ rot
    lo, hi = np.percentile(q, [0.4, 99.6], axis=0)
    center = mid + ((lo + hi) * 0.5) @ rot.T
    return center, a, hi - lo, h


def _candidate(xyz, valid, z, bottle):
    if not np.isfinite(z):
        return None
    dz = xyz[..., 2] - z
    m = valid & (dz > 0.003) & (dz < 0.135) & (np.abs(xyz[..., 0]) < 0.35)
    m &= (xyz[..., 1] > -0.32) & (xyz[..., 1] < 0.115)
    best = None
    for yy, xx in _components(m, 100):
        points = xyz[yy, xx]
        center, yaw, (length, width), h = _shape(points, z)
        x, y = center
        if bottle:
            if not (0.13 < length < 0.34 and 0.033 < width < 0.130 and 0.021 < h < 0.117):
                continue
            shape = min(1.0, float(len(xx)) / 2200.0)
            # Soft fit to both groups present in the training demonstrations.
            geom = min(
                ((length - L) / 0.016) ** 2 + ((h - H) / 0.006) ** 2
                for L, H in ((0.245, 0.0652), (0.254, 0.0681))
            )
            shape *= np.exp(-0.5 * (geom + ((width - 0.073) / 0.015) ** 2))
            if abs(x) > 0.075 or not (-0.20 < y < 0.005) or abs(yaw) > 0.53:
                shape *= 0.08
        else:
            if not (0.033 < length < 0.167 and 0.018 < width < 0.110 and 0.012 < h < 0.081):
                continue
            shape = min(1.0, float(len(xx)) / 520.0)
            geom = min(
                ((length - L) / 0.018) ** 2 + ((width - W) / 0.016) ** 2 + ((h - H) / 0.007) ** 2
                for L, W, H in (
                    (0.084, 0.046, 0.0253),
                    (0.074, 0.046, 0.0304),
                    (0.128, 0.079, 0.0489),
                )
            )
            shape *= np.exp(-0.5 * geom)
            # All three training mice have a rounded top, unlike tall blocks.
            if np.mean(points[:, 2] - z > 0.91 * h) > 0.77:
                shape *= 0.18
            if abs(x) < 0.035 or abs(x) > 0.275 or y < -0.218 or y > 0.02:
                shape *= 0.08
        if best is None or shape > best[0]:
            best = (shape, center, yaw, length, width, h, points, yy, xx)
    return best


def _pad(xyz, valid, z, side):
    """Fit a 70 x 130 mm support plane at +1.5 mm. Keep its colour intact."""
    h = xyz[..., 2] - z
    m = valid & (h > 0.00074) & (h < 0.00232)
    x, y = xyz[..., 0], xyz[..., 1]
    m &= (side * x > 0.005) & (side * x < 0.296) & (y > -0.282) & (y < 0.081)
    # An integral image of the height evidence avoids trusting colour alone,
    # since the mat is sometimes gray or black on a dark, textured table.
    xx, yy = x[m], y[m]
    if xx.size < 90:
        return np.zeros(2), 0.0
    pitch = 0.001
    ix = np.floor((side * xx) / pitch).astype(int)
    iy = np.floor((yy + 0.3) / pitch).astype(int)
    hist = np.bincount(iy * 302 + ix, minlength=400 * 302).reshape(400, 302)
    ii = np.pad(hist, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    votes = ii[130:, 70:] - ii[130:, :-70] - ii[:-130, 70:] + ii[:-130, :-70]
    # Projected target fits the camera for most of its workspace. Select the
    # midpoint of the near-optimal plateau to avoid quantization tie bias.
    base = votes[28:244, 10:221]
    peak = np.max(base)
    if peak < 80:
        return np.zeros(2), 0.0
    rows, cols = np.nonzero(base >= 0.994 * peak)
    center = np.array(
        [side * (10 + 35 + np.median(cols)) * pitch, (28 + 65 + np.median(rows)) * pitch - 0.3]
    )
    keep = (np.abs(xx - center[0]) < 0.036) & (np.abs(yy - center[1]) < 0.066)
    if np.count_nonzero(keep) < 80:
        return center, 0.0
    bounds = np.percentile(np.stack((xx[keep], yy[keep]), axis=1), [0.8, 99.2], axis=0)
    size = bounds[1] - bounds[0]
    conf = min(1.0, peak / 1150.0) * min(1.0, size[0] / 0.061) * min(1.0, size[1] / 0.115)
    return center, float(conf)


def _bottle(xyz, valid, rgb, z):
    a = _candidate(xyz, valid, z, True)
    if a is None:
        return np.zeros(5), -1
    score, center, yaw, length, width, h, points, yy, xx = a
    ca, sa = np.cos(yaw), np.sin(yaw)
    rot = np.array([[ca, -sa], [sa, ca]])
    uv = _C[:2] + (points[:, :2] - _C[:2]) * ((z + h * 0.5 - _C[2]) / (points[:, 2:] - _C[2]))
    proj = (uv - center) @ rot
    lo = proj[:, 0] < -0.345 * length
    hi = proj[:, 0] > 0.345 * length
    if min(lo.sum(), hi.sum()) < 8:
        return np.zeros(5), -1
    taper = np.percentile(points[lo, 2], 88) - np.percentile(points[hi, 2], 88)
    width_diff = np.ptp(proj[lo, 1]) - np.ptp(proj[hi, 1])
    # A bottle is lower and narrower on the cap side. The arm grasps from
    # the opposite side. The projected centroid alone can cross the midline.
    side = int(taper + 0.30 * width_diff < 0)
    grip = center.copy()
    # Approximate offsets of clean-demo grasp centers from the apparent
    # silhouette, expressed in the camera-facing projected axis basis.
    if side == 0:
        shift = np.array([-0.0050 - 0.002 * yaw, 0.0060 + 0.006 * yaw])
        adjust = 0.017 - 0.016 * yaw
    else:
        shift = np.array([-0.0051 - 0.008 * yaw, -0.0068 + 0.003 * yaw])
        adjust = 0.005 - 0.021 * yaw
    grip += rot @ shift
    conf = score * min(1.0, abs(taper + 0.30 * width_diff) / 0.015)
    return np.array([*grip, _ax(yaw + adjust), length, conf]), side


def fitbottle(xyz, valid, rgb, z):
    """Return [grasp_x, grasp_y, long_axis_yaw, length, confidence]."""
    return _bottle(xyz, valid, rgb, z)[0]


def bottle_side(xyz, valid, rgb, z):
    """Left = 0, right = 1. No acceptable component = -1."""
    return _bottle(xyz, valid, rgb, z)[1]


def _mouse(xyz, valid, rgb, z):
    a = _candidate(xyz, valid, z, False)
    if a is None:
        return np.zeros(7), 0.0
    score, center, yaw, length, width, h, points, yy, xx = a
    sign = -1 if center[0] < 0.0 else 1
    target, quality = _pad(xyz, valid, z, sign)
    if quality <= 0:
        return np.zeros(7), h
    conf = min(score, quality)
    return np.array([*center, _ax(yaw), *target, 0.0, conf]), h


def fitmouse(xyz, valid, rgb, z):
    """Return [x, y, long_axis_yaw, pad_x, pad_y, pad_yaw_offset, confidence]."""
    return _mouse(xyz, valid, rgb, z)[0]


def mouse_size(xyz, valid, rgb, z):
    """Estimated top height in metres, for choosing a similar demonstration."""
    return _mouse(xyz, valid, rgb, z)[1]
