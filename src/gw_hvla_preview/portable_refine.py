"""Optional mouse grasp alignment using the frozen portable.py detector.

Only initial head XYZ and estimated table height are used at runtime.  The
18 coefficients are trained from place_mouse_pad clean demonstrations.  The
returned XY denotes a grasp anchor, so encode both the source demonstrations
and the query with this module, never with different encoders.

Run directly with a training NPZ path for a leave-one-demonstration-out
diagnostic.  It tests geometric consistency, not closed-loop success.
"""

from __future__ import annotations

import warnings
import numpy as np

from .portable import _C, _ax, _candidate, _pad


def _edge_pose(c, angle, h, points, yy, xx, shape, z):
    """Fit an ellipse to the real silhouette, ignoring image-cut edges."""
    height, width = shape
    interior = np.zeros(shape, bool)
    interior[yy, xx] = True
    keep = np.ones(len(xx), bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        keep &= interior[(yy + dy).clip(0, height - 1), (xx + dx).clip(0, width - 1)]
    p = points[~keep]
    if len(p) < 20:
        return c, angle
    uv = _C[:2] + (p[:, :2] - _C[:2]) * ((z + h * 0.5 - _C[2]) / (p[:, 2:] - _C[2]))
    mid = uv.mean(axis=0)
    r = np.sqrt(np.mean(np.sum((uv - mid) ** 2, axis=1)))
    if r < 0.005:
        return c, angle
    x, y = ((uv - mid) / r).T
    design = np.stack([x * x, 2 * x * y, y * y, x, y], axis=1)
    a, b, d, u, v = np.linalg.lstsq(design, np.ones(len(x)), rcond=None)[0]
    matrix = np.array([[a, b], [b, d]])
    if a <= 0 or np.linalg.det(matrix) < 1e-6:
        return c, angle
    center = mid - 0.5 * r * np.linalg.solve(matrix, np.array([u, v]))
    yaw = 0.5 * np.arctan2(-2 * b, d - a)
    if np.linalg.norm(center - c) < 0.015 and abs(_ax(yaw - angle)) < 0.35:
        return center, yaw
    return c, angle


def _vispad(xyz, valid, z, sign):
    """Locate a 1.5 mm target even on a quantized plane or at a frame edge."""
    d = xyz[..., 2] - z
    x, y = xyz[..., 0], xyz[..., 1]
    region = valid & (np.abs(x) < 0.325) & (y > -0.29) & (y < 0.1)
    # At the calibrated head pose, depth quantization varies by image row.
    # The other half of that table row gives its common height bias.
    ref = region & (sign * x < 0) & (np.abs(d) < 0.0013)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bias = np.nanmedian(np.where(ref, d, np.nan), axis=1)
    bias = np.where(np.isfinite(bias) & (ref.sum(axis=1) >= 10), bias, 0.0)
    dh = d - bias[:, None]
    m = region & (dh > 0.00052) & (dh < 0.00275) & (sign * x > 0.005) & (sign * x < 0.296)
    count = m.sum(axis=1)
    m &= ((count >= 6) & (count < 78))[:, None]
    if m.sum() < 80:
        return _pad(xyz, valid, z, sign)
    # Reuse the frozen rectangle voter, with only the row-normalized support.
    support = xyz.copy()
    support[..., 2] = z + 0.0015
    center, q = _pad(support, m, z, sign)
    if q <= 0:
        return _pad(xyz, valid, z, sign)
    support = m & (np.abs(x - center[0]) < 0.039) & (np.abs(y - center[1]) < 0.095)
    rows = np.flatnonzero(support.sum(axis=1) >= 9)
    if len(rows) < 20:
        return center, q
    rows = max(np.split(rows, np.flatnonzero(np.diff(rows) > 5) + 1), key=len)
    if len(rows) < 20:
        return center, q
    pos = np.array([np.median(y[t, support[t]]) for t in rows])
    step = np.median(-np.diff(pos) / np.diff(rows))
    # The near edge can disappear below the image. Only the far edge then
    # localizes the target; the center of the visible part is biased.
    if rows[-1] >= len(d) - 3 and pos[0] - pos[-1] < 0.127:
        yc = pos[0] + 0.5 * step - 0.065
    else:
        yc = 0.5 * (pos[0] + pos[-1])
    if 0.090 < pos[0] - pos[-1] < 0.140 and abs(yc - center[1]) < 0.035:
        center[1] = yc
    return center, q


def _raw(xyz, valid, rgb, z):
    obj = _candidate(xyz, valid, z, False)
    if obj is None:
        return np.zeros(7), 0.0
    score, c, yaw, _, _, h, p, yy, xx = obj
    H, W = valid.shape
    if xx.min() == 0 or xx.max() == W - 1 or yy.min() == 0 or yy.max() == H - 1:
        c, yaw = _edge_pose(c, yaw, h, p, yy, xx, valid.shape, z)
    target, quality = _vispad(xyz, valid, z, 1 if c[0] > 0 else -1)
    if quality <= 0:
        return np.zeros(7), h
    return np.array([*c, _ax(yaw), *target, 0.0, min(quality, score)]), h


def _feature(center, yaw):
    # The grasp axis is pi-periodic. Never use a raw angle as a linear feature.
    side = 1.0 if center[0] >= 0 else -1.0
    c, s = np.cos(2 * yaw), np.sin(2 * yaw)
    return np.array([1.0, side, c, s, side * c, side * s])


# Metres, metres, radians. Reproduce with _regression(*_learn(_rows(npz))).
_COEF = np.array(
    [
        [-0.0028207914, 0.0045089180, 0.0239181840],
        [0.0018200932, -0.0021875847, -0.0020287038],
        [-0.0002760012, -0.0025535976, -0.0047283119],
        [0.0028665741, 0.0003158514, -0.0444626395],
        [0.0002780776, -0.0004232891, -0.0456143942],
        [0.0005209796, -0.0013480166, -0.0064196787],
    ]
)


def _correct(raw, coef):
    out = raw.copy()
    if out[-1] > 0:
        out[:3] += _feature(raw[:2], raw[2]) @ coef
        out[2] = _ax(out[2])
    return out


def fitmouse(xyz, valid, rgb, z):
    """Grasp XY, axial yaw, pad XY, pad rotation offset, confidence."""
    return _correct(_raw(xyz, valid, rgb, z)[0], _COEF)


def mouse_size(xyz, valid, rgb, z):
    """Top height in metres, unchanged from the original detector."""
    obj = _candidate(xyz, valid, z, False)
    return 0.0 if obj is None else obj[5]


# Training-only calibration and diagnostics. No demonstration is loaded by
# the public inference functions.
def _regression(X, Y):
    return np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ Y)


def _label(s):
    from .kin import quat_to_matrix

    side = int(np.argmin(s[:, [7, 21]].min(axis=0)))
    arm = s[:, 14 * side : 14 * side + 14]
    i = np.flatnonzero(arm[:, 7] < 0.5)[0]
    r = quat_to_matrix(arm[i, 3:7])
    xy = arm[i, :2] + 0.12 * r[:2, 0]
    return np.array([*xy, np.arctan2(r[1, 2], r[0, 2])])


def _observe(rgb, depth, K, E):
    from .height import observations, table

    xyz, valid, color = observations(
        {
            "observation.images.head": [rgb],
            "observation.images.head_depth": [depth.astype(np.float32) * 0.001],
            "observation.camera_intrinsics.head": [K],
            "observation.camera_from_world.head": [E],
        }
    )
    z, _ = table(xyz, valid)
    return xyz, valid, color, z


def _rows(archive):
    rgb, depth, K, E = (archive[k] for k in ("rgb", "depth", "K", "E"))
    for i in range(len(rgb)):
        yield (_observe(rgb[i], depth[i], K[i], E[i]), _label(archive["s" + str(i)]), K[i], E[i])


def _learn(rows):
    X, Y = [], []
    for inputs, label, _, _ in rows:
        raw, _ = _raw(*inputs)
        if raw[-1] <= 0:
            raise ValueError("missing visual evidence for calibration")
        X.append(_feature(raw[:2], raw[2]))
        err = label - raw[:3]
        err[2] = _ax(err[2])
        Y.append(err)
    return np.array(X), np.array(Y)


def _shift(inputs, K, E, dz):
    """Move initial visible points only. Holes remain missing after splatting."""
    xyz, valid, rgb, z = inputs
    h, w = valid.shape
    p = xyz[valid].astype(np.float64)
    p[:, 2] += dz
    cam = p @ E[:3, :3].T + E[:3, 3]
    uvh = cam @ K.T
    col, row = np.floor(uvh[:, :2] / uvh[:, 2:]).astype(int).T
    good = (col >= 0) & (col < w) & (row >= 0) & (row < h) & (cam[:, 2] > 0)
    depth = np.full((h, w), np.inf)
    np.minimum.at(depth, (row[good], col[good]), cam[good, 2])
    depth[~np.isfinite(depth)] = 0
    return _observe(np.zeros_like(rgb), np.rint(1000 * depth), K, E)


def _rgb_edge(inputs, center):
    """Independent training-only check: largest central far-edge contrast."""
    xyz, valid, rgb, _ = inputs
    m = (
        valid
        & (abs(xyz[..., 0] - center[0]) < 0.022)
        & (abs(xyz[..., 1] - center[1] - 0.065) < 0.022)
    )
    grad = np.linalg.norm(np.diff(rgb.astype(float), axis=0), axis=2)
    area = m[:-1] & m[1:]
    rows = np.flatnonzero(area.sum(axis=1) > 10)
    if not len(rows):
        return np.nan
    j = max(rows, key=lambda t: np.median(grad[t, area[t]]))
    if np.median(grad[j, area[j]]) <= 8:
        return np.nan
    return np.median(0.5 * (xyz[j, area[j], 1] + xyz[j + 1, area[j], 1])) - 0.065


def audit(path):
    """Leave each trajectory out of the six-feature ridge fit in turn."""
    from .portable import fitmouse as original

    with np.load(path, allow_pickle=False) as data:
        rows = list(_rows(data))
    X, Y = _learn(rows)
    assert np.allclose(_regression(X, Y), _COEF, rtol=0.0, atol=1e-8)
    conditions = (0.0, -0.015, -0.030)
    metrics = {(mode, dz): [] for mode in ("base", "new") for dz in conditions}
    for i, (inputs, label, K, E) in enumerate(rows):
        keep = np.arange(len(rows)) != i
        coef = _regression(X[keep], Y[keep])
        x, valid, rgb, z = inputs
        changed = np.where((valid & (abs(x[..., 2] - z) < 0.003))[..., None], 255 - rgb, rgb)
        assert np.array_equal(fitmouse(x, valid, changed, z), fitmouse(*inputs))
        clean = {}
        for dz in conditions:
            view = _shift(inputs, K, E, dz) if dz else inputs
            base = original(*view)
            raw, height = _raw(*view)
            refined = _correct(raw, coef)
            if dz == 0.0:
                edge = _rgb_edge(inputs, base[3:5])
                height_class = np.digitize(height, [0.0275, 0.039])
            for mode, result in [("base", base), ("new", refined)]:
                if dz == 0.0:
                    clean[mode] = result
                d = result - clean[mode]
                metrics[mode, dz].append(
                    [
                        np.linalg.norm(result[:2] - label[:2]) * 1000,
                        np.rad2deg(abs(_ax(result[2] - label[2]))),
                        abs(result[4] - edge) * 1000,
                        np.linalg.norm(d[3:5]) * 1000,
                        np.linalg.norm(d[:2]) * 1000,
                        np.rad2deg(abs(_ax(d[2]))),
                        result[-1],
                        np.digitize(height, [0.0275, 0.039]) == height_class,
                    ]
                )
    print("N", len(rows), "RGB invariant. Median, P95, max in mm or deg.")
    print("Columns: TCP XY, TCP yaw, RGB pad Y, pad drift, XY drift, yaw drift")
    for key, rec in metrics.items():
        values = np.asarray(rec)
        print(
            key,
            "valid",
            int((values[:, 6] > 0).sum()),
            "stable size",
            int(values[:, 7].sum()),
            "RGB checks",
            int(np.isfinite(values[:, 2]).sum()),
        )
        print(np.nanpercentile(values[:, :6], [50, 95, 100], axis=0).round(3))


if __name__ == "__main__":
    import sys
    from pathlib import Path

    audit(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("place_mouse_pad.npz"))
