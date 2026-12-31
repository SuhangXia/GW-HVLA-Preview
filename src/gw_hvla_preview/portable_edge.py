"""Mouse/pad anchors from visible depth, including partial silhouettes.

Drop-in extension of portable_refine. All geometry and calibration come from
the initial head observation and the existing clean-demo fit. No trial state.
"""

from __future__ import annotations

import numpy as np

from .portable import _C, _ax, _candidate
from .portable_refine import _COEF, _correct, _vispad, mouse_size
from .portable_refine import _edge_pose as _image_edge_pose


def _edge_pose(center, yaw, h, pts, yy, xx, valid, z):
    """Fit to real object/background transitions only, ignoring missing rays."""
    H, W = valid.shape
    clipped = xx.min() == 0 or xx.max() == W - 1 or yy.min() == 0 or yy.max() == H - 1
    occupied = np.zeros(valid.shape, dtype=bool)
    occupied[yy, xx] = True
    # A depth hole on the back of a raised object is common after reprojection.
    # Trigger the extra fit only where valid image support itself runs out.
    left = np.argmax(valid, axis=1)
    right = W - 1 - np.argmax(valid[:, ::-1], axis=1)
    top = np.argmax(valid, axis=0)
    bottom = H - 1 - np.argmax(valid[::-1], axis=0)
    rim = np.zeros(xx.shape, dtype=bool)
    contour = np.zeros(xx.shape, dtype=bool)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        # Clamp instead of introducing a false edge at the detector border.
        row = (yy + dy).clip(0, H - 1)
        col = (xx + dx).clip(0, W - 1)
        seen = valid[row, col].astype(bool, copy=False)
        rim |= (col < left[row]) | (col > right[row]) | (row < top[col]) | (row > bottom[col])
        contour |= seen & ~occupied[row, col]
    if np.count_nonzero(rim) < 5:
        if clipped:
            return _image_edge_pose(center, yaw, h, pts, yy, xx, valid.shape, z)
        return center, yaw
    if np.count_nonzero(contour) < 20:
        return center, yaw

    # Same height plane and conic parameterization as portable_refine.
    p = pts[contour]
    uv = _C[:2] + (p[:, :2] - _C[:2]) * ((z + 0.5 * h - _C[2]) / (p[:, 2:] - _C[2]))
    mid = uv.mean(axis=0)
    scale = np.sqrt(np.mean(np.sum((uv - mid) ** 2, axis=1)))
    if scale < 0.005 or not np.isfinite(scale):
        return center, yaw
    x, y = ((uv - mid) / scale).T
    design = np.stack([x * x, 2 * x * y, y * y, x, y], axis=1)
    params, _, rank, _ = np.linalg.lstsq(design, np.ones(len(x)), rcond=None)
    a, b, d, u, v = params
    M = np.array([[a, b], [b, d]])
    if rank < 5 or a <= 0 or np.linalg.det(M) < 1e-6:
        return center, yaw
    c = mid - 0.5 * scale * np.linalg.solve(M, np.array([u, v]))
    theta = 0.5 * np.arctan2(-2 * b, d - a)
    if np.linalg.norm(c - center) < 0.015 and abs(_ax(theta - yaw)) < 0.35:
        return c, theta
    return center, yaw


def _edge_pad(xyz, valid, z, center):
    """Infer a cropped pad's center from its visible inner edge and 70 mm width."""
    if abs(center[0]) < 0.205:
        return center
    sign = 1 if center[0] > 0 else -1
    x = sign * xyz[..., 0]
    y = xyz[..., 1]
    d = xyz[..., 2] - z
    # Pad quantization is row-dependent. Estimate the table plane in the
    # opposite half of the same row and reject unsupported rows.
    ref = valid & (x < 0) & (x > -0.325) & (np.abs(d) < 0.0013)
    roi = valid & (np.abs(y - center[1]) < 0.060) & (np.abs(x - sign * center[0]) < 0.039)
    rows = np.flatnonzero((ref.sum(axis=1) >= 10) & (roi.sum(axis=1) >= 10))
    if len(rows) < 15:
        return center
    edges = []
    for row in rows:
        dh = d[row] - np.median(d[row, ref[row]])
        in_pad = roi[row] & (dh > 0.00052) & (dh < 0.00275)
        xx = np.sort(x[row, in_pad])
        if len(xx) < 10:
            continue
        step = np.median(np.diff(xx))
        if 0 < step < 0.004:
            edges.append(xx[0] - 0.5 * step)
    if len(edges) < 15:
        return center
    edge = np.median(edges)
    estimate = sign * (edge + 0.035)
    if (
        np.median(np.abs(np.asarray(edges) - edge)) < 0.002
        and 0.002 < abs(estimate - center[0]) < 0.018
    ):
        return np.array([estimate, center[1]])
    return center


def _raw(xyz, valid, rgb, z):
    obj = _candidate(xyz, valid, z, False)
    if obj is None:
        return np.zeros(7), 0.0
    score, c, yaw, _, _, h, pts, yy, xx = obj
    c, yaw = _edge_pose(c, yaw, h, pts, yy, xx, valid, z)
    target, quality = _vispad(xyz, valid, z, 1 if c[0] > 0 else -1)
    if quality <= 0:
        return np.zeros(7), h
    target = _edge_pad(xyz, valid, z, target)
    return np.array([*c, _ax(yaw), *target, 0.0, min(quality, score)]), h


def fitmouse_and_size(xyz, valid, rgb, z):
    """Return (descriptor, object height in metres) in a single pass."""
    raw, h = _raw(xyz, valid, rgb, z)
    return _correct(raw, _COEF), h


def fitmouse(xyz, valid, rgb, z):
    """Grasp XY, pi-periodic yaw, pad XY, pad yaw offset, confidence."""
    return fitmouse_and_size(xyz, valid, rgb, z)[0]
