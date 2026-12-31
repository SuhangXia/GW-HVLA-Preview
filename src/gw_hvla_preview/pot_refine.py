"""Single-frame, training-geometry pot estimator with ambiguity rejection.

Drop-in replacement for pot.fitpot. Retains successful original fits verbatim.
No simulator state, evaluation identifiers, labels or previous views are used.
"""

import numpy as np
from .pot import fitpot as original, _seed_center


def _validate(xyz, valid, z, result):
    """Require an annular rim, a transverse top bar, and evidence on both sides."""
    cx, cy, yaw, _, strength = result
    if strength < 0.34:
        return 0.0
    X, Y, Z = np.moveaxis(xyz, -1, 0)
    dz = Z - z
    m = valid & (np.abs(X - cx) < 0.13) & (np.abs(Y - cy) < 0.13) & (dz > 0.060) & (dz < 0.105)
    c, s = np.cos(yaw), np.sin(yaw)
    xy = (xyz[m, :2] - [cx, cy]) @ np.array([[c, -s], [s, c]])
    u, v = xy.T
    h = dz[m]
    rad = np.hypot(u, v)
    rim = (np.abs(rad - 0.0713) < 0.0035) & (h > 0.074) & (h < 0.077)
    sectors = len(np.unique(np.floor(np.arctan2(v[rim], u[rim]) * (8 / np.pi))))
    bar = (np.abs(u) < 0.035) & (np.abs(v) < 0.006) & (h > 0.095) & (h < 0.102)
    ends = (np.abs(np.abs(u) - 0.105) < 0.008) & (np.abs(v) < 0.035) & (h > 0.068) & (h < 0.083)
    n = min(np.sum(ends & (u < 0)), np.sum(ends & (u > 0)))
    if sectors < 9 or bar.sum() < 30 or n < 10:
        return 0.0
    return float(min(strength, sectors / 13.0, n / 40.0, bar.sum() / 65.0))


def recover(xyz, valid, rgb, z):
    """Propose disjoint lid peaks instead of assuming the densest is correct."""
    bad = np.zeros(5, dtype=np.float64)
    if not np.isfinite(z):
        return bad
    X, Y, Z = np.moveaxis(xyz, -1, 0)
    H = Z - z
    zone = valid & (np.abs(X) < 0.25) & (np.abs(Y) < 0.25) & (H > 0.060) & (H < 0.105)
    remaining = zone & (H > 0.0715) & (H < 0.0745)
    proposals = []
    for _ in range(8):
        if remaining.sum() < 300:
            break
        cx, cy = _seed_center(xyz[remaining, :2])
        dist2 = (X - cx) ** 2 + (Y - cy) ** 2
        remaining &= dist2 > 0.10**2
        # Repeating the original fitter on the local support keeps its exact
        # metric frame. The bilateral handles and bar must verify the proposal.
        local = zone & (dist2 < 0.14**2)
        candidate = original(xyz, local, rgb, z)
        q = _validate(xyz, valid, z, candidate)
        if q < 0.42:
            continue
        candidate[-1] = q
        if not any(np.linalg.norm(g[:2] - candidate[:2]) < 0.018 for g in proposals):
            proposals.append(candidate)
    if not proposals:
        return bad
    proposals.sort(key=lambda a: -a[-1])
    if len(proposals) > 1 and proposals[0][-1] - proposals[1][-1] < 0.15:
        return bad
    return proposals[0]


def fitpot(xyz, valid, rgb, z):
    out = original(xyz, valid, rgb, z)
    if out[-1] >= 0.34:
        return out
    new = recover(xyz, valid, rgb, z)
    return new if new[-1] > out[-1] else out
