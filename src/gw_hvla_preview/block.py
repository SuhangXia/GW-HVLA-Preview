"""Head-view RGB-D fit for a red upright cuboid and low blue target.

The length scales, pose ranges and color cues are static priors from the training
demos. The dominant vertical face remains observable if the top is off-screen.
Only NumPy is required. All metric coordinates in metres, angles in radians.
"""

import numpy as np


def _modes(xy, width, weights, step=0.002, npeak=3):
    """Candidate centres from a metric box kernel; handles disconnected pixels."""
    lower = xy.min(axis=0) - 0.005
    ij = np.floor((xy - lower) / step).astype(np.int32)
    size = ij.max(axis=0) + 1
    count = np.bincount(ij[:, 0] * size[1] + ij[:, 1], weights, minlength=int(size.prod())).reshape(
        size
    )
    r = int(round(0.5 * width / step))
    sums = np.pad(count, ((r + 1, r), (r + 1, r))).cumsum(0).cumsum(1)
    k = 2 * r + 1
    score = sums[k:, k:] + sums[:-k, :-k] - sums[k:, :-k] - sums[:-k, k:]
    for _ in range(npeak):
        index = np.unravel_index(score.argmax(), score.shape)
        if score[index] < 1:
            break
        yield (np.asarray(index) + 0.5) * step + lower
        a, b = index
        score[max(0, a - r) : a + r + 1, max(0, b - r) : b + r + 1] = 0.0


def _target(P, c):
    if len(P) < 25:
        return np.zeros(2), 0.0, 0.0
    xy = P[:, :2]
    blue = np.clip((c[:, 2] - c[:, :2].max(1)) / 50.0, 0.0, 1.0)
    # Exhaustive square support, robust to dim lights and background textures.
    w = (0.17 + 0.83 * blue) * np.clip(1.2 - np.abs(P[:, 2] - 0.006) / 0.002, 0.05, 1.0)
    best = 0.0
    ret = (np.zeros(2), 0.0, 0.0)
    for center in _modes(xy, 0.100, w):
        mask = (np.abs(xy - center) <= 0.053).all(1)
        if mask.sum() < 25:
            continue
        color = blue[mask].mean()
        if color > 0.5:
            mask &= blue > 0.08
        sub = xy[mask]
        # The square is almost axis aligned. Correct for any modest in-plane rotation.
        bounds = np.percentile(sub, [0.5, 99.5], axis=0)
        C = bounds.mean(0)
        t = sub - C
        a = -np.mean((t[:, 0] + 1j * t[:, 1]) ** 4)
        yaw = float(np.angle(a) * 0.25)
        if abs(yaw) < 0.055:
            yaw = 0.0
        if abs(yaw) > 0.14:
            yaw = 0.0
        sides = np.ptp(bounds, axis=0)
        # Compact blue or elevated support of the correct diameter is preferred.
        span = float(np.clip((0.10 - np.max(np.abs(sides - 0.099))) / 0.10, 0, 1))
        quality = min(1.0, len(sub) / 1000.0) * span * (0.55 + 0.45 * color)
        if quality > best:
            best = quality
            ret = (C, yaw, float(quality))
    return ret


def _face(P, c):
    if len(P) < 55:
        return np.zeros(2), 0.0, 0.0
    x, y, h = P.T
    red = np.clip((c[:, 0] - c[:, 1:].max(1)) / 45.0, 0.0, 1.0)
    # Hough voting along vertical plane tangents. Bodies, unlike clutter,
    # extend through a substantial part of the visible height range.
    w = (0.06 + 0.94 * red) * np.clip(0.75 + 4.0 * h, 0.0, 1.3)
    angles = np.linspace(0.0, np.pi / 4, 39)
    binsz = 0.001
    us, vs = np.cos(angles), np.sin(angles)
    votes = np.zeros((len(angles), 1100))
    for j, (cs, sn) in enumerate(zip(us, vs)):
        key = np.rint((-x * sn + y * cs) / binsz).astype(np.int32) + 300
        votes[j] = np.bincount(key, w, minlength=votes.shape[1])
    votes[:, 1:-1] = votes[:, 1:-1] + 0.6 * (votes[:, :-2] + votes[:, 2:])
    # Iterate over distinct supported planes.
    best = 0.0
    ret = (np.zeros(2), 0.0, 0.0)
    for _ in range(5):
        j, b = np.unravel_index(votes.argmax(), votes.shape)
        if votes[j, b] < 6:
            break
        theta = angles[j]
        offset = (b - 300) * binsz
        # Suppress other votes for the same plane at the workspace midpoint.
        xi = -0.16
        yi = (offset + xi * vs[j]) / us[j]
        db = np.abs((yi * us - xi * vs)[:, None] - binsz * (np.arange(votes.shape[1]) - 300))
        votes[(np.abs(angles[:, None] - theta) < 0.12) & (db < 0.012)] = 0.0
        u = x * us[j] + y * vs[j]
        v = -x * vs[j] + y * us[j]
        keep = np.abs(v - offset) < 0.002
        if keep.sum() < 45:
            continue
        key = np.rint(u[keep] * 1000).astype(np.int32) + 550
        count = np.bincount(key, w[keep], minlength=1150)
        support = np.convolve(count, np.ones(61), "same")
        t0 = (int(support.argmax()) - 550) * 0.001
        for tol in (0.002, 0.0012, 0.00085):
            cs, sn = np.cos(theta), np.sin(theta)
            u = x * cs + y * sn
            v = -x * sn + y * cs
            sel = (np.abs(v - offset) < tol) & (np.abs(u - t0) < 0.032)
            if sel.sum() < 45:
                break
            xx, yy = x[sel], y[sel]
            wt = w[sel]
            m = wt.sum()
            x0, y0 = wt @ xx / m, wt @ yy / m
            xx = xx - x0
            yy = yy - y0
            theta = 0.5 * np.arctan2(2 * (wt @ (xx * yy)), wt @ (xx * xx - yy * yy))
            if abs(theta - angles[j]) > 0.075:
                break
            cs, sn = np.cos(theta), np.sin(theta)
            offset = -x0 * sn + y0 * cs
            lo, hi = np.percentile((x[sel] * cs + y[sel] * sn), [0.25, 99.75])
            t0 = 0.5 * (lo + hi)
        if sel.sum() < 45 or abs(theta - angles[j]) > 0.075:
            continue
        u = x * cs + y * sn
        v = -x * sn + y * cs
        sel = (np.abs(v - offset) < 0.001) & (np.abs(u - t0) < 0.031)
        if sel.sum() < 45:
            continue
        # Use the orthogonal side, if present, to recover the exact corner.
        side = (
            (v > offset + 0.002) & (v < offset + 0.059) & (np.abs(np.abs(u - t0) - 0.030) < 0.002)
        )
        if side.sum() > 35:
            side_u = u[side]
            shift = np.median(side_u - np.sign(side_u - t0) * 0.030)
            if abs(shift - t0) < 0.0016:
                t0 = shift
        vv = offset + 0.030
        center = np.array([cs * t0 - sn * vv, sn * t0 + cs * vv])
        span = np.percentile(h[sel], 99) - np.percentile(h[sel], 1)
        coverage = min(1.0, (hi - lo) / 0.057) * min(1.0, span / 0.097)
        quality = coverage * min(1.0, sel.sum() / 1100.0) * (0.6 + 0.4 * red[sel].mean())
        if quality > best:
            best = quality
            ret = (center, float(theta), float(quality))
        if best > 0.93:
            break
    return ret


def fitblock(xyz, valid, rgb, z):
    """Return [block_x, block_y, yaw, pad_x, pad_y, pad_yaw, confidence].
    Use the first uncluttered-by-gripper image of an episode. A low confidence
    indicates missing support and should trigger a learned fallback policy.
    """
    p = np.asarray(xyz)
    h = p[..., 2] - float(z)
    x = p[..., 0]
    y = p[..., 1]
    m = np.asarray(valid, dtype=bool) & np.isfinite(p).all(-1)
    bm = m & (x > -0.33) & (x < 0.018) & (y > -0.082) & (y < 0.33) & (h > 0.017) & (h < 0.194)
    tm = m & (x > 0.02) & (x < 0.33) & (y > 0.065) & (y < 0.29) & (h > 0.003) & (h < 0.009)
    color = np.asarray(rgb)
    b, angle, q = _face(np.stack([x[bm], y[bm], h[bm]], 1), color[bm].astype(np.float64))
    t, tangle, r = _target(np.stack([x[tm], y[tm], h[tm]], 1), color[tm].astype(np.float64))
    return np.array([*b, angle, *t, tangle, min(q, r)], dtype=np.float64)
