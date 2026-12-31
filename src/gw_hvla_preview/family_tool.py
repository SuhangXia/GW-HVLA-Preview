"""Visual contact frames and motion transfer for the tabletop tool tasks.

All inference reads the initial calibrated observation only. A descriptor
stores source and destination contact frames, the observed table height,
the active arm, and a few size/shape cues to match a clean demonstration.
"""

from __future__ import annotations
import numpy as np
from .geo import components
from .prims import phase, event

TASKS = [
    "click_alarmclock",
    "move_pillbottle_pad",
    "move_stapler_pad",
    "press_stapler",
    "turn_switch",
    "stamp_seal",
    "rotate_qrcode",
    "move_playingcard_away",
    "place_phone_stand",
    "place_fan",
    "place_empty_cup",
]
_C = np.array([-0.032, -0.45, 1.35])
_PI = np.pi


def _wrap(a, period=_PI):
    return (a + 0.5 * period) % period - 0.5 * period


def _rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _bounds(p, q=0.01):
    lo, hi = np.quantile(p, (q, 1 - q), axis=0)
    return 0.5 * (lo + hi), hi - lo


def _principal(p):
    q = p - p.mean(axis=0)
    c = q.T @ q
    return 0.5 * np.arctan2(2 * c[0, 1], c[0, 0] - c[1, 1])


def _shape(p, z):
    h = np.quantile(p[:, 2], 0.986) - z
    uv = _C[:2] + (p[:, :2] - _C[:2]) * ((z + 0.5 * h - _C[2]) / (p[:, 2:] - _C[2]))
    theta = _principal(uv)
    rot = _rotation(theta)
    c, dims = _bounds(uv @ rot, 0.005)
    return c @ rot.T, theta, dims, h


# Expected footprint and height bands. These are broad gates to reject
# background clutter; local contacts below use measured metric coordinates.
_CLOCK, _PILL, _MOVE, _PRESS, _SWITCH, _STAMP, _QR, _CARD, _PHONE, _FAN, _CUP = TASKS
_TAP = {_CLOCK, _PRESS, _SWITCH}
_TILE = {
    _PILL: (0.080, 0.080, -0.2, 0.1),
    _MOVE: (0.110, 0.060, -0.2, 0.0),
    _STAMP: (0.070, 0.070, -0.05, 0.1),
    _FAN: (0.100, 0.100, -0.15, -0.05),
}
_BANDS = {
    _CLOCK: (0.105, 0.355, -0.275, 0.07, 0.086, 0.205),
    _PILL: (0.090, 0.270, -0.16, 0.17, 0.125, 0.185),
    _MOVE: (0.050, 0.190, -0.22, 0.02, 0.012, 0.115),
    _PRESS: (0.050, 0.190, -0.12, 0.07, 0.012, 0.115),
    _SWITCH: (0.105, 0.265, -0.055, 0.17, 0.095, 0.206),
    _STAMP: (0.052, 0.159, -0.085, 0.085, 0.058, 0.112),
    _QR: (0.040, 0.240, -0.23, 0.04, 0.060, 0.255),
    _CARD: (0.050, 0.145, -0.22, 0.07, 0.004, 0.079),
    _PHONE: (0.085, 0.205, -0.225, 0.018, 0.004, 0.036),
    _FAN: (0.065, 0.240, -0.19, -0.01, 0.080, 0.290),
    _CUP: (0.025, 0.220, -0.25, 0.09, 0.046, 0.109),
}


def _tiles(task, xyz, valid, rgb, z, side):
    """Fit a thin rectangular plane from row-relative, quantized depth."""
    import warnings

    w, h, ymin, ymax = _TILE[task]
    x, y, d = xyz[..., 0], xyz[..., 1], xyz[..., 2] - z
    region = valid & (np.abs(x) < 0.338) & (y > -0.286) & (y < 0.176)
    table = region & (np.abs(d) < 0.0011)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bias = np.nanmedian(np.where(table, d, np.nan), axis=1)
    delta = d - np.nan_to_num(bias)[:, None]
    pos = region & (delta > 0.00043) & (delta < (0.00385 if task == _FAN else 0.0028))
    if side:
        pos &= x * side > -0.018
    if np.count_nonzero(pos) < 55:
        raise ValueError("no target height evidence")
    # Each cell is a millimetre. A rectangular integral image marginalizes
    # missing depth rows without assuming the mat has a particular color.
    xp = np.floor(1000 * x[pos]).astype(int) + 350
    yp = np.floor(1000 * y[pos]).astype(int) + 300
    hist = np.bincount(700 * yp + xp, minlength=500 * 700).reshape(500, 700)
    ii = np.zeros((501, 701), dtype=np.int32)
    ii[1:, 1:] = hist.cumsum(0).cumsum(1)
    a, b = round(1000 * w), round(1000 * h)
    yy = np.arange(round(ymin * 1000) - 9, round(ymax * 1000) + 10)
    xx = np.arange(137 if task == _FAN else 38, 265)
    xx = side * xx if side else np.r_[-xx[::-1], xx]
    u = 350 + xx - a // 2
    v = 300 + yy[:, None] - b // 2
    votes = ii[v + b, u + a] - ii[v, u + a] - ii[v + b, u] + ii[v, u]
    peak = votes.max()
    if peak < 55:
        raise ValueError("too little visible pad")
    best = np.unravel_index(votes.argmax(), votes.shape)
    rows, cols = np.nonzero(votes >= 0.993 * peak)
    good = (np.abs(xx[cols] - xx[best[1]]) < 23) & (np.abs(yy[rows] - yy[best[0]]) < 23)
    center = 0.001 * np.array([np.median(xx[cols[good]]), np.median(yy[rows[good]])])
    mask = (
        pos & (np.abs(x - center[0]) < w * 0.5 + 0.004) & (np.abs(y - center[1]) < h * 0.5 + 0.005)
    )
    if mask.sum() < 45:
        raise ValueError("no tile support")
    measured, extent = _bounds(xyz[mask, :2], 0.008)
    conf = min(1.0, peak / (a * b * 0.082), extent[0] / (0.80 * w), extent[1] / (0.80 * h))
    if np.all(extent > [0.91 * w, 0.91 * h]) and np.linalg.norm(measured - center) < 0.007:
        center = measured
    # A camera crop removes support on the outer side of the pad. Estimate
    # its center from the opposite visible edge, with a half-pixel correction.
    rows = np.flatnonzero(mask.sum(axis=1) >= 8)
    if len(rows) >= 13:
        if rows[-1] >= len(d) - 3 and extent[1] < h * 0.978:
            pack = max(np.split(rows, np.flatnonzero(np.diff(rows) > 5) + 1), key=len)
            if len(pack) >= 13:
                posy = np.array([np.median(y[j, mask[j]]) for j in pack])
                step = np.median(-np.diff(posy) / np.diff(pack))
                yc = posy[0] + 0.5 * step - 0.5 * h
                if abs(yc - center[1]) < 0.022:
                    center[1] = yc
        if abs(center[0]) + 0.5 * w > 0.243:
            sign = 1 if center[0] > 0 else -1
            edges = []
            for j in rows:
                xx = np.sort(sign * x[j, mask[j]])
                step = np.median(np.diff(xx))
                if 0 < step < 0.004:
                    edges.append(xx[0] - 0.5 * step)
            if len(edges) >= 13:
                mid = np.median(edges)
                xc = sign * (mid + 0.5 * w)
                if (
                    np.median(np.abs(np.asarray(edges) - mid)) < 0.002
                    and 0.0015 < abs(xc - center[0]) < 0.018
                ):
                    center[0] = xc
    return center, conf


def _parts(xyz, valid, z, floor=0.004, ceiling=0.32):
    d = xyz[..., 2] - z
    m = valid & (d > floor) & (d < ceiling) & (np.abs(xyz[..., 0]) < 0.392)
    m &= (xyz[..., 1] > -0.326) & (xyz[..., 1] < 0.284)
    parts = []
    for mask in components(m, 70):
        points = xyz[mask].astype(float)
        center, angle, size, height = _shape(points, z)
        parts.append((center, angle, size, height, points))
    return parts


def _choose(task, parts):
    l0, l1, y0, y1, h0, h1 = _BANDS[task]
    best = None
    for c, a, dims, h, p in parts:
        x, y = c
        if not (l0 < dims[0] < l1 and y0 < y < y1 and h0 < h < h1):
            continue
        if abs(x) > 0.325:
            continue
        if task in (_PILL, _MOVE, _STAMP, _CLOCK, _QR, _PHONE) and not (0.025 < abs(x) < 0.284):
            continue
        if task == _CUP and abs(x) < 0.118:
            continue
        if task == _CARD and not (0.028 < abs(x) < 0.119):
            continue
        if task == _FAN and abs(x) > 0.14:
            continue
        if task == _PRESS and abs(x) > 0.226:
            continue
        r = dims[0] / max(dims[1], 0.005)
        weight = 1.0
        if task in (_MOVE, _PRESS):
            weight *= np.exp(-0.5 * ((r - 3.0) / 5.5) ** 2)
        if task == _PILL:
            weight *= np.exp(-0.5 * ((h - 0.154) / 0.012) ** 2)
        if task in (_STAMP, _CUP):
            weight *= np.exp(-0.5 * ((r - 1.7) / 1.7) ** 2)
        if task == _CUP:
            # Width is unreliable for a partly cropped rim. The rim height
            # is concentrated in a narrow band in clean examples.
            weight *= 0.24 + 0.76 * np.exp(-0.5 * ((h - 0.088) / 0.007) ** 2)
        if task == _MOVE:
            # A carton often has the same aspect ratio as the target.
            # Match its metric size before looking for the thin mat.
            error = ((dims[0] - 0.096) / 0.024) ** 2 + ((h - 0.041) / 0.016) ** 2
            weight *= 0.30 + 0.70 * np.exp(-0.5 * error)
        if task in (_PHONE, _CARD):
            weight *= np.exp(-0.5 * ((r - 1.75) / 0.6) ** 2)
        if task == _PHONE:
            # At the very front of its support a stand foot can resemble a
            # second phone. Prefer the longer, flat display footprint.
            weight *= np.exp(-0.5 * ((dims[0] - 0.149) / 0.029) ** 2)
        scale = 350.0 if task in (_MOVE, _PRESS) else 560.0
        score = weight * min(1.0, len(p) / scale)
        if best is None or score > best[0]:
            best = score, c, a, dims, h, p
    if best is None:
        raise ValueError("no compatible component")
    return best


def _cap_center(points, z, h):
    """Circular bottle cap with a trimmed radial contour at the upper lip."""
    top = points[points[:, 2] > z + h - 0.0035]
    if len(top) < 40:
        raise ValueError("insufficient cap evidence")
    xy = top[:, :2]
    center, size = _bounds(xy, 0.006)
    if min(size) > 0.88 * max(size):
        return center
    # Radial extremes along multiple directions constrain the round rim
    # even when the camera cuts off one side of it.
    angle = np.arange(0, 2 * np.pi, np.pi / 48)
    directions = np.stack((np.cos(angle), np.sin(angle)))
    ids = np.unique(np.argmax((xy - center) @ directions, axis=0))
    if len(ids) >= 6:
        uv = xy[ids] - center
        M = np.column_stack((2 * uv, np.ones(len(uv))))
        pars = np.linalg.lstsq(M, (uv * uv).sum(axis=1), rcond=None)[0]
        rad = np.sqrt(max(0.0, pars[2] + pars[0] ** 2 + pars[1] ** 2))
        if 0.017 < rad < 0.045 and np.linalg.norm(pars[:2]) < 0.024:
            center = center + pars[:2]
    return center


def _circle(points, center, low, high):
    """Metric top-rim fit for rotationally symmetric bodies and coasters."""
    if len(points) < 18:
        return center
    xy = np.asarray(points[:, :2], float)
    offset = xy.mean(axis=0)
    uv = xy - offset
    M = np.column_stack((2 * uv, np.ones(len(uv))))
    pars, _, rank, _ = np.linalg.lstsq(M, (uv * uv).sum(axis=1), rcond=None)
    rad = np.sqrt(max(0.0, pars[2] + pars[0] ** 2 + pars[1] ** 2))
    estimate = offset + pars[:2]
    if rank == 3 and low < rad < high and np.linalg.norm(estimate - center) < 0.038:
        return estimate
    return center


def _alarm_body(xyz, valid, z):
    # The parked left fingers can overlap an alarm at the image border.
    # Only discard raised returns at the measured initial gripper envelope.
    x, y, h = xyz[..., 0], xyz[..., 1], xyz[..., 2] - z
    fingertip = (x > -0.259) & (x < -0.211) & (y > -0.258) & (y < -0.155) & (h > 0.168)
    return valid & ~fingertip


def _press_contact(c, a, p, h, z):
    # A stapler's visible ridge runs toward the end to be depressed.
    rel = p[:, 2] - z
    upper = p[rel > h - 0.005]
    if len(upper) < 12:
        raise ValueError("stapler top not observed")
    R = _rotation(a)
    q = (p[:, :2] - c) @ R
    topcenter, _ = _bounds(upper[:, :2])
    u, v = (topcenter - c) @ R
    extent = np.quantile(q[:, 0], [0.32, 0.68])
    if abs(u) < 0.004:
        g = np.quantile(rel[q[:, 0] > extent[1]], 0.9) - np.quantile(rel[q[:, 0] < extent[0]], 0.9)
        u += 0.70 * g
    # Slightly shorter press offset on the round-topped body.
    shift = 0.029 if h < 0.048 else 0.017
    return c + R @ np.array([np.sign(u) * shift, 0.55 * v])


def _alarm_contact(p, z, h):
    cap = p[p[:, 2] > z + h - 0.0045, :2]
    if len(cap) < 24:
        raise ValueError("alarm top not visible")
    center, _ = _bounds(cap)
    nominal = np.array([0.138, 0.060] if h < 0.151 else [0.066, 0.016])
    if abs(center[0]) > 0.148 and len(cap) > 50:
        # The apparent center moves inward on a cropped clock. Recover
        # the center from the complete inward edge and the cap span.
        mu, theta, dims = _rectangle(cap)
        R = _rotation(theta)
        miss = np.maximum(0.0, nominal - dims - 0.002)
        shift = np.sign(center[0] * R[0]) * 0.50 * miss
        estimate = mu + R @ shift
        if np.linalg.norm(estimate - center) < 0.035:
            center = estimate
    return center


def _sign_contact(points, z, h):
    """Align to the thin upper edge; extrapolate its missing end if clipped."""
    top = points[points[:, 2] > z + h - 0.005, :2]
    if len(top) < 15:
        raise ValueError("QR upper edge not visible")
    yaw = _principal(top)
    R = _rotation(yaw)
    center, size = _bounds(top @ R, 0.01)
    # Upper-edge span for each observed height family, measured on clean
    # training frames. Apparent span alone is biased near a camera border.
    span = (0.0542, 0.1747, 0.1147, 0.0745)[np.digitize(h, [0.105, 0.130, 0.1517])]
    world = center @ R.T
    if abs(world[0]) > 0.122:
        world += np.sign(world[0]) * max(0.0, span - size[0]) * 0.5 * R[:, 0]
    return world, yaw, np.array([span, size[1]])


def _rocker_drop(dims):
    # Vertical distance from the upper rim to the contact, estimated from
    # the clean gripper axis intersecting the front plane by housing size.
    span, depth = dims
    if 0.012 <= depth < 0.018 and 0.101 < span < 0.114:
        return 0.089
    if span < 0.093:
        return 0.076
    if span < 0.103:
        return 0.087
    if span < 0.110:
        return 0.070
    return 0.078


def _switch_contact(p, z, h):
    # Thick housings can dominate the full-component PCA. The actual rocker
    # face is parallel to the long edge of the visible upper rim.
    top = p[p[:, 2] > z + h - 0.004]
    if len(top) < 32:
        raise ValueError("switch top not observed")
    yaw = _principal(top[:, :2])
    if abs(yaw) > 0.90:
        raise ValueError("ambiguous rocker direction")
    R = _rotation(yaw)
    uv = p[:, :2] @ R
    cap, size = _bounds(top[:, :2] @ R, 0.01)
    mid, dims = _bounds(uv, 0.008)
    # The top can be occluded at one side; retain full lateral extent.
    if abs(mid[0] - cap[0]) > 0.004:
        cap[0] = mid[0]
    cap[1] += 0.5 * (min(size[1], 0.010) - size[1])
    return cap @ R.T, yaw, size


def _blue_tile(xyz, valid, rgb, z, side, estimate, score):
    # Use the saturated blue marking as an independent consistency check
    # when a translucent bottle obscures the middle of the destination.
    colors = np.asarray(rgb, dtype=np.float32)
    if colors.max() < 2.0:
        colors = 255.0 * colors
    mask = (
        valid
        & (np.abs(xyz[..., 2] - z) < 0.003)
        & (xyz[..., 0] * side > 0.004)
        & (np.abs(xyz[..., 0]) < 0.299)
        & (xyz[..., 1] > -0.25)
        & (xyz[..., 1] < 0.15)
    )
    mask &= (colors[..., 2] > 65) & (
        colors[..., 2] > 1.8 * np.maximum(colors[..., 1], colors[..., 0])
    )
    best = None
    if mask.sum() >= 120:
        # The bottle can split the same blue rectangle in two. Verify
        # the outer bounds of the union before fitting separate islands.
        c, dims = _bounds(xyz[mask, :2], 0.005)
        if np.all(np.abs(dims - 0.080) < 0.007):
            return c, max(score, 0.89)
    for m in components(mask, 90):
        p = xyz[m, :2]
        c, dims = _bounds(p, 0.005)
        if not (0.023 < dims[0] < 0.088 and 0.023 < dims[1] < 0.088):
            continue
        if dims[0] < 0.068 and np.linalg.norm(c - estimate) > 0.025:
            continue
        if best is None or len(p) > best[0]:
            best = len(p), c, dims
    if best is None:
        return estimate, score
    count, c, dims = best
    if min(dims) > 0.070:
        return c, max(score, 0.9)
    return estimate, score


def _fan_contact(p, z, h):
    """Use the thin top of the circular guard, then disambiguate front/back."""
    cap = p[p[:, 2] > z + h - 0.012, :2]
    if len(cap) < 45:
        raise ValueError("not enough visible fan rim")
    a = _principal(cap)
    R = _rotation(a)
    center, size = _bounds(cap @ R, 0.012)
    xy = center @ R.T
    # The motor housing protrudes behind the grille. The median point
    # alone is view-dependent, whereas its signed extent remains visible.
    band = (p[:, 2] > z + h - 0.055) & (p[:, 2] < z + h - 0.023)
    if band.sum() < 25:
        raise ValueError("fan housing not visible")
    skew = np.quantile((p[band, :2] @ R)[:, 1] - center[1], [0.05, 0.95]).sum()
    if skew < 0:
        a = _wrap(a + _PI, 2 * _PI)
    return xy, a, size


def _rectangle(points):
    """Trimmed minimum-perimeter box on a horizontal top face."""
    if len(points) < 50:
        raise ValueError("incomplete top face")
    center = points.mean(axis=0)
    q = points - center
    if len(q) > 1000:
        q = q[::2]
    angles = np.arange(0.0, 90.0, 0.75) * _PI / 180.0
    widths = []
    k = max(1, int(0.006 * len(q)))
    for mat in (
        np.stack((np.cos(angles), np.sin(angles))),
        np.stack((-np.sin(angles), np.cos(angles))),
    ):
        u = np.partition(q @ mat, (k, len(q) - 1 - k), axis=0)
        widths.append(u[-1 - k] - u[k])
    idx = np.argmin(widths[0] + widths[1])
    yaw = angles[idx] + (_PI / 2 if widths[0][idx] < widths[1][idx] else 0.0)
    R = _rotation(yaw)
    c, size = _bounds(points @ R, 0.003)
    return c @ R.T, _wrap(yaw), size


def _other(task, parts, c, xyz, valid, z):
    want_stand = task == _PHONE
    if not want_stand:
        parts = _parts(xyz, valid, z, 0.0032, 0.02)
    choices = []
    for q, a, dims, h, p in parts:
        if np.linalg.norm(q - c) < 0.078:
            continue
        if want_stand:
            if not (
                -0.036 < q[1] < 0.24
                and -0.025 < np.sign(c[0]) * q[0] < 0.192
                and 0.07 < h < 0.226
                and 0.10 < dims[0] < 0.340
            ):
                continue
            foot = p[p[:, 2] < z + 0.045, :2]
            if len(foot) < 80:
                continue
            q, span = _bounds(foot, 0.004)
            if not (0.052 < span[0] < 0.098 and 0.07 < span[1] < 0.16):
                continue
            # Two stand heights. A high back can extend beyond the frame,
            # whereas both feet have a distinct and complete width.
            h = 0.190 if span[0] < 0.075 else 0.153
            weight = min(1.0, len(p) / 850)
        else:
            if not (
                abs(q[0]) < 0.148
                and -0.235 < q[1] < 0.086
                and 0.0012 < h < 0.045
                and 0.050 < dims[0] < 0.178
                and 0.047 < dims[1] < 0.175
            ):
                continue
            weight = min(1.0, len(p) / 800) * np.exp(-0.5 * ((dims[0] - dims[1]) / 0.025) ** 2)
        choices.append((weight, q, h))
    if not choices:
        raise ValueError("no visible support")
    return max(choices, key=lambda w: w[0])


def encode(task, xyz, valid, rgb, z):
    """Public 3D observation to a compact descriptor in world coordinates."""
    if not np.isfinite(z):
        raise ValueError("no table plane")
    if task == _CLOCK:
        valid = _alarm_body(xyz, valid, z)
    elif task == _CUP:
        valid = valid & (xyz[..., 2] - z < 0.113)
    ceiling = {_CLOCK: 0.198, _QR: 0.165}.get(task, 0.32)
    parts = _parts(xyz, valid, z, 0.00325 if task in (_PHONE, _CARD) else 0.004, ceiling)
    pool = _parts(xyz, valid, z, 0.00325, 0.027) if task == _PHONE else parts
    quality, c, a, dims, h, p = _choose(task, pool)
    high = p[:, 2] - z
    body_side = 1 if c[0] > 0 else -1
    dest = np.zeros(2)
    extra = 0.0
    if task == _PILL:
        c = _cap_center(p, z, h)
        a = 0.0
    elif task in (_CUP, _STAMP):
        top = p[high > h - min(0.005, 0.10 * h)]
        if len(top) >= 20:
            center, width = _bounds(top[:, :2])
            if task == _CUP:
                c = _circle(top, center, 0.018, 0.065)
            elif np.linalg.norm(center - c) < 0.035:
                c = center
        if task == _CUP and dims[1] < 0.030 and abs(c[0]) > 0.218:
            # Partially cropped cup. The rim itself may have no visible
            # top pixels; fit an arc to the near-vertical upper wall.
            arc = p[high > h - 0.018]
            if len(arc) >= 30:
                mid = np.mean(arc[:, :2], axis=0)
                fit = _circle(arc, mid, 0.024, 0.055)
                if 0.015 < np.linalg.norm(fit - mid) < 0.038:
                    c = fit
                    h = 0.088
                    quality = max(quality, 0.55)
        a = 0.0
    elif task == _SWITCH:
        c, a, dims = _switch_contact(p, z, h)
        extra = _rocker_drop(dims)
    elif task == _FAN:
        c, a, dims = _fan_contact(p, z, h)
    elif task == _QR:
        c, a, dims = _sign_contact(p, z, h)
    elif task in (_PHONE, _CARD):
        # Project the full outline to an intermediate plane. A narrow top
        # threshold discards large parts of reflective glass and print.
        uv = _C[:2] + (p[:, :2] - _C[:2]) * ((z + 0.60 * h - _C[2]) / (p[:, 2:] - _C[2]))
        c, a, dims = _rectangle(uv)
        if task == _PHONE:
            # Reconstruct the missing half-width only along a cropped edge.
            frame = np.zeros_like(valid)
            frame[:2] = frame[-2:] = True
            frame[:, :2] = frame[:, -2:] = True
            border = valid & frame & (np.abs(xyz[:, :, 2] - z - h) < 0.006)
            border &= np.sum((xyz[:, :, :2] - c) ** 2, axis=-1) < 0.093**2
            if np.sum(border) >= 12:
                R = _rotation(a)
                xy = (xyz[border, :2] - c) @ R
                edge = np.median(xy, axis=0)
                nominal = np.array([0.151, 0.064 if h < 0.0143 else 0.076])
                gap = np.where(abs(edge) > 0.315 * dims, np.clip(nominal - dims, 0.0, 0.020), 0.0)
                if np.max(gap) > 0.005:
                    c += R @ (0.5 * gap * np.sign(edge))
                    dims += gap
    elif task in (_MOVE, _PRESS):
        # Lower shell and upper ridge offer complementary orientation cues.
        top = p[high > h * 0.55]
        if len(top) >= 80:
            peak = _principal(top[:, :2])
            if abs(_wrap(peak - a)) < 0.32:
                a = _wrap(a + 0.65 * _wrap(peak - a))
        if task == _PRESS:
            c = _press_contact(c, a, p, h, z)
    elif task == _CLOCK:
        c = _alarm_contact(p, z, h)
        h = 0.191 if h > 0.151 else 0.121
        a = 0.0
    if task == _STAMP:
        # The short seals share a top height, but have different grip
        # clearances. The lower shaft remains visible across viewpoints.
        shaft = p[(high > 0.013) & (high < 0.040), 0]
        if len(shaft) < 12:
            raise ValueError("insufficient seal shaft evidence")
        span = np.ptp(shaft)
        if h > 0.085:
            extra = 0.0711
        elif span > 0.036:
            extra = 0.0528
        elif span > 0.0258:
            extra = 0.0428
        else:
            extra = 0.0488
    side = 1 if c[0] > 0 else -1
    if task == _PRESS:
        side = body_side
    if task in _TILE:
        dest, q = _tiles(task, xyz, valid, rgb, z, 0 if task == _FAN else side)
        if task == _PILL:
            dest, q = _blue_tile(xyz, valid, rgb, z, side, dest, q)
        quality = min(quality, q)
        if task == _FAN:
            side = 1 if dest[0] > 0 else -1
    elif task in (_PHONE, _CUP):
        q, dest, extra = _other(task, parts, c, xyz, valid, z)
        quality = min(quality, q)
    elif task == _SWITCH:
        side = 1 if np.sin(a) > 0 else -1
    elif task == _CARD:
        dest = c + np.array([side * 0.30, 0.0])
    # QR release is shared by all demonstrations of a given arm. Keep
    # the learned release pose; no destination is required in that case.
    out = np.array([*c, a, *dest, extra, z, int(side > 0), h, 0.0, *dims, quality])
    if not np.all(np.isfinite(out)):
        raise ValueError("unstable contact frame")
    return out


def refine(task, f, q, s):
    """Training only. Read which arm closes and retain its demonstrated branch."""
    f = f.copy()
    touched = [event(q, j) for j in (0, 1)]
    first = [ev[0] if len(ev) else np.inf for ev in touched]
    if min(first) < np.inf:
        f[7] = np.argmin(first)
    else:
        f[7] = int(np.ptp(q[:, 7:13], axis=0).max() > np.ptp(q[:, :6], axis=0).max())
    if task in (_CLOCK, _PRESS):
        from .kin import quat_to_matrix

        k = int(f[7])
        arm = s[:, k * 14 : k * 14 + 14]
        closed = arm[arm[:, 7] < 0.5]
        if len(closed):
            p = closed[0]
            xy = p[:2] + 0.12 * quat_to_matrix(p[3:7])[:2, 0]
            if np.linalg.norm(xy - f[:2]) < 0.085:
                f[:2] = xy
    if task == _MOVE:
        # Central grasps tolerate reversal of the axial pose. End grasps are
        # valid demonstrations, but moving them to a new heading is fragile.
        from .kin import quat_to_matrix

        arm = int(f[7])
        closed = s[s[:, 14 * arm + 7] < 0.5, 14 * arm : 14 * arm + 7]
        if len(closed):
            tcp = closed[:, :3] + 0.12 * quat_to_matrix(closed[:, 3:7])[:, :, 0]
            err = max(np.linalg.norm(tcp[0, :2] - f[:2]), np.linalg.norm(tcp[-1, :2] - f[3:5]))
            f[-1] = min(f[-1], max(0.36, np.exp(-0.5 * (max(0.0, err - 0.016) / 0.008) ** 2)))
    return f


def distance(task, A, f):
    """Squared matching cost; the inactive arm is never substituted."""
    d = A - f
    src = (d[:, :2] ** 2).sum(axis=1)
    dst = (d[:, 3:5] ** 2).sum(axis=1)
    phi = _wrap(d[:, 2], 2 * _PI if task == _FAN else _PI)
    yaw_weight = {
        _CLOCK: 0.0,
        _PILL: 0.0,
        _STAMP: 0.0,
        _CUP: 0.0,
        _PRESS: 0.045,
        _QR: 0.16,
        _SWITCH: 0.17,
        _PHONE: 0.155,
        _CARD: 0.11,
        _FAN: 0.14,
    }.get(task, 0.115)
    height_weight = {
        _PILL: 8.0,
        _STAMP: 8.0,
        _MOVE: 6.0,
        _PHONE: 5.0,
        _FAN: 5.0,
        _QR: 4.0,
        _SWITCH: 1.8,
        _CLOCK: 4.0,
        _PRESS: 4.0,
        _CARD: 4.0,
        _CUP: 1.0,
    }.get(task, 2.0)
    geom = (height_weight * d[:, 8]) ** 2
    if task in (_MOVE, _PRESS, _STAMP, _PHONE, _QR, _FAN, _SWITCH):
        geom += (1.7 * d[:, 10]) ** 2 + (1.8 * d[:, 11]) ** 2
    cost = src + geom + (yaw_weight * phi) ** 2 + d[:, 7] ** 2
    if task in _TILE or task in (_CUP, _PHONE):
        cost += 0.72 * dst + (4 * d[:, 5]) ** 2
        # Avoid extrapolation between opposite transport directions when a
        # close trajectory exists with the same contact order.
        cost += 0.13 * ((d[:, 3:5] - d[:, :2]) ** 2).sum(axis=1)
    penalty = 0.25 if task == _MOVE else 0.042
    return (np.sqrt(cost) + penalty * (1.0 - np.clip(A[:, -1], 0.0, 1.0))) ** 2


def target(task, k, demo, scene, anchor, q):
    """Transfer the selected demonstration around measured contact frames."""
    from .family_core import warp

    if k != int(round(demo[7])):
        return None
    n = len(anchor)
    ev = event(q, k)
    dz = scene[6] - demo[6]
    dh = scene[8] - demo[8]
    a = _wrap(scene[2] - demo[2], 2 * _PI if task == _FAN else _PI)
    if task in _TAP:
        if task == _SWITCH:
            dh += demo[5] - scene[5]
            # The switch motion starts with an already closed gripper.
            w = phase(n, 6, max(14, n - 23))
        else:
            first = int(ev[0]) if len(ev) else n - 21
            w = phase(n, 5, max(12, first - 14))
        return warp(anchor, [(w, demo[:2], scene[:2], a)], w * (dz + dh))
    if not len(ev):
        raise ValueError("no grasp event")
    i = int(ev[0])
    j = int(ev[-1]) if len(ev) > 1 else n - 1
    if j - i < 12:
        raise ValueError("unusable transfer interval")
    approach = phase(n, 6, max(12, i - 19))
    span = j - i
    hold = min(21, max(8, round(0.28 * span)))
    end = min(20, max(8, round(0.26 * span)))
    transfer = phase(n, i + hold, j - end)
    w0 = approach * (1.0 - transfer)
    w1 = transfer
    yaw_final = 0.0
    if task == _CARD:
        # Preserve the world-side slide direction while rotating the grasp.
        yaw_final = a
        transfer = phase(n, i + 7, j - 7)
        w0 = approach * (1.0 - transfer)
        w1 = transfer
    griph = {
        _PILL: 0.6,
        _STAMP: 0.65,
        _FAN: 0.55,
        _QR: 0.45,
        _MOVE: 0.44,
        _CARD: 0.55,
        _PHONE: 0.5,
    }.get(task, 0.0)
    vertical = (w0 + w1) * (dz + griph * dh)
    if task == _STAMP:
        vertical = (w0 + w1) * (dz + scene[5] - demo[5])
    if task == _PHONE:
        vertical += 0.43 * w1 * (scene[5] - demo[5])
    return warp(
        anchor, [(w0, demo[:2], scene[:2], a), (w1, demo[3:5], scene[3:5], yaw_final)], vertical
    )
