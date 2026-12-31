"""RGB-D object frames for pick, transfer, shaking and hinged-object tasks.

All point operations are on the current calibrated head view. Descriptors use
metres and radians. The single optional training-only refinement reads gripper
activity, never labels, trial IDs or simulator state.
"""

import numpy as np
from .geo import components, center, rot, wrap

TASKS = [
    "pick_dual_bottles",
    "shake_bottle",
    "shake_bottle_horizontally",
    "move_can_pot",
    "pick_diverse_bottles",
    "put_bottles_dustbin",
    "handover_mic",
    "dump_bin_bigbin",
    "place_cans_plasticbox",
    "grab_roller",
    "open_laptop",
    "open_microwave",
]
(DUAL, SHAKE, SHAKE_H, CAN, DIVERSE, DUST, MIC, BIN, BOX, ROLLER, LAPTOP, OVEN) = TASKS
BOTH = (DUAL, DIVERSE, BOX)


def _regions(xyz, valid, z, bounds, min_pts=50):
    """Connected components in the work plane, independent of camera angle."""
    x0, x1, y0, y1, h0, h1 = bounds
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    m = valid & (x > x0) & (x < x1) & (y > y0) & (y < y1) & (h > h0) & (h < h1)
    p = xyz[m].astype(np.float64)
    p[:, 2] -= z
    if len(p) < min_pts:
        return
    # Cluster in XY to avoid merging distant surfaces across image-depth edges.
    ij = np.floor((p[:, :2] - [x0, y0]) / 0.004).astype(np.int32) + 1
    size = ij.max(axis=0) + 2
    occ = np.zeros(size, dtype=bool)
    a, b = ij.T
    occ[a, b] = True
    dense = occ.copy()
    for dx, dy in ((-1, 0), (0, -1), (0, 1), (1, 0)):
        dense[a + dx, b + dy] = True
    for group in components(dense, 12):
        idx = group[a, b]
        if idx.sum() >= min_pts:
            yield p[idx]


def _extent(x, f=0.005):
    lo, hi = np.quantile(x, [f, 1 - f], axis=0)
    return (lo + hi) * 0.5, hi - lo


def _best(candidates, what):
    if not candidates:
        raise ValueError(what + " not visible")
    return min(candidates, key=lambda v: v[0])


def _axis(xy):
    b = xy - xy.mean(axis=0)
    cov = b.T @ b
    return 0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])


def _features(z, p, yaw=0.0, side=0, aux=0.0, q=1.0, p2=(0.0, 0.0), yaw2=0.0, side2=0, extra=()):
    a = np.array([*p, yaw, *p2, yaw2, z, side, aux, side2, *extra, q], float)
    if not np.isfinite(a).all():
        raise ValueError("invalid grip features")
    return a


def _microphone(xyz, valid, z):
    # Microphones lie flat. Use the acoustic head as the origin. Shaft length,
    # head diameter, and height distinguish the three transfer geometries.
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    zone = (
        valid
        & (abs(x) > 0.073)
        & (abs(x) < 0.275)
        & (y > -0.178)
        & (y < 0.11)
        & (h > 0.003)
        & (h < 0.063)
    )
    options = []
    models = np.array([[0.0355, 0.030, 0.146], [0.044, 0.038, 0.142], [0.0485, 0.042, 0.144]])
    for m in components(zone, 150):
        p = xyz[m].astype(float) - [0.0, 0.0, z]
        peak = np.quantile(p[:, 2], 0.994)
        body, dim = _extent(p[:, :2])
        if not (0.105 < dim[1] < 0.186 and 0.015 < dim[0] < 0.067):
            continue
        top = p[p[:, 2] > peak - 0.004, :2]
        if len(top) < 12:
            continue
        c, _ = _extent(top, 0.01)
        if not (0.115 < abs(c[0]) < 0.238 and -0.049 < c[1] < 0.085):
            continue
        if c[1] < body[1] + 0.025:
            continue
        err = np.linalg.norm((np.r_[peak, dim] - models) / [0.002, 0.005, 0.010], axis=1)
        cls = int(np.argmin(err))
        options.append((float(err[cls]), c, peak, dim, cls))
    e, c, pk, dim, cls = _best(options, "microphone")
    return _features(z, c, side=int(c[0] > 0), aux=pk, extra=(*dim, cls), q=np.exp(-0.18 * e * e))


def _vertical(p, pk, c):
    # Fit the circular body below the neck. This remains visible even when
    # the top cap is outside the head camera's vertical field of view.
    p = p[(p[:, 2] > 0.024) & (p[:, 2] < min(0.155, pk - 0.023)), :2]
    if len(p) < 55:
        return c, 0.0
    x, y = p.T
    A = np.column_stack([x * 2, y * 2, np.ones(len(p))])
    b = x * x + y * y
    live = np.ones(len(p), bool)
    for trim in (0.005, 0.003, 0.0025):
        sol = np.linalg.lstsq(A[live], b[live], rcond=None)[0]
        center = sol[:2]
        radius = np.sqrt(max(sol[2] + center @ center, 0.0))
        live = np.abs(np.linalg.norm(p - center, axis=1) - radius) < trim
        if live.sum() < 55:
            return c, 0.0
    quality = live.mean()
    if not (0.012 < radius < 0.06) or quality < 0.50 or np.linalg.norm(center - c) > 0.050:
        return c, 0.0
    return center, radius


def _upright(task, xyz, valid, z):
    # Internal measurements are in arm-relative coordinates. Seek a compact
    # vertical object with a cap at its upper end, not a projection centroid.
    if task == CAN:
        bounds = (-0.36, 0.36, -0.025, 0.225, 0.018, 0.19)
    elif task == BOX:
        bounds = (-0.315, 0.315, -0.211, 0.002, 0.028, 0.118)
    else:
        bounds = (-0.359, 0.359, -0.022, 0.296, 0.012, 0.345)
    candidates = []
    for p in _regions(xyz, valid, z, bounds, 60):
        h = p[:, 2]
        pk = np.quantile(h, 0.994)
        top = p[h > pk - 0.004, :2]
        if len(top) < 8:
            top = p[h > pk - 0.009, :2]
        if len(top) < 5:
            continue
        c, w = _extent(top, 0.012)
        full, width = _extent(p[:, :2], 0.007)
        c, radius = _vertical(p, pk, c)
        if radius > 0:
            width = np.array([2 * radius, 2 * radius])
        x, y = c
        if task == CAN:
            if not (0.18 < abs(x) < 0.321 and 0.03 < y < 0.176 and 0.053 < pk < 0.175):
                continue
            cost = (
                abs(pk - 0.104) * 0.5
                + np.linalg.norm(w - 0.049) * 0.6
                + abs(np.hypot(x, y) - 0.316) * 0.5
            )
        elif task == BOX:
            if not (0.126 < abs(x) < 0.277 and -0.172 < y < -0.047 and 0.055 < pk < 0.18):
                continue
            cost = abs(pk - 0.118) * 0.45 + np.linalg.norm(w - 0.048) * 0.75
        else:
            if not (
                0.03 < abs(x) < (0.33 if task == DUST else 0.269)
                and 0.009 < y < 0.252
                and 0.102 < pk < 0.342
            ):
                continue
            if max(width) > 0.148 or max(w) > 0.094 or min(width) < 0.016:
                continue
            cost = (
                abs(pk - 0.235) * 0.22
                + np.linalg.norm(w - 0.027) * 0.70
                + abs(max(width) - 0.066) * 0.7
                + max(0.0, np.linalg.norm(c - full) - 0.023)
            )
        candidates.append((cost, c, pk, max(width), w.mean(), len(p)))
    if task == CAN:
        e, c, h, width, wt, count = _best(candidates, task)
        return _features(
            z, c, side=int(c[0] > 0), aux=h, q=min(1.0, count / 150.0), extra=(width, wt)
        )
    if task == DUST:
        if len(candidates) < 3:
            raise ValueError("three separate bottles not visible")
        ordered = sorted(
            sorted(candidates, key=lambda a: a[0])[:3], key=lambda a: (a[1][0] > 0, a[1][1])
        )
        a, b, c = ordered
        nleft = sum(x[1][0] < 0 for x in ordered)
        # One bottle has a taller grasp band. Its body flares over a narrow
        # interval; this survives clipping of the cap by the camera frustum.
        height = xyz[..., 2] - z
        band = valid & (height > 0.048) & (height < 0.112)
        pts = xyz[band, :2]
        hh = height[band]
        slopes = []
        for _, xy, *rest in ordered:
            radii = np.linalg.norm(pts - xy, axis=1)
            small = radii < 0.048
            lo = radii[small & (hh < 0.064)]
            hi = radii[small & (hh > 0.096)]
            if min(len(lo), len(hi)) < 9:
                raise ValueError("bottle cross-section unavailable")
            slopes.append(np.median(hi) - np.median(lo))
        confidence = min(
            1.0, min(x[5] for x in ordered) / 150.0, np.diff(np.sort(slopes))[-1] / 0.0018
        )
        tall = np.zeros(3)
        tall[int(np.argmax(slopes))] = 0.041
        return _features(
            z,
            a[1],
            side=int(a[1][0] > 0),
            p2=b[1],
            side2=int(b[1][0] > 0),
            aux=nleft,
            extra=(*c[1], *tall),
            q=confidence,
        )
    a, b = (_best([v for v in candidates if v[1][0] * sgn > 0], task) for sgn in (-1, 1))
    box = (0.0, 0.0, 0.0)
    if task == BOX:
        choices = []
        for p in _regions(xyz, valid, z, (-0.117, 0.117, -0.24, -0.01, 0.003, 0.18), 160):
            c, w = _extent(p[:, :2])
            if w[0] > 0.077 and w[1] > 0.055:
                choices.append((len(p), *c, np.quantile(p[:, 2], 0.985)))
        if choices:
            box = max(choices)[1:]
    if task == DIVERSE:
        left, right = a[1].copy(), b[1].copy()
        taper = []
        for centre in [left, right]:
            delta = xyz[:, :, :2] - centre
            h = xyz[:, :, 2] - z
            mask = valid & (np.sum(delta**2, axis=-1) < 0.062**2)
            body = delta[mask & (h > 0.039) & (h < 0.097)]
            neck = delta[mask & (h > 0.131) & (h < 0.168)]
            slim = wide = False
            if len(body) > 55:
                lo, hi = np.quantile(body, [0.015, 0.985], axis=0)
                width = hi[0] - lo[0]
                if len(neck) > 36:
                    w = np.ptp(np.quantile(neck[:, 0], [0.015, 0.985]))
                    slim = bool(w < 0.78 * width and width > 0.048)
                # A near-maximum opening calls for the band just below
                # the shoulder. Robustly fit the visible circular arc.
                band = delta[mask & (h > 0.053) & (h < 0.092)].astype(float)
                if len(band) > 48:
                    u, v, b0 = np.linalg.lstsq(
                        np.c_[2 * band, np.ones(len(band))], (band**2).sum(1), rcond=None
                    )[0]
                    r = np.sqrt(max(0.0, b0 + u * u + v * v))
                    wide = (
                        0.038 < r < 0.044
                        and np.median(abs(np.linalg.norm(band - [u, v], axis=1) - r)) < 0.004
                    )
                    peak = (a if not taper else b)[2]
                    if ((slim and peak > 0.17) or (wide and peak > 0.162)) and np.hypot(
                        u, v
                    ) < 0.009:
                        centre += [u, v]
                # For cropped cap views a centre estimate can drift onto
                # the front surface. Recover the axis from the body span.
                shift = lo[1] + width * 0.5
                if 0.011 < shift < 0.04:
                    centre[1] += shift
            peak = (a if not taper else b)[2]
            # A neck partly outside the view can mimic a taper.
            taper.append(1.0 if slim and peak > 0.17 else (-1.0 if wide and peak > 0.162 else 0.0))
        a = (a[0], left, *a[2:])
        b = (b[0], right, *b[2:])
        box = (*taper, 0.0)
    return _features(
        z,
        a[1],
        p2=b[1],
        side2=1,
        aux=a[2],
        extra=(b[2], a[3], b[3], *box),
        q=min(1.0, a[5] / 155.0, b[5] / 155.0, np.exp(-max(0.0, max(a[0], b[0]) - 0.055) * 14)),
    )


def _cylinder(p, pk, a, c):
    # Robustly fit the near side of a circular cylinder. This removes the
    # angular bias of visible-surface PCA when a handle is partially occluded.
    h = p[:, 2]
    core = p[(h > 0.64 * pk) & (h < pk + 0.002)]
    if len(core) < 55:
        return a, c
    u, v = ((core[:, :2] @ rot(a)) - c).T
    if np.ptp(u) < 0.054 or np.ptp(v) < 0.016:
        return a, c
    z = core[:, 2] - 0.5 * pk
    y0, b, z0, r = 0.0, 0.0, 0.0, 0.5 * pk
    for trim in (0.007, 0.004, 0.0025, 0.002):
        y = v - y0 - b * u
        d = z - z0
        norm = np.hypot(y, d)
        good = (norm > 0.004) & (np.abs(norm - r) < trim)
        if good.sum() < 50 or np.ptp(u[good]) < 0.054:
            return a, c
        dx = y[good] / norm[good]
        J = np.stack((dx, dx * u[good], d[good] / norm[good], np.ones(len(dx))), axis=1)
        inc = np.linalg.lstsq(J, norm[good] - r, rcond=None)[0]
        y0, b, z0, r = np.array([y0, b, z0, r]) + inc
        if abs(y0) > 0.012 or abs(b) > 0.13 or abs(z0) > 0.010 or abs(r - 0.5 * pk) > 0.012:
            return a, c
    aa = wrap(a + np.arctan(b))
    cc = rot(a) @ (c + [0, y0])
    cp = cc @ rot(aa)
    cp[0] = _extent((p[:, :2] @ rot(aa))[:, 0], 0.003)[0]
    return aa, cp


def _roller(xyz, valid, z):
    """Use the full length only if both end caps are in the field of view."""
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    zone = valid & (abs(x) < 0.358) & (y > -0.362) & (y < 0.11) & (h > 0.002) & (h < 0.043)
    options = []
    for m in components(zone, 170):
        p = xyz[m].astype(float) - [0.0, 0.0, z]
        pk = np.quantile(p[:, 2], 0.989)
        a = _axis(p[:, :2])
        uv = p[:, :2] @ rot(a)
        c, (length, width) = _extent(uv, 0.003)
        if not (0.104 < length < 0.28 and 0.012 < width < 0.055 and 0.018 < pk < 0.04):
            continue
        # Cylindrical ridge. Remove the taper near the handle ends.
        top = p[p[:, 2] > pk - 0.005, :2]
        if len(top) > 65 and np.ptp((top @ rot(a))[:, 0]) > length * 0.42:
            b = _axis(top)
            if abs(wrap(b - a)) < 0.13:
                a = b
                c, (length, width) = _extent(p[:, :2] @ rot(a), 0.003)
            c[1] = np.median((top @ rot(a))[:, 1])
        a, c = _cylinder(p, pk, a, c)
        uv = p[:, :2] @ rot(a)
        nominal = 0.244 if pk < 0.028 else 0.226
        rows, cols = np.nonzero(m)
        border = (rows >= m.shape[0] - 2) | (cols <= 1) | (cols >= m.shape[1] - 2)
        cut = 0.0
        if length < nominal - 0.009 and border.sum() >= 4:
            # Missing end at the bottom of the head image. Use the opposite
            # measured endpoint and a length inferred from the cross-section.
            side = np.median(uv[border, 0]) - c[0]
            if abs(side) < 0.16 * length:
                continue
            low = np.quantile(uv[:, 0], 0.997) - 0.5 * nominal
            high = np.quantile(uv[:, 0], 0.003) + 0.5 * nominal
            left, right = np.percentile(uv[border, 0], [2, 98])
            if left < c[0] - 0.32 * length and right > c[0] + 0.32 * length:
                # Both ends are clipped. Restrict feasible centres to the
                # measured support and the training workspace, then centre
                # the residual interval. Fail safely when underconstrained.
                free = np.linspace(low, high, 101)
                pts = np.column_stack((free, np.full(len(free), c[1]))) @ rot(a).T
                ok = (abs(pts[:, 0]) < 0.158) & (pts[:, 1] > -0.253) & (pts[:, 1] < -0.035)
                if not ok.any() or np.ptp(free[ok]) > 0.072:
                    continue
                c[0] = np.median(free[ok])
            else:
                c[0] = high if side > 0 else low
            cut = nominal - length
            length = nominal
        c = rot(a) @ c
        if abs(c[0]) > 0.196 or not (-0.285 < c[1] < -0.005):
            continue
        e = abs(length - nominal) + abs(width - (0.020 if pk < 0.028 else 0.029)) + cut * 0.1
        options.append((e, c, a, length, width, pk))
    e, c, a, L, W, H = _best(options, "roller")
    return _features(z, c, a, aux=L, extra=(W, H), q=np.exp(-21 * e))


def _oven(xyz, valid, z):
    """Locate the front face, independent of truncation of the top panel."""
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    m = valid & (abs(x) < 0.31) & (y > 0.028) & (y < 0.279) & (h > 0.065) & (h < 0.284)
    choices = []
    for reg in components(m, 500):
        p = xyz[reg].astype(float) - [0.0, 0.0, z]
        pk = np.quantile(p[:, 2], 0.995)
        cap = p[p[:, 2] > pk - 0.005]
        if len(cap) < 40 or pk < 0.135:
            continue
        c, w = _extent(cap[:, :2], 0.004)
        if not 0.164 < w[0] < 0.306:
            continue
        face = p[(p[:, 2] > pk - 0.110) & (p[:, 2] < pk - 0.019)]
        if len(face) < 180:
            continue
        # The door is a dense plane and the handle protrudes in front.
        front = np.median(face[:, 1])
        door = face[abs(face[:, 1] - front) < 0.0035]
        if len(door) < 125 or np.ptp(door[:, 0]) < 0.148:
            continue
        c[1] = np.median(door[:, 1])
        c[0] = center(door[:, 0], 0.005)
        e = abs(w[0] - 0.231)
        choices.append((e, c, pk, w[0], len(door)))
    e, c, h, w, n = _best(choices, "microwave front")
    return _features(z, c, aux=h, extra=(w, 0.0), q=min(1.0, n / 700.0) * np.exp(-23 * e))


def _bin(xyz, valid, z):
    """Isolate the upper lip, distinguish circular and rectangular rims."""
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    options = []
    # The lower shell can merge with the forearm, away from the rim.
    zone = valid & (abs(x) < 0.306) & (y > -0.302) & (y < 0.06) & (h > 0.093) & (h < 0.157)
    for reg in components(zone, 90):
        p = xyz[reg].astype(float) - [0.0, 0.0, z]
        pk = np.quantile(p[:, 2], 0.994)
        rim = p[p[:, 2] > pk - 0.004, :2]
        if len(rim) < 30:
            continue
        c, w = _extent(rim)
        if not (0.025 < abs(c[0]) < 0.242 and -0.245 < c[1] < -0.008):
            continue
        if min(w) < 0.047 or max(w) > 0.202:
            continue
        rad = np.linalg.norm(rim - c, axis=1)
        r0, r1, r2 = np.quantile(rad, [0.1, 0.5, 0.9])
        from .geo import square

        mid, a, u, v = square(rim)
        flat = (r2 - r0) > 0.0062
        if flat:
            c = mid
            # Canonicalize under square symmetry only for faceted rims.
        else:
            a = 0.0
        score = abs(u - v) + 0.2 * abs(pk - 0.125)
        options.append((score, c, a, pk, r1, r2 - r0, len(rim)))
    e, c, a, h, r, span, count = _best(options, "bin rim")
    return _features(
        z,
        c,
        a,
        side=int(c[0] > 0),
        aux=h,
        extra=(r, span),
        q=min(1.0, count / 100.0) * np.exp(-20 * e),
    )


def height_code(xyz, valid, z, c, yaw, L):
    # Twelve four-bit heights along the principal axis, packed as 3 int16s.
    # Keep the direction so the neck is not confused with the base.
    roi = valid & (np.sum((xyz[:, :, :2] - c) ** 2, axis=-1) < 0.2**2)
    u, v = ((xyz[roi, :2] - c) @ rot(yaw)).T
    h = xyz[roi, 2] - z
    ok = (abs(v) < 0.044) & (abs(u) < L * 0.53) & (h > 0.003) & (h < 0.112)
    heights = []
    for x in (np.arange(12) + 0.5) / 12 - 0.5:
        p = h[ok & (abs(u - L * x) < 0.05 * L)]
        y = np.quantile(p, 0.94) if len(p) >= 6 else 0.0
        heights.append(np.clip(np.rint(np.rint(y * 500.0) / 4.0), 0.0, 15.0))
    words = np.asarray(heights).reshape(3, 4) @ np.array([1, 16, 256, 4096])
    return (words - 32768.0) / 20000.0


def neck_offsets(A, ids, f, exclude):
    def unpack(x):
        code = np.rint(x[:, 3:6] * 20000).astype(np.int64) + 32768
        return (((code[:, :, None] >> (4 * np.arange(4))) & 15) * 8.0).reshape(len(x), 12)

    profiles = unpack(A)
    p = unpack(f[None])[0]
    # Both axial directions are possible. Position and silhouette
    # enter different metrics, so motion reach cannot bias neck alignment.
    size = (
        0.016 * np.minimum(((A[:, 8] - f[8]) * 1000.0) ** 2, 900.0)
        + 0.52 * ((A[:, 11] - f[11]) * 1000.0) ** 2
    )
    cost = np.stack(
        [
            np.mean(np.minimum((r - p) ** 2, 324.0), axis=1) + size
            for r in (profiles, profiles[:, ::-1])
        ]
    )
    sign = 1.0 - 2.0 * np.argmin(cost, axis=0)
    d = cost.min(axis=0)
    keep = [j for j in np.argsort(d) if ids[j] != exclude][:4]
    out = f.copy()
    if not keep or d[keep[0]] > 58.0:
        return None
    else:
        wt = (d[keep] + 6.0) ** (-1.6)
        out[9] = float(np.clip(np.average(A[keep, 9] * sign[keep], weights=wt), -0.026, 0.026))
    return out


def wrist_offset(k):
    return np.array([-0.012, 0.001]) if k == 0 else np.array([-0.001, 0.0])


def _long(task, xyz, valid, z):
    # Top ridge alignment remains well constrained under occlusion of one side.
    options = []
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    zone = valid & (abs(x) < 0.368) & (y > -0.335) & (y < 0.223) & (h > 0.003) & (h < 0.109)
    groups = (xyz[m].astype(np.float64) - [0.0, 0.0, z] for m in components(zone, 180))
    for p in groups:
        h = p[:, 2]
        pk = np.quantile(h, 0.989)
        xy = p[:, :2]
        a = _axis(xy)
        c, (length, width) = _extent(xy @ rot(a), 0.004)
        if length < 0.115 or width > 0.162 or length < 2.0 * width or pk < 0.014:
            continue
        top = xy[h > pk - 0.005]
        if len(top) > 45:
            tilt = _axis(top)
            if abs(wrap(tilt - a)) < 0.17 and np.ptp((top @ rot(a))[:, 0]) > length * 0.31:
                a = tilt
        c, (length, width) = _extent(xy @ rot(a), 0.003)
        if len(top) > 38:
            # A cylindrical cross section peaks on the centreline.
            c[1] = np.median((top @ rot(a))[:, 1])
        a, c = _cylinder(p, pk, a, c)
        center = rot(a) @ c
        x, y = center
        if not (
            abs(x) < 0.285 and -0.21 < y < 0.12 and 0.14 < length < 0.34 and 0.043 < pk < 0.106
        ):
            continue
        e = abs(length - 0.24) * 0.25 + abs(width - 0.063) * 0.5 + abs(pk - 0.065) * 0.7
        options.append((e, center, a, length, width, pk, len(p)))
    e, c, a, L, W, H, n = _best(options, task)
    words = height_code(xyz, valid, z, c, a, L)
    return _features(
        z,
        c,
        a,
        side=int(c[0] > 0),
        aux=L,
        p2=words[:2],
        yaw2=words[2],
        extra=(W, H),
        q=min(1.0, n / 450.0, np.exp(-10 * max(0.0, e - 0.045))),
    )


def _laptop_edge(p, a, c, width, h):
    # Fit front edge in equal width bins to remove perspective sampling bias.
    select = p[:, 2] > h - 0.014
    uv = (p[select, :2] - c) @ rot(a)
    u, v = uv.T
    visible = (v > -0.03) & (v < 0.15)
    u, v = u[visible], v[visible]
    bins = np.floor(20 * (u / width + 0.5)).astype(int)
    edge = np.asarray(
        [
            (np.mean(u[bins == k]), np.min(v[bins == k]))
            for k in range(1, 19)
            if np.sum(bins == k) >= 3
        ]
    )
    if len(edge) < 9:
        return a
    slope, y0 = np.polyfit(edge[:, 0], edge[:, 1], 1)
    keep = np.abs(edge[:, 1] - slope * edge[:, 0] - y0) < 0.0023
    if keep.sum() < 8:
        return a
    slope, y0 = np.polyfit(edge[keep, 0], edge[keep, 1], 1)
    return a + np.arctan(slope) if abs(slope) < 0.07 else a


def _rigid(task, xyz, valid, z):
    # A planar lid or rim gives a more reproducible origin than the full
    # point cloud, whose centroid changes when the far face is occluded.
    bounds = (-0.39, 0.39, -0.381, 0.381, 0.005, 0.32)
    options = []
    for p in _regions(xyz, valid, z, bounds, 180):
        h = p[:, 2]
        pk = np.quantile(h, 0.994)
        if pk < 0.025:
            continue
        top = p[h > pk - 0.009, :2]
        if len(top) < 15:
            continue
        c, w = _extent(top)
        if task == LAPTOP:
            # The direction to the opposite edge disambiguates both sides.
            a = _axis(top)
            uv = top @ rot(a)
            mid, dim = _extent(uv, 0.004)
            if dim[0] < 0.104:
                continue
            c = rot(a) @ mid
            body = np.median(p[:, :2], axis=0)
            if ((body - c) @ rot(a))[1] < 0:
                a += np.pi
            a = _laptop_edge(p, wrap(a, 2 * np.pi), c, dim[0], pk)
            options.append((-len(p), c, a, pk, dim[0], dim[1], int(a >= 0), len(top)))
    _, c, a, H, L, W, side, n = _best(options, task)
    return _features(z, c, a, side=side, aux=H, extra=(L, W), q=min(1.0, n / 65.0))


def encode(task, xyz, valid, rgb, z):
    if not np.isfinite(z):
        raise ValueError("table unavailable")
    if task == MIC:
        return _microphone(xyz, valid, z)
    if task in (DUAL, DIVERSE, BOX, DUST, CAN):
        return _upright(task, xyz, valid, z)
    if task == ROLLER:
        return _roller(xyz, valid, z)
    if task == BIN:
        return _bin(xyz, valid, z)
    if task == OVEN:
        return _oven(xyz, valid, z)
    if task in (SHAKE, SHAKE_H):
        return _long(task, xyz, valid, z)
    if task == LAPTOP:
        return _rigid(task, xyz, valid, z)
    raise ValueError(task)


def _closed(q, k):
    g = q[:, 7 * k + 6]
    return np.flatnonzero(np.diff((g < 0.38).astype(np.int8), prepend=0) > 0)


def _release(q, k, i):
    g = q[:, 7 * k + 6]
    v = np.flatnonzero(g[i:] > 0.72)
    return min(len(q) - 1, int(i + v[0])) if len(v) else len(q) - 1


def refine(task, f, q, s):
    # Training observations and gripper commands only.
    out = f.copy()
    if task == DIVERSE:
        from .kin import quat_to_matrix

        for k in (0, 1):
            i = int(_closed(q, k)[0])
            anchor = s[min(i, len(s) - 1), 14 * k : 14 * k + 7]
            tip = anchor[:3] + 0.127 * quat_to_matrix(anchor[3:])[:, 0]
            band = tip[2] - out[6]
            out[13 + k] = 1.0 if band < 0.092 else (-1.0 if band > 0.149 else 0.0)
    if task in (SHAKE, SHAKE_H, CAN, MIC, BIN, LAPTOP, OVEN):
        c = [min(_closed(q, k), default=len(q)) for k in (0, 1)]
        if min(c) < len(q):
            out[7] = float(c[1] < c[0])
        elif task in (OVEN, LAPTOP):
            out[7] = float(np.ptp(q[:, 7:13], axis=0).max() > np.ptp(q[:, :6], axis=0).max())
    if task in (SHAKE, SHAKE_H):
        from .prims import arms
        from .kin import quat_to_matrix

        k = int(out[7])
        i = int(_closed(q, k)[0])
        anchor = arms()[k].fk(q[i : i + 1, 7 * k : 7 * k + 6])[0]
        pt = anchor[:3] + 0.132 * quat_to_matrix(anchor[3:])[:, 0]
        out[9] = float((pt[:2] - out[:2] - wrist_offset(k)) @ rot(out[2])[:, 0])
    if task == DUST:
        nright = len(_closed(q, 1))
        if len(_closed(q, 0)) != 3 or not 0 <= nright <= 3:
            raise ValueError("invalid training grip sequence")
        if nright != 3 - int(round(out[8])):
            raise ValueError("disagreement on bottle count")
        from .kin import quat_to_matrix

        # Verify that each pick in the training trace still addresses the
        # measured initial bottle. Exclude a moved or fallen object.
        nl = 3 - nright
        for j, off in enumerate((0, 3, 10)):
            k = int(j >= nl)
            i = int(_closed(q, k)[j - nl if k else j])
            st = s[min(i, len(s) - 1), 14 * k : 14 * k + 7]
            axis = quat_to_matrix(st[3:7])[:, 0]
            cp = st[:3] + 0.118 * axis + np.array([0.001 if k else 0.012, 0.0, 0.0])
            if np.linalg.norm(cp[:2] - f[off : off + 2]) > 0.033 or cp[2] < f[6] + 0.025:
                raise ValueError("bottle moved before grasp")
            out[12 + j] = 0.041 * float(cp[2] - f[6] - 0.06 * k > 0.102)
    return out


def distance(task, A, f):
    e = A - f
    r = np.sum(e[:, :2] ** 2, axis=1)
    p = np.sum(e[:, 3:5] ** 2, axis=1)
    a = wrap(e[:, 2])
    wrong = e[:, 7] ** 2
    if task in BOTH:
        # Cap height is censored when a tall bottle leaves the field of view.
        d = r + p + 2 * (e[:, 11] ** 2 + e[:, 12] ** 2)
        if task != DUAL:
            d += 0.55 * (e[:, 8] ** 2 + e[:, 10] ** 2)
        if task == BOX:
            d += 0.5 * e[:, 14] ** 2 + 2 * e[:, 15] ** 2
        if task == DIVERSE:
            for j in [13, 14]:
                penalty = 0.065 if f[j] == 1.0 else (0.023 if f[j] == -1.0 else 0.004)
                d += penalty * (e[:, j] != 0.0)
    elif task == DUST:
        d = (
            0.65 * (r + p + np.sum(e[:, 10:12] ** 2, axis=1))
            + e[:, 8] ** 2
            + 3.0 * np.sum(e[:, 12:15] ** 2, axis=1)
        )
    elif task == MIC:
        # Different shaft lengths require different shared transfer poses.
        d = r + wrong + e[:, 12] ** 2 + 2 * e[:, 8] ** 2
    elif task == CAN:
        d = r + wrong + 5 * e[:, 8] ** 2 + 1.5 * e[:, 10] ** 2
    elif task in (SHAKE, SHAKE_H, ROLLER):
        d = r + wrong + (0.112 * a) ** 2 + (0.95 * e[:, 8]) ** 2 + (2.25 * e[:, 11]) ** 2
    elif task == OVEN:
        d = r + wrong + (3 * e[:, 8]) ** 2 + 0.05 * e[:, 10] ** 2
    elif task == LAPTOP:
        d = (
            r
            + wrong
            + (0.19 * wrap(e[:, 2], 2 * np.pi)) ** 2
            + 12 * e[:, 8] ** 2
            + 3 * e[:, 10] ** 2
        )
        d += 0.010 * ((A[:, 8] < 0.068) != (f[8] < 0.068))
    elif task == BIN:
        # Separate near-circular lips from square rims and preserve radius.
        d = r + wrong + (0.118 * wrap(a, np.pi / 2)) ** 2 + 10 * e[:, 8] ** 2 + 55 * e[:, 10] ** 2
        d += 0.026 * ((A[:, 11] > 0.0062) != (f[11] > 0.0062))
    else:
        raise ValueError(task)
    return d + (0.03 * (1 - A[:, -1])) ** 2


def target(task, k, demo, scene, anchor, q):
    from .prims import phase
    from .family_core import warp

    n = len(q)
    src, dst = demo, scene
    dz = dst[6] - src[6]
    side = int(round(src[7]))
    closed = _closed(q, k)
    if task == DUST:
        # Give and receive at a common world XY. The observed grasp band
        # changes both heights in unison until the right hand has released.
        nl = int(round(src[8]))
        parts = []
        offset = np.zeros(n)
        seq = range(nl, 3) if k else range(nl)
        for t, j in enumerate(seq):
            i = int(closed[t])
            end = _release(q, k, i)
            j0 = (0, 3, 10)[j]
            start = 5 if t == 0 else _release(q, k, int(closed[t - 1])) + 9
            up = phase(n, max(start, i - 72), i - 21)
            move = phase(n, i + 19, max(i + 34, end - (42 if k else 14)))
            w = up * (1 - move)
            parts.append((w, src[j0 : j0 + 2], dst[j0 : j0 + 2], 0.0))
            height = dst[12 + j] - src[12 + j]
            offset += w * dz
            if k:
                offset += height * up * (1 - phase(n, end + 5, end + 39))
            else:
                offset += height * w
        if k == 0:
            for j in range(nl, 3):
                i = int(closed[j])
                end = _release(q, k, i)
                height = dst[12 + j] - src[12 + j]
                offset += (
                    height
                    * phase(n, i - 52, i - 17)
                    * (1 - phase(n, i + 27, max(i + 39, end - 14)))
                )
        return warp(anchor, parts, offset) if parts or np.any(offset) else None
    if task not in (*BOTH, ROLLER) and k != side:
        if task == BIN and k == 0 and side == 1:
            i = int(closed[0])
            w = phase(n, i - 52, i - 21) * (1 - phase(n, i + 20, i + 63))
            return warp(anchor, [], (dz + dst[8] - src[8]) * w)
        return None
    if len(closed):
        i = int(closed[0])
    elif task in (OVEN, LAPTOP):
        i = min(n - 1, max(40, int(0.55 * n)))
    else:
        raise ValueError("no grasp event")
    up = phase(n, 6, max(17, i - 21))
    da = wrap(dst[2] - src[2])
    if task in BOTH:
        off = 3 * k
        h = 10 if k else 8
        # Keep both physical grasps stationary relative to their own bottle
        # through the initial lift. Then interpolate to the common destination.
        if task == BOX:
            end = _release(q, k, i)
            sw = phase(n, max(i + 22, end - 68), max(i + 32, end - 22))
            hold = 1 - phase(n, end + 15, end + 50)
            w = up * (1 - sw)
            v = sw * hold
            return warp(
                anchor,
                [
                    (w, src[off : off + 2], dst[off : off + 2], 0.0),
                    (v, src[13:15], dst[13:15], 0.0),
                ],
                (w + v) * dz,
            )
        w = up * (1 - phase(n, i + 20, max(i + 35, n - 11)))
        dh = 0.0 if task == DUAL else np.clip(dst[h] - src[h], -0.045, 0.045) * 0.32
        from .kin import quat_to_matrix

        destination = dst[off : off + 2].copy()
        if task == DIVERSE:
            # A clutter-cropped peak is a poor guide to grip height. Match
            # a stable band of the body below any visible narrow neck.
            p = anchor[i, :3] + 0.127 * quat_to_matrix(anchor[i, 3:])[:, 0]
            if dst[13 + k] or src[13 + k]:
                wanted = {1.0: 0.071, 0.0: 0.125, -1.0: 0.152}[dst[13 + k]]
                dh = wanted - (p[2] - src[6])
            origin = p[:2] - src[off : off + 2]
            prior = np.array([-0.009, 0.005]) if k else np.array([-0.007, 0.009])
            if dst[13 + k] != 0:
                ray = quat_to_matrix(anchor[i, 3:])[:2, 0]
                prior = wrist_offset(k) + (0.010 if k else 0.009) * ray
                destination += np.clip(prior - origin, -0.011, 0.011)
            elif np.linalg.norm(origin - prior) > 0.011:
                destination += prior - origin
        return warp(anchor, [(w, src[off : off + 2], destination, 0.0)], w * (dz + dh))
    if task == MIC:
        other = _closed(q, 1 - k)
        j = int(other[0]) if len(other) else _release(q, k, i)
        w = up * (1 - phase(n, i + 17, max(i + 32, j - 42)))
        return warp(anchor, [(w, src, dst, 0.0)], w * (dz + 0.45 * (dst[8] - src[8])))
    if task == CAN:
        j = _release(q, k, i)
        w = up * (1 - phase(n, i + 13, max(i + 25, j - 20)))
        return warp(anchor, [(w, src, dst, 0.0)], up * dz + w * 0.35 * (dst[8] - src[8]))
    if task in (SHAKE, SHAKE_H):
        w = up * (1 - phase(n, i + 20, i + 57))
        # The two wrist frames have distinct, repeatable horizontal offsets
        # in the demonstration coordinate system. Rotate about the grasp axis.
        off = wrist_offset(k)
        pickup = src[:2] + off
        goal = dst[:2] + off + rot(dst[2])[:, 0] * dst[9]
        return warp(anchor, [(w, pickup, goal, da)], w * (dz + 0.50 * (dst[11] - src[11])))
    if task == ROLLER:
        off = np.array([-0.012, 0.001]) if k == 0 else np.array([-0.001, 0.0])
        return warp(
            anchor, [(up, src[:2] + off, dst[:2] + off, da)], up * (dz + 0.5 * (dst[11] - src[11]))
        )
    if task in (LAPTOP, OVEN):
        if task == OVEN:
            da = 0.0
        return warp(anchor, [(up, src, dst, da)], up * (dz + dst[8] - src[8]))
    if task == BIN:
        end = _release(q, k, i) if k else min(n - 1, i + 80)
        sw = phase(n, i + 16, max(i + 26, end - 22))
        w = up * (1 - sw)
        vertical = up * (1 - phase(n, end + 15, end + 48)) if k else w
        off = np.array([-0.012, 0.001]) if k == 0 else np.array([-0.001, 0.0])
        # A round rim is yaw-invariant. The transport and second grasp must
        # both preserve its measured height relative to the support plane.
        return warp(
            anchor,
            [(w, src[:2] + off, dst[:2] + off, wrap(da, np.pi / 2))],
            (dz + dst[8] - src[8]) * vertical,
        )
    raise ValueError(task)
