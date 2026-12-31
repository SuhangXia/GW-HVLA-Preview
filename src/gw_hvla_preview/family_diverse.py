"""Rigid transfer with observed shape and support contact, no object identities."""

import numpy as np
from .geo import components, rot, wrap, square, center
from .prims import event, phase
from .family_core import warp

TASKS = [
    "hanging_mug",
    "place_dual_shoes",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_shoe",
    "put_object_cabinet",
    "scan_object",
]
MUG, DUAL, BASKET, SCALE, STAND, SHOE, CAB, SCAN = TASKS


def clusters(xyz, valid, z, lo=0.0035, hi=0.135, mask=True, minimum=65):
    x, y, h = np.moveaxis(xyz, -1, 0)
    fore = mask & valid & (h > z + lo) & (h < z + hi) & (abs(x) < 0.377) & (y > -0.29) & (y < 0.31)
    for reg in components(fore, minimum):
        p = np.array(xyz[reg], dtype=float)
        p[:, 2] -= z
        yield p


def axes(p):
    xy = p[:, :2]
    axis = np.linalg.eigh(np.cov(xy.T))[1][:, -1]
    a = wrap(np.arctan2(axis[1], axis[0]))
    U = rot(a)
    uv = xy @ U
    limits = np.quantile(uv, [0.007, 0.993], axis=0)
    L, W = limits[1] - limits[0]
    ctr = limits.mean(axis=0)
    c = ctr @ U.T
    h = np.quantile(p[:, 2], 0.992)
    return c, a, L, W, h, uv - ctr


def best(opts):
    if not opts:
        raise ValueError("unseen contact surface")
    return min(opts, key=lambda o: o[0])


def shoe(pieces, side):
    candidates = []
    for p in pieces:
        c, a, L, W, h, uv = axes(p)
        if not 0.096 < L < 0.245 or not 0.034 < W < 0.092 or not 0.046 < h < 0.116:
            continue
        if c[1] < -0.145 or c[1] > 0.095 or abs(c[0]) < 0.105 or abs(c[0]) > 0.34:
            continue
        if side and c[0] * side < 0.11:
            continue
        ends = [p[uv[:, 0] * s > L * 0.265, 2] for s in (-1, 1)]
        if min(map(len, ends)) < 12:
            continue
        hd = np.array([np.quantile(r, 0.88) for r in ends])
        # Use the high heel to disambiguate rotations separated by pi.
        if hd[0] > hd[1]:
            a = wrap(a + np.pi, 2 * np.pi)
        score = (
            0.5 * abs(L - 0.193)
            + abs(W - 0.061)
            + 0.45 * abs(h - 0.088)
            + max(0, 0.025 - abs(hd[1] - hd[0]))
        )
        if L < 0.172:
            # Restore the likely missing toe or heel on a truncated view.
            c = c + np.sign(c[0]) * np.sign(np.cos(a)) * rot(a)[:, 0] * min(
                0.026, (0.192 - L) * 0.48
            )
        candidates.append((score, c, a, L, W, h))
    return best(candidates)


def compact_object(p):
    c, a, L, W, h, uv = axes(p)
    if not (0.009 < h < 0.110 and 0.024 < L < 0.189 and 0.012 < W < 0.115):
        return None
    top = p[p[:, 2] > h - 0.0027, :2]
    if len(top) > 80 and len(top) > 0.19 * len(p):
        cc, alpha, w, d = square(top)
        w, d = max(w, d), min(w, d)
        if w > 0.63 * L and d > 0.52 * W and np.linalg.norm(cc - c) < 0.021:
            c = cc
            a = wrap(a + wrap(alpha - a, np.pi / 2))
            L, W = w, d
    if 0.044 < h < 0.078 and L < 0.110 and W > 0.050 and W / L > 0.68:
        # The button on a bell is a more stable center than its occluded rim.
        upper = p[p[:, 2] > h - 0.011]
        if len(upper) > 9 and np.ptp(upper[:, :2], axis=0).max() < 0.049:
            c = center(upper[:, :2])
            a = 0.0
    return c, a, L, W, h


def stand_or_scale(t, pieces):
    options = []
    for j, p in enumerate(pieces):
        c, a, L, W, h, uv = axes(p)
        if t == STAND:
            if abs(c[0]) > 0.102 or not -0.20 < c[1] < -0.053 or not 0.128 < L < 0.25 or h < 0.027:
                continue
            target = p[p[:, 2] > h - 0.0035]
            if len(target) < 100:
                continue
            cc = center(target[:, :2])
            cost = (
                0.22 * abs(L - 0.185)
                + 0.21 * abs(W - 0.114)
                + 0.2 * abs(c[1] + 0.125)
                + 0.32 * abs(h - 0.064)
            )
        else:
            if not (
                0.075 < L < 0.205
                and 0.065 < W < 0.165
                and 0.011 < h < 0.08
                and abs(c[0]) < 0.294
                and -0.24 < c[1] < 0.10
            ):
                continue
            target = p[p[:, 2] > h - 0.005]
            if len(target) < 24:
                continue
            cc = center(target[:, :2])
            if np.linalg.norm(cc - c) > 0.07:
                continue
            cost = (
                0.23 * abs(L - 0.14)
                + 0.35 * abs(W - 0.099)
                + max(0, 0.077 - np.max(np.ptp(target[:, :2], axis=0))) * 0.35
            )
        for l, s in enumerate(pieces):
            if j == l:
                continue
            g = compact_object(s)
            if g is None:
                continue
            u, b, U, V, H = g
            if t == STAND:
                if abs(u[0]) < 0.165 or abs(u[0]) > 0.32 or abs(u[1]) > 0.088:
                    continue
                e = (
                    abs(abs(u[0]) - 0.24) * 0.22
                    + abs(u[1]) * 0.19
                    + max(0.0, -np.sign(u[0]) * cc[0]) * 0.8
                )
            else:
                if (
                    abs(u[0]) > 0.272
                    or not -0.224 < u[1] < 0.071
                    or u[0] * c[0] < 0
                    or np.linalg.norm(u - c) < 0.114
                ):
                    continue
                if U > 0.151 or V > 0.102:
                    continue
                e = max(0.0, V - 0.069) * 1.21 + max(0.0, U - 0.121) * 0.50 + 0.15 * abs(H - 0.042)
            options.append((cost + e, g, cc, h))
    return best(options)


def scanner(pieces):
    objects = []
    tools = []
    opts = []
    for j, p in enumerate(pieces):
        c, a, L, W, h, uv = axes(p)
        if not 0.02 < abs(c[0]) < 0.30 or not -0.243 < c[1] < 0.05 or not 0.035 < h < 0.121:
            continue
        if 0.07 < L < 0.193 and 0.014 < W < 0.067 and -0.19 < c[1] < -0.008 and h < 0.1:
            if a < 0:
                a += np.pi
            u = rot(a)[:, 0]
            mid = p[:, :2] @ u
            front = np.quantile(mid, 0.997)
            cx = c + (front - 0.070 - c @ u) * u
            e = (
                0.52 * abs(L - 0.139)
                + 1.03 * abs(W - 0.036)
                + 1.4 * abs(h - 0.073)
                + max(0.0, 0.26 - abs(np.sin(a))) * 0.08
            )
            tools.append((e, j, cx, a, L, W, h))
        if 0.025 < L < 0.128 and 0.016 < W < 0.11:
            target = p[p[:, 2] > h - 0.0035]
            if len(target) < 60:
                target = p[p[:, 2] > h - 0.014]
            if len(target) < 30:
                continue
            m, az, w, d = square(target)
            if min(w, d) < 0.019:
                sub = p[p[:, 2] > h - 0.021]
                m, az, w, d = square(sub)
            if w < d:
                w, d = d, w
            if min(w, d) < 0.018 or w > 0.105:
                continue
            if np.linalg.norm(m - c) > 0.026:
                m = c
            err = 0.48 * abs(w - 0.071) + 0.42 * abs(d - 0.064) + 0.38 * abs(h - 0.072)
            objects.append((err, j, m, az, w, d, h))
    for e, i, m, a, w, d, h in objects:
        for ee, j, c, b, L, W, H in tools:
            if i == j or m[0] * c[0] > 0:
                continue
            opts.append((e + ee, m, a, w, d, h, c, b, L, W, H))
    return best(opts)


def basket_frame(xyz, valid, z):
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    band = valid & (abs(x) < 0.134) & (y > -0.16) & (y < 0.009) & (h > 0.149) & (h < 0.189)
    opts = []
    for r in components(band, 55):
        pts = xyz[r]
        c = center(pts[:, :2], 0.02)
        u = np.ptp(np.quantile(pts[:, :2], [0.01, 0.99], axis=0), axis=0)
        if u[0] < 0.055 or not -0.103 < c[1] < -0.037 or abs(c[0]) > 0.05:
            continue
        thick = np.ptp(np.quantile(pts[:, 1], [0.015, 0.985]))
        e = abs(abs(c[0]) - 0.020) + abs(c[1] + 0.065) * 0.4
        opts.append((e, c, 0.1747 if thick > 0.031 else 0.1727))
    return best(opts)


def others(t, xyz, valid, rgb, z, q, pieces):
    x, y, h = np.moveaxis(xyz, -1, 0)
    if t == SCAN:
        e, c, a, L, W, H, u, b, ll, ww, hh = scanner(pieces)
        q[:6] = [*c, a, *u, b]
        q[8] = H
        q[10:15] = [L, W, ll, ww, hh]
        q[7] = float(c[0] > 0)
        q[9] = 1 - q[7]
        q[-1] = np.exp(-12 * e)
    elif t == BASKET:
        er, u, hb = basket_frame(xyz, valid, z)
        opts = []
        for p in pieces:
            g = compact_object(p)
            if g is None:
                continue
            c, a, L, W, H = g
            if c[0] * u[0] >= 0 or not 0.164 < abs(c[0]) < 0.297 or abs(c[1]) > 0.148 or H > 0.089:
                continue
            err = (
                0.67 * abs(abs(c[0]) - 0.223)
                + 0.19 * abs(c[1])
                + 0.43 * abs(H - 0.034)
                + 0.33 * abs(L - 0.095)
                + 0.27 * abs(W - 0.05)
            )
            opts.append((err, g))
        e, (c, a, L, W, H) = best(opts)
        q[:6] = [*c, a, *u, hb]
        q[8] = H
        q[10:12] = [L, W]
        q[7] = float(c[0] > 0)
        q[9] = 1 - q[7]
        q[-1] = np.exp(-10 * (er + e))
    else:
        return remaining(t, xyz, valid, rgb, z, q, pieces)
    return q


def cup_frame(pieces):
    opts = []
    for p in pieces:
        if len(p) < 500:
            continue
        h = np.quantile(p[:, 2], 0.996)
        if not 0.068 < h < 0.13:
            continue
        upper = p[p[:, 2] > h - 0.004, :2]
        if len(upper) < 60:
            continue
        c = center(upper)
        if not -0.289 < c[0] < -0.07 or abs(c[1]) > 0.099:
            continue
        for _ in range(5):
            r = np.linalg.norm(upper - c, axis=1)
            P = upper[np.abs(r - np.median(r)) < 0.008]
            if len(P) < 36:
                break
            c = np.linalg.lstsq(np.c_[P * 2, np.ones(len(P))], (P**2).sum(1), rcond=None)[0][:2]
        if len(P) < 36:
            continue
        radius = np.median(r)
        if not 0.028 < radius < 0.064:
            continue
        v = p[:, :2] - c
        dist = np.linalg.norm(v, axis=1)
        handle = v[dist >= np.quantile(dist, 0.97)]
        delta = np.median(handle, axis=0)
        arm = np.linalg.norm(delta)
        if not 0.008 < arm - radius < 0.057:
            continue
        a = np.arctan2(delta[1], delta[0])
        dev = np.median(abs(r - radius))
        err = (
            dev * 3
            + abs(h - 0.093) * 0.40
            + abs(arm - radius - 0.031) * 0.45
            + np.median(np.linalg.norm(handle - delta, axis=1))
        )
        opts.append((err, c, a, h, 2 * radius, arm - radius))
    return best(opts)


def rack_frame(xyz, valid, z):
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    keep = valid & (x > 0.018) & (x < 0.39) & (y > 0.029) & (y < 0.27)
    opts = []
    for r in components(keep & (h > 0.033) & (h < 0.106), 100):
        p = xyz[r, :2]
        c = center(p)
        w, l = np.ptp(p, axis=0)
        if w > 0.049 or l > 0.046 or not 0.082 < c[0] < 0.324 or not 0.11 < c[1] < 0.195:
            continue
        cap = (abs(x - c[0]) < 0.087) & (abs(y - c[1]) < 0.088)
        u = xyz[keep & cap & (h > 0.0039) & (h < 0.013), :2]
        if len(u) < 280:
            continue
        b, a, L, W = square(u)
        if not 0.08 < min(L, W) or max(L, W) > 0.138:
            continue
        a = wrap(a + 0.9, np.pi / 2) - 0.9
        if not -1.21 < a < -0.63:
            continue
        tip = xyz[keep & cap & (h > 0.117) & (h < 0.206), :2] - b
        if len(tip) < 35:
            continue
        u = np.linalg.norm(tip, axis=1)
        if np.quantile(u, 0.94) < 0.043:
            continue
        v = np.mean(tip[u > np.quantile(u, 0.88)], axis=0)
        mismatch = abs(wrap(np.arctan2(v[1], v[0]) - a + np.pi / 2, 2 * np.pi))
        err = abs(L - 0.109) + abs(W - 0.109) + 0.037 * mismatch + np.linalg.norm(c - b)
        opts.append((err, b, a))
    return best(opts)


def cabinet_frame(xyz, valid, z, pieces):
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    face = valid & (abs(x) < 0.188) & (y > -0.009) & (y < 0.095) & (h > 0.062) & (h < 0.179)
    handles = []
    for reg in components(face, 450):
        u = xyz[reg, :2]
        c = center(u)
        wh = np.ptp(np.quantile(u, [0.004, 0.996], axis=0), axis=0)
        if 0.165 < wh[0] < 0.258 and wh[1] < 0.032 and abs(c[0]) < 0.074:
            handles.append((abs(wh[0] - 0.228) + abs(c[1] - 0.037), c))
    eb, b = best(handles)
    opts = []
    for p in pieces:
        if len(p) < 100:
            continue
        g = compact_object(p)
        if g is None:
            continue
        c, a, L, W, h = g
        if not 0.183 < abs(c[0]) < 0.346 or not -0.23 < c[1] < -0.074 or W > 0.097 or h > 0.095:
            continue
        if L > 0.148 or W < 0.018 or (L < 0.045 and W < 0.03):
            continue
        err = (
            0.135 * abs(abs(c[0]) - 0.254)
            + 0.163 * abs(c[1] + 0.15)
            + 0.25 * abs(W - 0.055)
            + max(0.042 - W, 0) * 0.48
        )
        opts.append((err + eb, c, a, h, L, W, b, 0.0))
    return best(opts)


def remaining(t, xyz, valid, rgb, z, q, pieces):
    if t == MUG:
        e, c, a, H, L, W = cup_frame(pieces)
        u, r, b = rack_frame(xyz, valid, z)
        e += u
    elif t == CAB:
        e, c, a, H, L, W, r, b = cabinet_frame(xyz, valid, z, pieces)
    else:
        raise ValueError(t)
    q[:6] = [*c, a, *r, b]
    q[8] = H
    q[10:12] = [L, W]
    q[7] = float(c[0] > 0)
    q[9] = 1 - q[7]
    q[-1] = np.exp(-12 * e)
    return q


def encode(t, xyz, valid, rgb, z):
    x, y, h = np.moveaxis(xyz, -1, 0)
    q = np.zeros(18, dtype=float)
    q[6] = z
    pieces = list(clusters(xyz, valid, z))
    if t in (SHOE, DUAL):
        if t == DUAL:
            pieces = list(clusters(xyz, valid, z, 0.005, 0.101, ((abs(x) > 0.132) | (y > -0.032))))
        e, c, a, L, W, H = shoe(pieces, 0 if t == SHOE else -1)
        q[:3] = [*c, a]
        q[7] = float(c[0] > 0)
        q[8] = H
        q[10:12] = [L, W]
        q[-1] = np.exp(-11 * e)
        if t == DUAL:
            e, c, a, L, W, H = shoe(pieces, 1)
            q[3:6] = [*c, a]
            q[9] = 1
            q[12:15] = [L, W, H]
            q[-1] = min(q[-1], np.exp(-11 * e))
    elif t in (SCALE, STAND):
        e, g, u, h0 = stand_or_scale(t, pieces)
        c, a, L, W, H = g
        q[:6] = [*c, a, *u, h0]
        q[7] = float(c[0] > 0)
        q[8] = H
        q[10:12] = [L, W]
        q[-1] = np.exp(-14 * e)
    else:
        return others(t, xyz, valid, rgb, z, q, pieces)
    return q


def dist_bearing(a, b, both=True):
    return wrap(a - b, np.pi * 2 if both else np.pi)


def distance(t, A, f):
    err = A - f
    r = np.sum(err[:, :2] ** 2, axis=1)
    u = np.sum(err[:, 3:5] ** 2, axis=1)
    da = dist_bearing(A[:, 2], f[2], t in (SHOE, DUAL, MUG))
    db = dist_bearing(A[:, 5], f[5], t in (DUAL, MUG, SCAN))
    if t == SCAN:
        da = wrap(da, np.pi / 2)
    side = err[:, 7] ** 2
    dim = err[:, 8] ** 2 * 10.0 + err[:, 10] ** 2 * 1.65 + err[:, 11] ** 2 * 5.2
    if t == SHOE:
        v = r + side + dim + (0.113 * da) ** 2
    elif t == DUAL:
        v = r + u + dim + (0.104 * da) ** 2 + (0.106 * db) ** 2
    elif t == CAB:
        # A mismatch between short square items and elongated flat items
        # changes both the fingertip separation and the offset of the pinch.
        v = (
            side
            + 0.51 * r
            + 0.55 * u
            + dim * 2.0
            + (0.064 * da) ** 2
            + 11 * err[:, 10] ** 2
            + 2.4 * err[:, 11] ** 2
        )
    elif t in (SCALE, STAND):
        v = side + r + u * 0.54 + dim * 2.0 + (0.099 * da) ** 2 + err[:, 5] ** 2 * 1.6
    elif t == BASKET:
        v = (
            side
            + r
            + u * 3.0
            + dim
            + (0.11 * da) ** 2
            + 0.065 * ((A[:, 5] > 0.17365) != (f[5] > 0.17365))
        )
        v += 0.042 * ((A[:, 8] > 0.029) != (f[8] > 0.029)) + (0.5 * err[:, 15]) ** 2
    elif t == SCAN:
        v = side + r + u + dim + (0.12 * da) ** 2 + (0.105 * db) ** 2 + err[:, 14] ** 2 * 3.0
    elif t == MUG:
        # Rigid transfer preserves a pose, but changing the rim shape
        # changes the hand-to-handle transform through TWO contacts.
        # Use rim dimensions for matching. A partly occluded handle can
        # give a large length error even for an identical body.
        geom = err[:, 8] ** 2 + err[:, 10] ** 2
        v = (
            0.32 * r
            + 0.38 * u
            + np.minimum((0.27 * da) ** 2, 0.135**2)
            + (0.044 * da) ** 2
            + (0.077 * db) ** 2
            + (0.95 * err[:, 11]) ** 2
            + 27.0 * geom
            + 0.034 * (geom > 0.0035**2)
        )
    else:
        raise ValueError(t)
    return (np.sqrt(v) + 0.012 * (1 - np.clip(A[:, -1], 0.0, 1.0))) ** 2


def refine(t, f, q, s):
    ev = [event(q, k) for k in [0, 1]]
    k = int(min(ev[0], default=9999) > min(ev[1], default=9999))
    if t not in (DUAL, SCAN, MUG) and int(f[7]) != k:
        raise ValueError("object did not match active arm")
    if t in (SHOE, DUAL, STAND, SCALE, CAB, BASKET) and len(ev[k]) < 2:
        raise ValueError("incomplete grasp")
    if t in (DUAL, SCAN, MUG, CAB, BASKET) and not len(ev[1 - k]):
        raise ValueError("no second interaction")
    if t == MUG and any(len(e) < 2 for e in ev):
        raise ValueError("no regrasp")
    if t == BASKET:
        from .prims import arms

        j = 1 - k
        axis = arms()[j].fk(q[ev[j][0] : ev[j][0] + 1, 7 * j : 7 * j + 6])[0]
        f[15] = max(0.0, np.linalg.norm(axis[:2] - f[3:5]) - 0.013) * 5.0
    if f[-1] < 0.23:
        raise ValueError("uncertain match")
    return f


def target(t, k, d, f, anchor, q):
    a = int(d[7])
    ev = event(q, k)
    n = len(q)
    if not len(ev):
        return None
    dz = f[6] - d[6]
    first = ev[0]
    w = phase(n, max(4, first - 52), first - 18)
    da = dist_bearing(f[2], d[2], t in (SHOE, DUAL, MUG))
    if t in (SHOE, DUAL):
        if t == SHOE and k != a:
            return None
        off = 3 if t == DUAL and k else 0
        da = dist_bearing(f[off + 2], d[off + 2])
        i, j = ev[:2]
        move = phase(n, i + 22, min(j - 24, i + 66))
        v = w * (1 - move)
        zh = f[8 + 2 * off] - d[8 + 2 * off]
        z = w * dz * (1 - phase(n, j + 13, j + 46)) + 0.62 * zh * v
        return warp(anchor, [(v, d[off : off + 2], f[off : off + 2], da)], z)
    if t in (SCALE, STAND, CAB, BASKET):
        if k != a:
            if t not in (BASKET, CAB):
                return None
            return warp(anchor, [(w, d[3:5], f[3:5], 0.0)], dz * w)
        i, j = ev[:2]
        start = i + 22
        if t == CAB:
            start = max(start, event(q, 1 - a)[0] + 40)
        move = phase(n, start, j - 22)
        v = w * (1 - move)
        u = move
        if t == BASKET:
            u = u * (1 - phase(n, j + 18, j + 54))
        h = np.clip(f[8] - d[8], -0.035, 0.035)
        z = dz * (v + u) + h * (0.77 if t == BASKET else 0.51) * v
        if t in (STAND, SCALE):
            z += u * (f[5] - d[5] + 0.57 * h)
        g = warp(anchor, [(v, d[:2], f[:2], da), (u, d[3:5], f[3:5], 0.0)], z)
        if t == BASKET and f[8] > 0.03:
            # Centre the transport over an open half of the basket. Use
            # the predicted centre of the held object rather than wrist XY.
            from .kin import quat_to_matrix

            c = np.r_[f[:2], f[6] + 0.5 * f[8]]
            rotm = quat_to_matrix(g[:, 3:])
            held = g[j, :3] + rotm[j] @ rotm[i].T @ (c - g[i, :3])
            delta = held[:2] - f[3:5]
            to = np.array(
                [
                    np.clip(delta[0], -0.009, 0.009),
                    np.copysign(np.clip(abs(delta[1]), 0.055, 0.064), delta[1]),
                ]
            )
            g[:, :2] += u[:, None] * np.clip(to - delta, -0.018, 0.018)
            g[:, 2] += 0.015 * phase(n, j - 33, j - 15) * (1.0 - phase(n, j + 19, j + 49))
        return g
    if t == MUG:
        i, j = ev[:2]
        move = phase(n, i + 21, j - 22)
        if k == 0:
            v = w * (1 - move)
            z = w * (dz + f[8] - d[8]) * (1 - phase(n, j + 14, j + 50))
            # Match the observed rim radius at contact and maintain its offset
            # during release at the intermediate tabletop.
            from .kin import quat_to_matrix

            h = warp(anchor, [(v, d[:2], f[:2], da)], z)
            u = -quat_to_matrix(h[:, 3:])[:, :2, 1]
            h[:, :2] += u * ((f[10] - d[10]) * 0.5 * w * (1 - phase(n, j + 14, j + 50)))[:, None]
            return h
        v = move
        z = w * dz + (f[8] - d[8]) * (w - 1.46 * v)
        # Retain some vertical lead above the slanted peg at low supports.
        z += v * np.clip(-dz - 0.013, 0.0, 0.010) * 0.60
        # Track the inferred handle through both grasp transforms. Its
        # final placement depends on the error at the first release too.
        from .prims import arms
        from .kin import quat_to_matrix

        g = warp(anchor, [(v, d[3:5], f[3:5], wrap(f[5] - d[5], np.pi * 2))], z)
        left = target(t, 0, d, f, arms()[0].fk(q[:, :6]), q)
        handle = np.r_[f[:2] + rot(f[2])[:, 0] * (0.5 * f[10] + 0.5 * f[11]), f[6] + 0.55 * f[8]]
        for hand, pose in enumerate([left, g]):
            b, e = event(q, hand)[:2]
            rb, re = quat_to_matrix(pose[[b, e], 3:])
            handle = pose[e, :3] + re @ rb.T @ (handle - pose[b, :3])
        basis = rot(f[5])
        err = basis.T @ (handle[:2] - f[3:5]) - [0.0, -0.041]
        corr = np.clip(np.sign(err) * np.maximum(abs(err) - 0.005, 0.0) * 0.85, -0.009, 0.009)
        g[:, :2] -= v[:, None] * (basis @ corr)
        g[:, 2] += 0.009 * phase(n, j - 39, j - 23) * (1.0 - 0.72 * phase(n, j - 17, j - 9))
        return g
    if t == SCAN:
        off = 0 if k == a else 3
        i = ev[0]
        v = w * (1 - phase(n, i + 21, min(n - 6, i + 75)))
        b = dist_bearing(f[off + 2], d[off + 2], bool(off)) if off else wrap(f[2] - d[2], np.pi / 2)
        return warp(anchor, [(v, d[off : off + 2], f[off : off + 2], b)], v * dz)
    return None


def finish(t, path, f):
    if t == MUG:
        # Decelerate the tilted handle before crossing the peg. Retain all
        # opening commands after alignment and keep the original jaw rate.
        i, j = event(path, 1)[:2]
        first = max(i + 14, j - 54)
        last = j - 10
        if last > first:
            span = np.arange(first, last + 1)
            tau = np.linspace(first, last, int(np.ceil((last - first) * 1.4)) + 1)
            slow = np.stack([np.interp(tau, span, v) for v in path[first : last + 1].T], axis=1)
            path = np.concatenate([path[:first], slow, path[last + 1 :]])
    n = 8
    end = path[-1:].repeat(n, axis=0)
    for k in [6, 13]:
        if end[0, k] > 0.56:
            end[:, k] = np.linspace(end[0, k], 1.0, n + 1)[1:]
    return np.r_[path, end]
