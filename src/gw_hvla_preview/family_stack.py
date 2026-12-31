"""Observation-only contact frames for the stacking, ordering, and food tasks.

The descriptor carries three role-ordered planar frames, their measured heights
and widths, and a table plane. Poses and shape parameters are metric. A policy
can abstain before control when the measured geometry is ambiguous.
"""

import numpy as np
from .geo import wrap, components, square
from .prims import phase, event
from .kin import quat_to_matrix

TASKS = [
    "stack_blocks_three",
    "stack_bowls_two",
    "stack_bowls_three",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_container_plate",
]
STACK, B2, B3, RGB, SIZE, LEFT, RIGHT, BASKET, SKILLET, TRAY, PLATE = TASKS
_BLOCKS = (STACK, RGB, SIZE)
_BOWLS = (B2, B3)
_MULTI = _BLOCKS + _BOWLS
_POS = (0, 3, 10)
_ARM = (7, 9, 13)
_H = (8, 14, 15)


def _pack(rows, z, confidence):
    # Rows are (x,y,yaw,height,width,length). Z and arm slots follow family_core.
    a = np.zeros(23, dtype=np.float64)
    a[6] = z
    for j, (x, y, yaw, h, w, d) in enumerate(rows):
        i = _POS[j]
        a[i : i + 3] = (x, y, yaw)
        a[_ARM[j]] = float(x > 0)
        a[_H[j]] = h
        a[16 + j] = w
        a[19 + j] = d
    a[-1] = np.clip(confidence, 0.0, 1.0)
    if not np.isfinite(a).all():
        raise ValueError("invalid support geometry")
    return a


def _square_top(p, nominal=None):
    # Horizontal depth support, robust to coloured strips on a vertical face.
    h = np.quantile(p[:, 2], 0.97)
    keep = np.abs(p[:, 2] - h) < 0.0016
    if keep.sum() < 40:
        raise ValueError("insufficient top support")
    h = np.median(p[keep, 2])
    top = p[np.abs(p[:, 2] - h) < 0.001]
    if len(top) < 35:
        raise ValueError("insufficient plane")
    mean, a, w, d = square(top)
    # Project points to the best two edges. A percentile support correction is
    # symmetric and nearly independent of the depth image's pixel resolution.
    if min(w, d) < 0.017 or max(w, d) > 0.081:
        raise ValueError("not a cube top")
    loss = abs(h - w - 0.002) + abs(h - d - 0.002)
    if nominal is not None:
        loss += abs(h - nominal)
    return np.array([*mean, a, h, w, d]), loss


def _faces(x, y, h, support, row):
    # A clipped cube top can be less than half visible near the image edge.
    # Fit the vertical faces, infer its centre from the measured edge height.
    mu = row[:2]
    size = row[3]
    region = (
        support
        & (h > 0.003)
        & (h < size - 0.0025)
        & (np.abs(x - mu[0]) < 0.94 * size)
        & (np.abs(y - mu[1]) < 0.94 * size)
    )
    if region.sum() < 42:
        return row, False
    P = np.column_stack((x[region], y[region])) - mu
    angles = row[2] + np.linspace(-0.117, 0.117, 31)
    C, S = np.cos(angles), np.sin(angles)
    # The two possible normal axes are equivalent modulo the square's symmetry.
    U = np.stack(
        (P[:, 0, None] * C + P[:, 1, None] * S, -P[:, 0, None] * S + P[:, 1, None] * C), -1
    )
    direction = mu + np.array([0.032, 0.45])
    side = np.sign(
        np.stack((direction[0] * C + direction[1] * S, -direction[0] * S + direction[1] * C), 1)
    )
    V = U * side
    edge = np.quantile(V, 0.015, axis=0)
    gap = V - edge
    err = np.min(np.abs(gap - 0.00035), axis=2)
    score = np.minimum(1.0, (0.00044 / (err + 0.00004)) ** 2).mean(0)
    best = int(score.argmax())
    if score[best] < 0.46:
        return row, False
    local = V[:, best]
    sr = side[best]
    a = angles[best]
    c, s = C[best], S[best]
    axes = np.array([[c, -s], [s, c]])
    delta = np.zeros(2)
    resolved = True
    for d in range(2):
        u = local[:, d]
        on_plane = np.abs(u - edge[best, d] - 0.00035) < 0.001
        if on_plane.sum() >= max(14, 0.08 * len(P)):
            delta[d] = sr[d] * (np.median(u[on_plane]) + 0.5 * size)
        elif min(row[4:6]) < size - 0.005:
            # If the orthogonal edge is occluded, recover it from the
            # near end of the front face when the camera clips a side.
            lo, hi = np.percentile(u, [0.5, 99.5])
            if hi - lo > size - 0.004:
                delta[d] = sr[d] * (lo + hi) * 0.5
            elif abs(mu[0]) > 0.211 and abs(axes[0, d]) > 0.55:
                pick_low = mu[0] * axes[0, d] * sr[d] > 0
                delta[d] = sr[d] * (lo + size * 0.5 if pick_low else hi - size * 0.5)
            else:
                resolved = False
    if np.max(abs(delta)) > 0.57 * size:
        return row, False
    adjusted = row.copy()
    adjusted[:2] = mu + axes @ delta
    adjusted[2] = wrap(a, np.pi / 2)
    if resolved:
        adjusted[4:6] = size
    return adjusted, resolved


def _block_rows(task, xyz, valid, rgb, z):
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    region = valid & (np.abs(x) < 0.33) & (np.abs(x) > 0.015) & (y > -0.14) & (y < 0.18)
    region &= (h > 0.023) & (h < 0.073)
    c = rgb.astype(np.float32)
    candidates = [[] for _ in range(3)]
    if task == SIZE:
        # Measured height classes are separated, even when the RGBs coincide.
        masks = [region & (abs(h - cl) < 0.0053) for cl in (0.039, 0.051, 0.063)]
    else:
        if task == STACK:
            region &= abs(h - 0.05) < 0.003
        masks = [
            region
            & (c[..., k] > 0.2 * c.max(axis=2) + 8)
            & ((c[..., k] - np.maximum(c[..., (k + 1) % 3], c[..., (k + 2) % 3])) > 11)
            for k in range(3)
        ]
    for k, m in enumerate(masks):
        for sel in components(m, 37):
            if sel.sum() > 3800:
                continue
            p = np.column_stack((x[sel], y[sel], h[sel]))
            try:
                row, loss = _square_top(p, 0.05 if task == STACK else None)
            except ValueError:
                continue
            if abs(row[0]) < 0.036 or abs(row[0]) > 0.296:
                continue
            if min(row[4:6]) < row[3] - 0.0045 or loss > 0.010:
                support = valid
                if task != SIZE:
                    support = valid & (
                        c[..., k] - np.maximum(c[..., (k + 1) % 3], c[..., (k + 2) % 3]) > 12.0
                    )
                row, ok = _faces(x, y, h, support, row)
                if ok:
                    loss = min(loss, 0.005)
            if task != SIZE:
                color = np.median(c[sel], axis=0)
                score = color[k] - max(color[(k + 1) % 3], color[(k + 2) % 3])
                loss += max(0.0, 45.0 - score) * 0.0002
            candidates[k].append((loss, row))
    if any(not l for l in candidates):
        raise ValueError("incomplete cube set")
    best = [min(l, key=lambda u: u[0]) for l in candidates]
    quality = np.exp(-38.0 * max(u[0] for u in best))
    rows = [u[1] for u in best]
    if task == RGB:
        quality *= np.exp(-55 * np.ptp([u[3] for u in rows]))
    if any(np.linalg.norm(rows[i][:2] - rows[j][:2]) < 0.075 for i in range(3) for j in range(i)):
        raise ValueError("ambiguous cube assignments")
    return rows, quality


def _parts(xyz, valid, z, min_height=0.004, min_points=70, box=(0.42, -0.33, 0.30)):
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    region = valid & (np.abs(x) < box[0]) & (y > box[1]) & (y < box[2])
    region &= (h > min_height) & (h < 0.235)
    for sel in components(region, min_points):
        p = np.column_stack((x[sel], y[sel], h[sel])).astype(float)
        if len(p) > 28000:
            continue
        yield p, sel


def _circle(xy):
    # Mean-centred least squares followed by robust fitting of a visible rim.
    if len(xy) < 17:
        raise ValueError("rim not seen")
    origin = xy.mean(0)
    X = xy - origin
    A = np.column_stack((X * 2.0, np.ones(len(X))))
    b = (X * X).sum(axis=1)
    W = np.ones(len(X))
    for _ in range(4):
        v = np.linalg.lstsq(A * W[:, None], b * W, rcond=None)[0]
        radius = np.sqrt(max(0.0, v[2] + v[:2] @ v[:2]))
        residual = np.abs(np.linalg.norm(X - v[:2], axis=1) - radius)
        W = np.clip(0.002 / (residual + 1e-5), 0.02, 1.0)
    return v[:2] + origin, radius, np.median(residual)


def _rim(p):
    h = np.quantile(p[:, 2], 0.993)
    best = None
    for dh in (0.0018, 0.0038, 0.0065):
        top = p[p[:, 2] > h - dh, :2]
        if len(top) < 20:
            continue
        mu, r, err = _circle(top)
        if r < 0.019 or r > 0.127:
            continue
        coverage = np.ptp(np.quantile(top, [0.005, 0.995], axis=0), axis=0)
        quality = err + max(0.0, 1.55 * r - min(coverage)) * 0.25
        if best is None or quality < best[0]:
            best = (quality, mu, r)
    if best is None:
        raise ValueError("not a rim")
    err, mu, r = best
    return np.array([*mu, 0.0, h, r * 2.0, r * 2.0]), err


def _ring_candidates(x, y, h, mask, radius, count, max_error=0.005):
    # Vote in metric XY, not connected image components. This separates
    # overlapping silhouettes and locates a rim from an incomplete arc.
    xy = np.column_stack((x[mask], y[mask]))
    if len(xy) < 20:
        return
    pitch = 0.0025
    angles = np.arange(128) * np.pi / 64
    delta = radius * np.stack((np.cos(angles), np.sin(angles)), 1)
    peaks = []
    for _ in range(count + 4):
        if len(xy) < 16:
            break
        p = xy[:: max(1, len(xy) // 1800)]
        keys = np.rint((p[:, None, :] - delta[None, :, :] + 0.64) / pitch).astype(np.int32)
        pairs = keys[:, :, 0] * 512 + keys[:, :, 1]
        c = np.bincount(pairs.ravel(), minlength=512**2).reshape(512, 512)
        # Avoid excessive integral-image allocations for the coarse vote.
        c = c + np.roll(c, -1, axis=0) + np.roll(c, 1, axis=0)
        c = c + np.roll(c, -1, axis=1) + np.roll(c, 1, axis=1)
        index = np.array(np.unravel_index(c.argmax(), c.shape))
        mu = index * pitch - 0.64
        for cutoff in (max_error * 1.5, max_error, 0.0035, 0.0026):
            d = xy - mu
            r = np.linalg.norm(d, axis=1)
            keep = abs(r - radius) < cutoff
            if keep.sum() < 14:
                break
            A = d[keep] / r[keep, None]
            b = r[keep] - radius
            step = np.linalg.lstsq(A, b, rcond=None)[0]
            mu = mu + np.clip(step, -0.003, 0.003)
        dist = np.linalg.norm(xy - mu, axis=1)
        accepted = abs(dist - radius) < max_error
        near = abs(dist - radius) < 0.0032
        hits = int(np.sum(near))
        if hits >= 16:
            v = xy[near] - mu
            bins = np.unique(np.floor(np.arctan2(v[:, 1], v[:, 0]) * 12 / np.pi))
            spread = len(bins)
            if spread >= 4 and all(np.linalg.norm(mu - x) > 0.095 for x in peaks):
                peaks.append(mu)
                yield mu, hits, spread
        if len(peaks) >= count:
            return
        if not accepted.any():
            break
        xy = xy[~accepted]


def _bowls(task, xyz, valid, z):
    n = 2 if task == B2 else 3
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    mask = valid & (abs(h - 0.049) < 0.0019) & (abs(x) < 0.38) & (y > -0.236) & (y < 0.267)
    # Both stacking variants use the same measured circular lip.
    fits = []
    for mu, hits, bins in _ring_candidates(x, y, h, mask, 0.0646, n + 2):
        if not (0.078 < abs(mu[0]) < 0.317 and -0.177 < mu[1] < 0.208):
            continue
        r = np.array([*mu, 0.0, 0.05, 0.129, 0.129])
        quality = min(1.0, hits / 90.0) ** 0.5 * min(1.0, bins / 13.0) ** 0.5
        fits.append((quality, r))
    if len(fits) < n:
        raise ValueError("not enough matching rims")
    best = sorted(fits, key=lambda a: -a[0])[:n]
    rows = sorted([u[1] for u in best], key=lambda row: row[1])
    return rows, min(a[0] for a in best)


def _box(p):
    P = p[:, :2]
    sub = P[:: max(1, len(P) // 550)]
    mu, yaw, _, _ = square(sub)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    b = P @ R
    lo, hi = np.quantile(b, [0.004, 0.996], axis=0)
    mu = R @ ((hi + lo) * 0.5)
    w, d = hi - lo
    return np.array([*mu, yaw, np.quantile(p[:, 2], 0.992), w, d])


def _object_set(xyz, valid, rgb, z, food=False):
    out = []
    if food:
        valid = valid & (xyz[..., 2] - z < 0.093)
    for p, sel in _parts(xyz, valid, z, 0.003, 65):
        h = np.quantile(p[:, 2], 0.992)
        if h > 0.188 or h < 0.006:
            continue
        span = np.ptp(np.quantile(p[:, :2], [0.003, 0.997], axis=0), axis=0)
        if min(span) < 0.010 or max(span) > 0.315:
            continue
        u = _box(p)
        colour = np.median(rgb[sel], axis=0) / 255.0
        out.append((u, colour, p))
    return out


def _choose(objects, score):
    options = [(score(row, col), row, p) for row, col, p in objects]
    options = [a for a in options if np.isfinite(a[0])]
    if not options:
        raise ValueError("unobserved role")
    return min(options, key=lambda x: x[0])


def _a2b_parts(objects):
    # Adjacent in pixels does not imply contact on the table. Re-split a
    # long component across an actual gap in its metric footprint.
    out = []
    for obj, c, p in objects:
        if max(obj[4:6]) < 0.155 or len(p) < 160:
            out.append((obj, c, p))
            continue
        requested = np.arange(-0.16, -0.044, 0.002)
        hist = np.sort(p[:, 1])
        cuts = np.searchsorted(hist, requested)
        cost = np.searchsorted(hist, requested + 0.005) - np.searchsorted(hist, requested - 0.005)
        valid = (cuts >= 60) & (cuts <= len(hist) - 60)
        if not valid.any():
            continue
        best = int(np.argmin(np.where(valid, cost + 150.0 * abs(requested + 0.1), np.inf)))
        if cost[best] > 0.075 * len(p):
            continue
        for mask in (p[:, 1] < requested[best], p[:, 1] >= requested[best]):
            pts = p[mask]
            if len(pts) > 60:
                row = _box(pts)
                out.append((row, c, pts))
    return out


def _canonical(row):
    # For oblong objects use the short span as the closing axis. A nearly
    # square footprint admits a quarter turn without changing grasp width.
    a = row.copy()
    if a[4] > a[5]:
        a[2] = wrap(a[2] + np.pi * 0.5)
        a[4:6] = a[4:6][::-1]
    if a[5] - a[4] < 0.009:
        a[2] = wrap(a[2], np.pi / 2)
    return a


def _a2b(task, objects):
    # Distinct reference and manipulated roles. Reject mirror ambiguity when
    # both placements explain the image equally well without object language.
    objects = _a2b_parts(objects)
    pairs = []
    s = 1 if task == LEFT else -1
    for a, _, pa in objects:
        x, y = s * a[0], a[1]
        if abs(x) > 0.237 or y < -0.22 or y > 0.020 or max(a[4:6]) > 0.163:
            continue
        for b, _, pb in objects:
            if pa is pb:
                continue
            u, v = s * b[0], b[1]
            if v < -0.218 or v > 0.017 or abs(v - y) < 0.080 or max(b[4:6]) > 0.163:
                continue
            err = max(0.1 - abs(y - v), 0.0)
            err += max(0.0, 0.18 - u, u - 0.23) if x > 0 else max(0.0, abs(u) - 0.1)
            if x <= u:
                err += max(0.0, 0.19 - np.hypot(x - u, y - v))
            if err > 0.036:
                continue
            pairs.append((err, a, b))
    if not pairs:
        raise ValueError("missing object pair")
    pairs.sort(key=lambda x: x[0])
    cost, a, b = pairs[0]
    quality = np.exp(-36 * cost)
    if len(pairs) > 1 and pairs[1][0] - cost < 0.008:
        quality *= 0.25
    if abs(a[0] - b[0]) < 0.003:
        quality *= 0.24
    return [_canonical(a), _canonical(b)], quality


def _plate(xyz, valid, z):
    # Separate the low plate rim and the tall container before component
    # labelling. Their silhouettes touch in some head-camera projections.
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    lip = valid & (abs(x) < 0.198) & (y > -0.27) & (y < 0.03) & (abs(h - 0.0255) < 0.0016)
    plates = []
    for mu, hits, spread in _ring_candidates(x, y, h, lip, 0.0939, 2):
        if not (0.009 < abs(mu[0]) < 0.096 and -0.173 < mu[1] < -0.079):
            continue
        err = max(0.0, 17.0 - spread) * 0.001 + max(0.0, 180.0 - hits) * 0.00006
        plates.append((err, np.array([*mu, 0.0, 0.026, 0.188, 0.188])))
    vessels = []
    for p, _ in _parts(xyz, valid & (abs(x) > 0.108) & (h < 0.141), z, 0.032, 80):
        try:
            cup, err = _rim(p)
        except ValueError:
            continue
        if not (0.18 < abs(cup[0]) < 0.31 and -0.13 < cup[1] < 0.084):
            continue
        if not (0.042 < cup[3] < 0.122 and 0.053 < cup[4] < 0.153):
            continue
        err += 0.13 * abs(abs(cup[0]) - 0.24) + 0.05 * abs(cup[1] + 0.025)
        if abs(cup[3] - 0.049) < 0.0012 and 0.112 < cup[4] < 0.123:
            # This wide lip's demonstrated grasp is slightly above its top.
            cup[3] += 0.003
        vessels.append((err, cup))
    pairs = [(ea + eb, a, b) for ea, a in vessels for eb, b in plates if a[0] * b[0] > 0]
    if not pairs:
        raise ValueError("unseen matching vessel and plate")
    cost, a, b = min(pairs, key=lambda c: c[0])
    return [a, b], np.exp(-21.0 * cost)


def _tray(objects):
    def left(row, c):
        x, y, a, h, w, d = row
        if not (-0.34 < x < -0.212 and -0.19 < y < -0.035):
            return np.inf
        return (
            abs(x + 0.275) * 0.24 + abs(y + 0.11) * 0.17 + abs(w - d) * 0.15 + max(0.026 - h, 0.0)
        )

    def right(row, c):
        x, y, a, h, w, d = row
        if not (0.167 < x < 0.34 and -0.195 < y < -0.008):
            return np.inf
        return abs(x - 0.25) * 0.18 + abs(y + 0.11) * 0.15 + max(0.021 - h, 0.0)

    def middle(row, c):
        x, y, a, h, w, d = row
        if not (abs(x) < 0.09 and -0.22 < y < -0.045 and max(w, d) > 0.095):
            return np.inf
        return abs(x) * 0.35 + abs(y + 0.125) * 0.2

    roles = [_choose(objects, score) for score in (left, right, middle)]
    rows = [r[1].copy() for r in roles]
    # Fries have a fixed heading, while the right frame boundary often clips
    # the far edge of their carton. Recover the grasp from the visible edge.
    fries = rows[1]
    points = roles[1][2]
    lo, hi = np.quantile(points[:, :2], [0.005, 0.995], axis=0)
    large = fries[3] > 0.0300
    fries[0] = lo[0] + (0.0315 if large else 0.025)
    if hi[1] - lo[1] < 0.075:
        fries[1] = hi[1] - (0.050 if large else 0.054)
    else:
        fries[1] = lo[1] + (0.031 if large else 0.029)
    fries[2] = 0.0
    fries[4:6] = [0.065, 0.090] if large else [0.053, 0.086]
    return rows, np.exp(-30.0 * max(r[0] for r in roles))


def _skillet(p):
    # Arc consensus finds the body independently of how much of the long
    # handle is clipped. Its thin stem then fixes the in-plane grasp angle.
    x, y, h = p.T
    if max(np.ptp(x), np.ptp(y)) < 0.104 or min(np.ptp(x), np.ptp(y)) < 0.063:
        raise ValueError("no broad skillet body")
    tall = (h > 0.039).sum() > 50
    near = 0.041 if tall else 0.034
    radius = 0.0708 if tall else 0.074
    rim = np.abs(h - near) < 0.0025
    best = None
    for mu, hits, spread in _ring_candidates(x, y, h, rim, radius, 2):
        if abs(mu[0]) < 0.085 or abs(mu[0]) > 0.32:
            continue
        if not (-0.194 < mu[1] < 0.18):
            continue
        o = p[:, :2] - mu
        d = np.linalg.norm(o, axis=1)
        tail = (d > 0.084) & (d < 0.211) & (h > 0.019) & (o[:, 1] < -0.068)
        if tail.sum() < 9:
            continue
        phi = np.arctan2(o[tail, 0], -o[tail, 1])
        angle = np.median(phi)
        if abs(angle) > 0.70:
            continue
        spread0 = np.median(np.abs(phi - angle))
        if spread0 > 0.13:
            continue
        point = mu + (0.115 if tall else 0.135) * np.array([np.sin(angle), -np.cos(angle)])
        row = np.array([*point, angle, 0.047 if tall else 0.036, 2 * radius, 0.13])
        cost = 0.12 * spread0 + 0.001 * max(0, 17 - spread) + 0.0001 * max(0, 85 - hits)
        if best is None or cost < best[0]:
            best = (cost, row)
    if best is None:
        raise ValueError("skillet handle not seen")
    return best


def _foods(task, objects):
    bread = []
    pans = []
    for a, c, p in objects:
        x, y, yaw, h, w, d = a
        if not (0.084 < abs(x) < 0.356 and -0.26 < y < 0.143):
            continue
        if (
            0.127 < abs(x) < 0.3
            and -0.221 < y < 0.08
            and 0.016 < h < 0.080
            and 0.019 < min(w, d) < 0.10
            and max(w, d) < 0.123
        ):
            t = (
                0.13 * (abs(w - 0.065) + abs(d - 0.065))
                + 0.12 * abs(abs(x) - 0.219)
                + 0.065 * abs(y + 0.075)
            )
            t += 0.12 * max(0.0, c[2] - c[0] + 0.15)
            if min(w, d) < 0.034:
                t += 0.006
            bread.append((t, _canonical(a)))
        if task == SKILLET and max(w, d) > 0.098:
            try:
                pans.append(_skillet(p))
            except ValueError:
                continue
    if task == SKILLET:
        pairs = [(a + b, u, v) for a, u in bread for b, v in pans if u[0] * v[0] < 0]
        if not pairs:
            raise ValueError("missing skillet or bread")
        loss, a, b = min(pairs, key=lambda t: t[0])
        return [a, b], np.exp(-18.0 * loss)
    if not bread:
        raise ValueError("no bread")
    bread.sort(key=lambda t: t[0])
    rows = [u[1] for u in bread[:2]]
    if len(rows) == 2:
        if rows[0][0] * rows[1][0] < 0:
            rows.sort(key=lambda t: t[0])
        else:
            rows.sort(key=lambda t: t[1])
    return rows, np.exp(-23.0 * max(t[0] for t in bread[:2]))


def encode(task, xyz, valid, rgb, z):
    if task in _BLOCKS:
        rows, c = _block_rows(task, xyz, valid, rgb, z)
    elif task in _BOWLS:
        rows, c = _bowls(task, xyz, valid, z)
    elif task == PLATE:
        rows, c = _plate(xyz, valid, z)
    else:
        limit = 0.118 if task == TRAY else 0.152
        obj = _object_set(xyz, valid & (xyz[..., 2] - z < limit), rgb, z, task in (SKILLET, BASKET))
        if task in (LEFT, RIGHT):
            rows, c = _a2b(task, obj)
        elif task == TRAY:
            rows, c = _tray(obj)
        elif task in (SKILLET, BASKET):
            rows, c = _foods(task, obj)
        else:
            raise ValueError("unknown stacking or placement task")
    return _pack(rows, z, c)


def _count(task, f=None):
    if task == BASKET and f is not None and f[14] == 0.0:
        return 1
    if task in (STACK, RGB, SIZE):
        return 3
    if task in (B2, B3):
        return 2 if task == B2 else 3
    if task in (SKILLET, BASKET, TRAY):
        return 2
    return 1


def _events(q, k):
    ev = event(q, k)
    return [
        (i, ev[j + 1] if j + 1 < len(ev) else len(q) - 1) for j, i in enumerate(ev) if j % 2 == 0
    ]


def _roles(task, f, k):
    return [j for j in range(_count(task, f)) if int(round(f[_ARM[j]])) == k]


def _swap(a, u, v):
    i, j = _POS[u], _POS[v]
    src = [i, i + 1, i + 2, _ARM[u], _H[u], 16 + u, 19 + u]
    dst = [j, j + 1, j + 2, _ARM[v], _H[v], 16 + v, 19 + v]
    a[src + dst] = a[dst + src]


def refine(task, f, q, s):
    # Training only. Resolve a matched grasp from the observed wrist axis and
    # the training arm sequence, never from object identifiers or task state.
    a = np.asarray(f, dtype=float).copy()
    ev = sorted((i, k) for k in (0, 1) for i, _ in _events(q, k))
    if len(ev) != _count(task, a):
        raise ValueError("unexpected contact count")
    if task in (LEFT, RIGHT):
        i, k = ev[0]
        hand = s[i, k * 14 : k * 14 + 7]
        pt = hand[:3] + 0.12 * quat_to_matrix(hand[3:])[:, 0]
        if np.linalg.norm(pt[:2] - a[3:5]) < np.linalg.norm(pt[:2] - a[:2]):
            _swap(a, 0, 1)
        if np.linalg.norm(pt[:2] - a[:2]) > 0.068:
            raise ValueError("unmatched training object")
        a[7] = k
        a[-1] = max(a[-1], 0.65)
    if task in _BOWLS:
        for j, (i, k) in enumerate(ev[:-1]):
            if abs(a[_POS[j] + 1] - a[_POS[j + 1] + 1]) < 0.004 and int(a[_ARM[j]]) != k:
                _swap(a, j, j + 1)
        # A first placement occasionally nudges the next bowl. Reconstruct
        # the donor grasp frame from the demonstrated wrist for that phase.
        for j, (i, k) in enumerate(ev):
            hand = s[i, k * 14 : k * 14 + 7]
            point = hand[:3] + 0.12 * quat_to_matrix(hand[3:])[:, 0]
            centre = point[:2] - np.array([0.064 if k else -0.073, 0.001])
            off = _POS[j]
            if np.linalg.norm(centre - a[off : off + 2]) > 0.018:
                a[off : off + 2] = centre
                a[-1] = min(a[-1], 0.72)
    if task in (LEFT, RIGHT):
        i, k = ev[0]
        hand = s[i, k * 14 : k * 14 + 7]
        R = quat_to_matrix(hand[3:])
        close = hand[:3] + 0.12 * R[:, 0]
        if np.linalg.norm(close[:2] - a[:2]) > 0.023:
            raise ValueError("off-centre contact in training")
        if abs(R[2, 0]) > 0.90:
            a[2] = wrap(np.arctan2(R[1, 1], R[0, 1]))
    if task in (SKILLET, BASKET):
        for k in (0, 1):
            for j, (i, _) in zip(_roles(task, a, k), _events(q, k)):
                if task == SKILLET and j == 1:
                    continue
                hand = s[i, k * 14 : k * 14 + 7]
                R = quat_to_matrix(hand[3:])
                if abs(R[2, 0]) > 0.9:
                    a[_POS[j] + 2] = wrap(np.arctan2(R[1, 1], R[0, 1]))
    for k in range(2):
        if len(_events(q, k)) != len(_roles(task, a, k)):
            raise ValueError("arm mismatch")
    return a


def _rotation(task, j, src, dst):
    i = _POS[j]
    diff = dst[i + 2] - src[..., i + 2]
    if task in _BLOCKS:
        return wrap(diff, np.pi / 2)
    if task == SKILLET and j == 1:
        return wrap(diff, 2 * np.pi)
    if task in (BASKET, SKILLET, LEFT, RIGHT):
        # A square tolerates an orthogonal grip. Long bread and elongated
        # objects require matching the true closing axis of the donor.
        square_like = abs(dst[19 + j] - dst[16 + j]) < 0.011
        return wrap(diff, np.pi / 2 if square_like else np.pi)
    return np.zeros_like(diff)


def _bread_grasp_z(h):
    # Median commanded tip heights in clean demonstrations, grouped by the
    # robust top-surface measurement. Thin and long loaves are not monotonic.
    return np.interp(h, [0.026, 0.033, 0.042, 0.054, 0.061], [0.014, 0.023, 0.019, 0.031, 0.037])


def distance(task, A, f):
    d = A - f
    loss = 0.4 * d[:, 6] ** 2
    if task == BASKET:
        loss += (A[:, 14] == 0.0) != (f[14] == 0.0)
    for j in range(_count(task, f)):
        i = _POS[j]
        h = _H[j]
        loss += d[:, _ARM[j]] ** 2
        loss += np.sum(d[:, i : i + 2] ** 2, axis=1)
        angle = _rotation(task, j, A, f)
        loss += (0.10 * angle) ** 2
        if task not in _MULTI:
            loss += (2.0 * d[:, h]) ** 2 + 1.3 * (d[:, 16 + j] ** 2 + d[:, 19 + j] ** 2)
        else:
            loss += (1.7 * d[:, h]) ** 2
    if task in (LEFT, RIGHT):
        loss += 4.0 * (d[:, 16] ** 2 + d[:, 19] ** 2) + 3.0 * d[:, 8] ** 2
    if task in (LEFT, RIGHT, PLATE):
        loss += 0.84 * np.sum(d[:, 3:5] ** 2, axis=1)
    if task == SKILLET:
        loss += 0.004 * ((A[:, 14] > 0.041) != (f[14] > 0.041))
    if task == TRAY:
        loss += np.sum(d[:, 10:12] ** 2, axis=1)
    return (np.sqrt(loss) + 0.018 * (1.0 - A[:, -1])) ** 2


def _reach(goal, stages):
    # The observed clean motions pitch outwards when a distant rim would
    # otherwise require a straight elbow. Apply that learned tilt in the
    # local wrist frame, preserving the virtual finger contact through lift
    # and placement. This is a rigid change of grip, not a shift in the rim.
    from .kin import matrix_to_quat

    R = quat_to_matrix(goal[:, 3:])
    for i, desired, u, weight in stages:
        Q = R[i].copy()
        observed = np.arctan2(Q[:2, 0] @ u, -Q[2, 0])
        delta = desired - observed
        if abs(delta) < 0.033:
            continue
        # Approach from the outside along the gripper axis. During descent,
        # rotate the approach offset about the point at which fingers close.
        a = weight * delta
        c, s = np.cos(a), np.sin(a)
        B = np.zeros_like(R)
        B[:, 0, 0] = 1.0
        B[:, 1, 1] = B[:, 2, 2] = c
        B[:, 2, 1] = s
        B[:, 1, 2] = -s
        A = np.array([[u[1], u[0], 0.0], [-u[0], u[1], 0.0], [0.0, 0.0, 1.0]])
        C = A.T @ Q
        new = R @ (C.T @ B @ C)
        finger = goal[:, :3] + 0.12 * R[:, :, 0]
        lever = 0.12 + np.clip(finger[:, 2] - finger[i, 2], 0.0, 0.100) * (np.arange(len(R)) < i)
        goal[:, :3] += lever[:, None] * (R[:, :, 0] - new[:, :, 0])
        R = new
    goal[:, 3:] = matrix_to_quat(R)
    return goal


def stack_clearance(scene):
    centres = np.stack([scene[i : i + 2] for i in (0, 3, 10)])
    target = np.array([0.0, -0.10])
    # Keep the pile and the opened fingers clear of uncollected bowls.
    # The same offset moves all three placements together.
    delta = target - centres[1:]
    d = np.linalg.norm(delta, axis=1)
    shift = np.sum(
        delta / np.maximum(0.01, d[:, None]) * np.maximum(0.0, 0.186 - d[:, None]), axis=0
    )
    return shift * min(1.0, 0.052 / max(0.00001, np.linalg.norm(shift)))


def target(task, k, demo, scene, anchor, q):
    from .family_core import warp

    roles = _roles(task, demo, k)
    if not roles:
        return None
    contact = _events(q, k)
    if len(roles) != len(contact):
        raise ValueError("event count mismatch")
    n = len(q)
    parts = []
    dz = np.zeros(n)
    lean = []
    dh = scene[6] - demo[6]
    correction = np.zeros((n, 2))
    for ix, (j, (i, r)) in enumerate(zip(roles, contact)):
        off = _POS[j]
        src = demo[off : off + 2]
        dest = scene[off : off + 2]
        yaw = _rotation(task, j, demo, scene)
        hold = task == SKILLET and j == 1
        lead = max(7, i - 56)
        if ix:
            lead = max(lead, contact[ix - 1][1] + 12)
        approach = phase(n, lead, i - 19)
        if hold:
            finish_at = max(i + 32, min(n - 23, i + 57))
        elif task in _MULTI:
            finish_at = r - 23
        else:
            finish_at = r - 21
        switch = phase(n, i + 21, finish_at)
        w = approach * (1.0 - switch)
        parts.append((w, src, dest, yaw))
        if task in (BASKET, SKILLET) and abs(yaw) > 0.01:
            # Far from contact, rotate the wrist in place. An arc about the
            # loaf itself can otherwise sweep the arm outside its workspace.
            delta = anchor[:, :2] - src
            u = np.clip((np.linalg.norm(delta, axis=1) - 0.028) / 0.096, 0.0, 1.0)
            c = np.cos(w * yaw) - 1.0
            s = np.sin(w * yaw)
            move = np.column_stack(
                (c * delta[:, 0] - s * delta[:, 1], c * delta[:, 1] + s * delta[:, 0])
            )
            correction -= (u * u * (3.0 - 2.0 * u))[:, None] * move
        home = 1.0
        if ix + 1 == len(roles) and r + 35 < n and not hold:
            home = 1.0 - phase(n, r + 18, r + 55)
        if task == B3:
            back = 1.0 - phase(n, r + 16, r + 51)
            correction += stack_clearance(scene) * (switch * back)[:, None]
        if task in _BOWLS:
            weight = approach * (1.0 - phase(n, r + 11, r + 35))
            lean.append(
                (i, np.clip(3.90 * (dest[1] - 0.054), 0.0, 0.40), np.array([0.0, 1.0]), weight)
            )
        if task in (LEFT, RIGHT):
            ray = dest - np.array([0.30 if k else -0.30, -0.312])
            length = np.linalg.norm(ray)
            if length > 0.393:
                amount = min(0.19, 3.65 * (length - 0.393))
                lean.append((i, amount, ray / length, approach * (1.0 - switch)))
        if task in (LEFT, RIGHT, PLATE, TRAY):
            idx = 10 if task == TRAY else 3
            parts.append((switch * home, demo[idx : idx + 2], scene[idx : idx + 2], 0.0))
        if task in (RGB, SIZE, PLATE, LEFT, RIGHT, TRAY):
            dy = scene[_H[j]] - demo[_H[j]]
            scale = 1.0 if task == PLATE else 0.5
            stay = home if ix + 1 == len(roles) else 1.0 - phase(n, r + 15, contact[ix + 1][0] - 20)
            dz += scale * dy * (w + switch * stay)
        if task == BASKET or (task == SKILLET and j == 0):
            dz += w * (_bread_grasp_z(scene[_H[j]]) - _bread_grasp_z(demo[_H[j]]))
        if task == PLATE:
            # Rim contact on the outer side of the vessel, not its centre.
            dr = (k - 0.5) * (scene[16] - demo[16])
            correction[:, 0] += dr * (w + 1.17 * switch * home)
        if task == TRAY:
            dz += 0.66 * (scene[15] - demo[15]) * switch * home
    # The table plane is common to successive picks by the same arm.
    i = contact[0][0]
    dz += dh * phase(n, max(7, i - 56), i - 19) * home
    goal = warp(anchor, parts, dz)
    goal[:, :2] += correction
    if lean:
        goal = _reach(goal, lean)
    if task == B3:
        # The top bowl has the highest transfer path. During transfer only,
        # remove a backward excursion beyond both pickup and placement that
        # can overextend the elbow as the wrist clears the lower bowls.
        for j, (i, r) in zip(roles, contact):
            if j != 2:
                continue
            # Let the third rim settle under gravity. A small clearance
            # prevents the jaw and upper bowl driving the two lower rims.
            goal[:, 2] += 0.017 * phase(n, i + 19, r - 24) * (1.0 - phase(n, r + 19, r + 58))
            back_limit = max(0.030, goal[i, 1] + 0.003, goal[r, 1] + 0.003)
            carry = phase(n, i + 18, i + 34) * (1.0 - phase(n, r - 32, r - 16))
            high = np.clip((goal[:, 2] - scene[6] - 0.215) / 0.063, 0.0, 1.0)
            goal[:, 1] -= np.maximum(0.0, goal[:, 1] - back_limit) * carry * high
    return goal


def finish(task, path, f):
    if task != B3:
        return path
    c = np.stack([f[j : j + 2] for j in (0, 3, 10)])
    gap = np.min(np.linalg.norm(c[[0, 0, 1]] - c[[1, 2, 2]], axis=1))
    if gap > 0.15:
        return path
    # Close neighbours amplify transport slip as rims touch. Reduce
    # angular speed while carrying, keeping all original contact commands.
    ranges = sorted(_events(path, 0) + _events(path, 1))
    if len(ranges) != 3:
        return path
    parts = []
    start = 0
    for i, r in ranges:
        last = min(len(path) - 1, r - 13)
        if last <= i + 16:
            continue
        first = i + 12
        parts.append(path[start:first])
        span = np.arange(first, last + 1)
        tau = np.linspace(first, last, int(np.ceil((last - first) * 1.24)) + 1)
        parts.append(np.stack([np.interp(tau, span, v) for v in path[first : last + 1].T], axis=1))
        start = last + 1
    return np.concatenate(parts + [path[start:]])
