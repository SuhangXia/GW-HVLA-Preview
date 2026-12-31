"""Contact-frame compression of head RGB-D. All distances are in metres."""

import numpy as np

try:
    from scipy import ndimage
except ImportError:
    ndimage = None
from .height import observations, table

T = (
    "handover_block",
    "lift_pot",
    "adjust_bottle",
    "place_mouse_pad",
    "place_can_basket",
    "click_bell",
    "beat_block_hammer",
    "stack_blocks_two",
)


def initial(d, i):
    return {
        "observation.camera_intrinsics.head": [d["K"][i]],
        "observation.camera_from_world.head": [d["E"][i]],
        "observation.images.head": [d["rgb"][i]],
        "observation.images.head_depth": [d["depth"][i].astype("float32") * 0.001],
        "observation.state": [d["s" + str(i)][0]],
    }


def data(t):
    import os
    from pathlib import Path

    z = np.load(Path(os.environ["GW_TRAIN_DATA"]) / (t + ".npz"))
    return {k: z[k] for k in z.files}


def components(mask, minimum=25):
    if ndimage is None:
        labels = np.zeros(mask.shape, np.int32)
        groups = {}
        for y in range(mask.shape[0]):
            bounds = np.where(np.diff(np.r_[False, mask[y], False]))[0]
            for x, x2 in zip(bounds[::2], bounds[1::2]):
                prev = set(labels[y - 1, max(0, x - 1) : x2 + 1]) - {0} if y else set()
                if not prev:
                    j = len(groups) + 1
                    groups[j] = j
                else:
                    j = min(prev)
                    for old in prev - {j}:
                        labels[labels == old] = j
                labels[y, x:x2] = j
    else:
        labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    counts = np.bincount(labels.ravel())
    for j in np.argsort(-counts):
        if not j:
            continue
        if counts[j] < minimum:
            break
        yield labels == j


def wrap(a, period=np.pi):
    return (a + period / 2) % period - period / 2


def center(a, q=0.01):
    return np.quantile(a, [q, 1 - q], axis=0).mean(axis=0)


def rot(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def square(pts):
    # Trimmed minimum-area rectangle. Compute on points close to a common top surface.
    pts = pts[:, :2].astype(float)
    u = np.mean(pts, axis=0)
    X = pts - u
    alpha = np.arange(0, 90, 0.5) * np.pi / 180
    C, S = np.cos(alpha), np.sin(alpha)
    xx = X[:, 0, None] * C + X[:, 1, None] * S
    yy = -X[:, 0, None] * S + X[:, 1, None] * C
    q = max(1, int(0.012 * len(X)))

    def width(x):
        v = np.partition(x, [q, len(x) - q - 1], axis=0)
        return v[-q - 1] - v[q], (v[-q - 1] + v[q]) * 0.5

    w, x = width(xx)
    h, y = width(yy)
    i = (w + h).argmin()
    return u + rot(alpha[i]) @ np.array([x[i], y[i]]), wrap(alpha[i], np.pi / 2), w[i], h[i]


def cube(xyz, valid, rgb, z, k=0, hammer=False):
    h = xyz[:, :, 2] - z
    a = rgb.astype(np.float32)
    score = a[..., k] - (np.maximum(a[..., (k + 1) % 3], a[..., (k + 2) % 3]))
    top = 0.045 if hammer else 0.05
    mask = (
        valid & (np.abs(h - top) < 0.002) & (np.abs(xyz[..., 0]) < 0.34) & (abs(xyz[..., 1]) < 0.27)
    )
    best = None
    for region in components(mask, 45):
        if region.sum() > 1800:
            continue
        p, alpha, w, d = square(xyz[region])
        col = np.median(score[region])
        cost = abs(w - 0.048) + abs(d - 0.048) + max(0, 60 - col) / 2200
        if best is None or cost < best[0]:
            best = (cost, p, alpha)
    if best is None:
        for region in components((score > 25) & valid & (np.abs(h - top) < 0.006), 25):
            p, alpha, w, d = square(xyz[region])
            best = (0.018, p, alpha)
            break
    if best is None:
        raise ValueError("cube unseen")
    return *best[1], best[2], np.exp(-35 * best[0])


def hammer(xyz, valid, rgb, z):
    x, y, a, u = cube(xyz, valid, rgb, z, hammer=True)
    return np.array([0.0, 0.0, 0.0, x, y, 0.0, u])


def stack(xyz, valid, rgb, z):
    x, y, a, u = cube(xyz, valid, rgb, z, 0)
    b, c, d, v = cube(xyz, valid, rgb, z, 1)
    return np.array([x, y, a, b, c, d, min(u, v)])


def bell(xyz, valid, rgb, z):
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    mask = valid & (np.abs(x) < 0.31) & (y < 0.08) & (y > -0.27) & (h > 0.005) & (h < 0.08)
    candidates = []
    for r in components(mask, 80):
        pts = xyz[r]
        heights = pts[:, 2] - z
        pk = np.quantile(heights, 0.994)
        if pk < 0.031 or pk > 0.078:
            continue
        top = pts[heights > (0.054 if pk > 0.057 else 0.050), :2]
        if len(top) < 10:
            top = pts[heights > (pk - 0.011), :2]
        if len(top) < 7:
            continue
        mu = center(top, 0.015)
        if abs(mu[0]) < 0.024 or abs(mu[0]) > 0.274 or mu[1] > 0.035 or mu[1] < -0.23:
            continue
        rad = np.linalg.norm(pts[:, :2] - mu, axis=1)
        W = np.ptp(pts[:, :2], axis=0)
        ring = rad[heights < 0.020]
        err = (
            abs(pk - 0.051)
            + abs(np.quantile(rad, 0.91) - 0.043)
            + np.linalg.norm(W - [0.087, 0.082]) * 0.22
        )
        if len(ring) > 8:
            err += max(0, 0.031 - np.median(ring))
        else:
            err += 0.018
        candidates.append((err, [*mu, 0.0, 0.0, 0.0, pk, float(np.exp(-17 * err))]))
    if not candidates:
        raise ValueError("bell unseen")
    return np.array(min(candidates, key=lambda t: t[0])[1])


def basket(xyz, valid, rgb, z):
    x, y, h = np.moveaxis(xyz, -1, 0)
    h = h - z
    # Estimate centre and shape of the empty basket via the upper rim and high handle.
    zone = valid & (abs(x) < 0.148) & (y > -0.24) & (y < 0.11) & (h > 0.03) & (h < 0.19)
    choices = []
    for r in components(zone, 280):
        p = xyz[r]
        u = np.quantile(p[:, 2] - z, 0.99)
        d = np.ptp(p[:, :2], axis=0)
        if u < 0.067 or d[0] < 0.078 or d[1] < 0.085:
            continue
        c = center(p[:, :2], 0.01)
        choices.append((len(p), c, u, p))
    if not choices:
        raise ValueError("basket unseen")
    _, c, u, pts = max(choices, key=lambda k: k[0])
    basket_pts = pts
    near = pts[:, 2] - z > u - 0.009
    topc = center(pts[near, :2])
    tx, ty = topc if abs(topc[0] - c[0]) < 0.023 and abs(topc[1] - c[1]) < 0.055 else c
    if abs(tx) < 0.004:
        tx = c[0]
    # Approximate translation by handle midpoints, preserving shape descriptor.
    mask = (
        valid
        & (x * np.sign(tx) < -0.14)
        & (np.abs(x) < 0.31)
        & (y > -0.075)
        & (y < 0.18)
        & (h > 0.035)
        & (h < 0.171)
    )
    opts = []
    for reg in components(mask, 45):
        pts = xyz[reg]
        pk = np.quantile(pts[:, 2] - z, 0.985)
        top = pts[pts[:, 2] > z + pk - 0.004, :2]
        if len(top) < 9 or pk < 0.071:
            continue
        cc = center(top, 0.01)
        w = np.ptp(top, axis=0)
        e = (
            abs(pk - 0.117) * 0.35
            + np.linalg.norm(w - 0.044)
            + abs(abs(cc[0]) - 0.225) * 0.4
            + abs(cc[1] - 0.05) * 0.2
        )
        opts.append((e, cc, pk))
    if not opts:
        raise ValueError("can unseen")
    e, cc, pk = min(opts, key=lambda u: u[0])
    # The two handle cross sections are separable in 3D. Height alone
    # is only 2 mm apart, so prefer thickness when enough points survive.
    high = basket_pts[(basket_pts[:, 2] - z > 0.15) & (np.abs(basket_pts[:, 1] - ty) < 0.045)]
    if len(high) > 90:
        thick = np.ptp(np.quantile(high[:, 1], [0.015, 0.985]))
        u = 0.1747 if thick > 0.031 else 0.1727
    return np.array([*cc, 0.0, tx, ty, u, np.exp(-12 * e), pk])


def descriptor(task, batch):
    xyz, valid, rgb = observations(batch)
    z, q = table(xyz, valid)
    if not np.isfinite(z) or q < 0.25:
        raise ValueError("plane unreliable")
    args = (xyz, valid, rgb, z)
    aux = 0.0
    side = 0
    if task == T[0]:
        from .block import fitblock

        geom = fitblock(*args)
    elif task == T[1]:
        from .pot_refine import fitpot

        x, y, r, aux, c = fitpot(*args)
        geom = [x, y, r, 0, 0, 0, c]
    elif task == T[2]:
        from .portable import fitbottle, bottle_side

        x, y, w, aux, c = fitbottle(*args)
        side = bottle_side(*args)
        geom = [x, y, w, 0, 0, 0, c]
    elif task == T[3]:
        from .portable_edge import fitmouse_and_size

        geom, aux = fitmouse_and_size(*args)
    elif task == T[4]:
        row = basket(*args)
        geom = row[:7]
        aux = row[7]
    elif task == T[5]:
        geom = bell(*args)
    elif task == T[6]:
        geom = hammer(*args)
    elif task == T[7]:
        geom = stack(*args)
    else:
        from .family_dispatch import family

        mod = family(task)
        if mod is None:
            raise ValueError("no geometric branch")
        if task == "move_can_pot":
            # Disambiguate objects when the standard instruction explicitly
            # assigns an arm. This is an encoder hint. No text goes into IK.
            import re

            text = str(batch.get("task", [""])[0]).lower()
            cues = set(re.findall(r"\b(left|right)\s+(?:robotic\s+)?arm\b", text))
            if len(cues) == 1:
                side = 1 if "right" in cues else -1
                args = (xyz, valid & (side * xyz[:, :, 0] > 0.01), rgb, z)
        f = np.asarray(mod.encode(task, *args), dtype=float).copy()
        if f.ndim != 1 or len(f) < 10 or not np.isfinite(f).all() or f[-1] <= 0:
            raise ValueError("unobserved")
        f[-1] = min(q, f[-1])
        return f
    x, y, a, tx, ty, b, c = geom
    if task not in T[:3]:
        side = int((tx if task == T[6] else x) > 0)
    g = np.array([x, y, a, tx, ty, b, z, side, aux, int(tx > 0), min(q, c)], dtype=float)
    if not np.isfinite(g).all() or g[-1] <= 0:
        raise ValueError("no stable features")
    return g


def decode_repr(code):
    if len(code) != 22:
        from .contactcodec import decode

        return decode(code)
    return np.frombuffer(code, dtype="<i2").astype(np.float64) / SCALE


SCALE = np.array(
    [20000.0, 20000.0, 8000.0, 20000.0, 20000.0, 8000.0, 20000.0, 1.0, 20000.0, 1.0, 20000.0]
)


def encode_repr(g, task=None):
    if task is not None and task not in T:
        from .contactcodec import encode

        return encode(g)
    return np.round(g * SCALE).clip(-32760, 32760).astype("<i2").tobytes()
