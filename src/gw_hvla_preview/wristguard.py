"""Use visible depth to veto an obstructed wrist sweep during block pickup.

This is a conservative heuristic for a simulated arm, not collision certification.
The receiver needs only the replacement dictionary id when the gate fires.
"""

import numpy as np
from .height import observations
from .prims import arms, event, distance, quat_to_matrix


def clutter(batch, f):
    p, valid, _ = observations(batch)
    v = valid & (p[:, :, 2] > f[6] + 0.050) & (p[:, :, 2] < 1.23)
    v &= (p[:, :, 0] > -0.55) & (p[:, :, 0] < 0.19) & (p[:, :, 1] > -0.17) & (p[:, :, 1] < 0.37)
    v &= np.sum((p[:, :, :2] - f[:2]) ** 2, axis=-1) > 0.063**2
    return p[v].astype(float, copy=False)


def sweep(y):
    # Three spheres along the wrist and proximal palm. Exclude fingers,
    # which should actually contact the object. The last point occurs
    # just before lift-off, while the scene approximation is still valid.
    end = int(event(y, 0)[0]) + 1
    wrist = arms()[0].fk(y[:end, :6])
    direction = quat_to_matrix(wrist[:, 3:])[:, :, 0]
    xyz = wrist[:, :3]
    return np.concatenate([xyz, xyz + 0.019 * direction, xyz + 0.037 * direction])


def clearance(y, cloud):
    sample = sweep(y)
    # Reject isolated edge pixels. Distinct RGB-D rays must support contact.
    half = 0.10
    near = cloud[((cloud >= sample.min(0) - half) & (cloud <= sample.max(0) + half)).all(1)]
    if len(near) < 6:
        return half
    dist = np.full(len(near), np.inf)
    for j in range(0, len(near), 768):
        p = near[j : j + 768]
        d = sample[:, None, :] - p
        dist[j : j + len(p)] = np.einsum("ijk,ijk->ij", d, d).min(0)
    return min(half, float(np.partition(dist, 5)[5] ** 0.5))


def redirect(m, f, y, meta, batch, exclude=-1):
    cloud = clutter(batch, f)
    d0 = clearance(y, cloud)
    out = dict(sweep_mm=round(1000 * d0, 2), refinement_codes=[])
    if d0 >= 0.030:
        return y, {**meta, **out}
    j0 = int(np.flatnonzero(m.ids == meta["atom"])[0])
    dist = distance(m.task, m.F, f)
    other = [
        j
        for j in np.argsort(dist)
        if m.ids[j] != exclude and dist[j] < 0.25**2 and abs(m.axes[j] @ m.axes[j0]) < 0.65
    ]
    best = None
    for j in other[:6]:
        try:
            v, b = m.plan(f, exclude=exclude, force_id=int(m.ids[j]))
        except (ValueError, IndexError):
            continue
        if b["max_jump"] > 0.24 or b["max_shift"] > 0.99 or b["max_ik_mm"] > 1.5:
            continue
        d = clearance(v, cloud)
        if d < max(0.044, d0 + 0.022):
            continue
        loss = (
            b["distance"]
            + 0.5 * max(b["max_shift"] - 0.45, 0.0)
            + 2.0 * max(b["max_jump"] - 0.17, 0.0)
        )
        if best is None or loss < best[0]:
            best = (loss, v, b, d)
    if best is None:
        return y, {**meta, **out}
    _, v, b, d = best
    out.update(
        replaced_atom=int(meta["atom"]),
        new_sweep_mm=round(1000 * d, 2),
        refinement_codes=[bytes([b["atom"]]).hex()],
    )
    return v, {**b, **out}


def replay(m, f, codes, exclude=-1):
    if not codes:
        return m.plan(f, exclude=exclude)[0]
    if len(codes) != 1 or len(codes[0]) != 2:
        raise ValueError("bad wrist exception")
    identity = bytes.fromhex(codes[0])[0]
    return m.plan(f, exclude=exclude, force_id=identity)[0]
