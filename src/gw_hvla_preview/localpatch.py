"""Contact-conditioned metric patch. First-frame geometry only, no semantic labels."""

import numpy as np
from .kin import quat_to_matrix
from .geo import observations, table, rot, wrap
from .prims import event, arms, phase


def to_cloud(batch):
    p, mask, rgb = observations(batch)
    z, conf = table(p, mask)
    if conf < 0.25:
        raise ValueError("no support")
    mask &= (p[..., 2] > z + 0.003) & (p[..., 2] < z + 0.31)
    return np.array(p[mask], dtype=np.float64)


def pose_of(q, k):
    e = event(q, k)
    if not len(e) or e[0] < 29:
        return None
    i = e[0]
    p = arms()[k].fk(q[i : i + 1, 7 * k : 7 * k + 6])[0]
    M = quat_to_matrix(p[3:])
    if M[2, 0] > -0.55:
        return None
    finger = p[:3] + M[:, 0] * 0.135
    return finger, np.arctan2(M[1, 1], M[0, 1]), i


def crop(p, center, r=0.068):
    q = p - center
    good = (q[:, 0] * q[:, 0] + q[:, 1] * q[:, 1] < r * r) & (np.abs(q[:, 2]) < 0.093)
    return q[good]


def basis(cloud, pose, tokens=64):
    center, yaw, i = pose
    p = crop(cloud, center)
    if len(p) < tokens:
        return None
    p[:, :2] = p[:, :2] @ rot(yaw)
    # Quantize coordinates relative to the gripper in millimetres. Traversal
    # is deterministic. The first N samples are a valid lower-rate prefix.
    f = np.rint(p * 1000).astype(np.int8)
    p = f.astype(np.float32)
    choice = np.empty(tokens, dtype=np.int32)
    dist = np.full(len(p), np.inf, dtype=np.float32)
    a = np.argmin((p * p).sum(1))
    for j in range(tokens):
        choice[j] = a
        v = p - p[a]
        dist = np.minimum(dist, np.einsum("ij,ij->i", v, v))
        a = np.argmax(dist)
    return f[choice]


def grid(s, n):
    x, y = np.meshgrid(s * np.arange(-n, n + 1), s * np.arange(-n, n + 1))
    return np.c_[x.ravel(), y.ravel()]


def align(patch, cloud, pose, rates=(16, 32, 64)):
    from scipy.spatial import cKDTree

    c, yaw, _ = pose
    q = crop(cloud, c, 0.093)
    if len(q) < 50:
        return None
    points = patch.astype(float)
    points[:, :2] = points[:, :2] @ rot(yaw).T
    tree = cKDTree(q * 1000)

    def errors(d):
        s = points[None, :, :] + np.pad(d, ((0, 0), (0, 1)))[:, None, :]
        residual = tree.query(s.reshape(-1, 3), distance_upper_bound=11.0)[0].reshape(
            len(d), len(points)
        )
        return np.minimum(11.0, residual) ** 2

    coarse = grid(4.0, 3)
    Ec = errors(coarse)

    def energy(x, shifts, n):
        z = x[:, :n]
        return (
            0.67 * z.mean(1)
            + 0.33 * np.partition(z, int(0.7 * n), axis=1)[:, : int(0.7 * n)].mean(1)
            + 0.019 * (shifts * shifts).sum(1)
        )

    G = [coarse[energy(Ec, coarse, n).argmin()] for n in rates]
    D = np.unique(np.vstack([g + grid(1.0, 2) for g in G] + [np.zeros((1, 2))]), axis=0)
    E = errors(D)
    j0 = int(np.argmin((D * D).sum(1)))
    results = []
    for n in rates:
        costs = energy(E, D, n)
        i = costs.argmin()
        gain = (costs[j0] - costs[i]) / (costs[j0] + 1.0)
        ok = np.mean(E[i, :n] < 25)
        err = float(np.sqrt(costs[i]))
        results.append((D[i].copy(), float(gain), float(ok), err))
    return results


def gate(results):
    if results is None:
        return np.zeros(2)
    (u1, g1, h1, e1), (u2, g2, h2, e2), (u, g, h, e) = results
    if e > 6.0 or h < 0.55 or g < 0.09 or np.linalg.norm(u - u2) > 3.7 or np.linalg.norm(u) > 15.2:
        return np.zeros(2)
    # Conservative metric correction with a cap in millimetres.
    return np.rint(np.clip(u * 0.8, -10, 10)).astype(float)
