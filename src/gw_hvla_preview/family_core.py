"""Apply an observation-conditioned relative displacement to a continuous wrist trajectory."""

import numpy as np
from .kin import matrix_to_quat, quat_to_matrix


def warp(anchor, parts, dz=0.0):
    n = len(anchor)
    xy = anchor[:, :2].copy()
    a = np.zeros(n)
    for w, src, dst, yaw in parts:
        w = np.broadcast_to(np.asarray(w, dtype=float), (n,))
        origin = np.asarray(src, dtype=float)[:2]
        d = np.asarray(dst, dtype=float)[:2] - origin
        phi = w * yaw
        cs = np.cos(phi) - 1.0
        sn = np.sin(phi)
        h = anchor[:, :2] - origin
        xy += w[:, None] * d + np.stack(
            (cs * h[:, 0] - sn * h[:, 1], sn * h[:, 0] + cs * h[:, 1]), axis=-1
        )
        a += phi
    ca, sa = np.cos(a), np.sin(a)
    R = np.zeros((n, 3, 3))
    R[:, 0, 0] = R[:, 1, 1] = ca
    R[:, 0, 1] = -sa
    R[:, 1, 0] = sa
    R[:, 2, 2] = 1.0
    goal = anchor.copy()
    goal[:, :2] = xy
    goal[:, 2] += dz
    goal[:, 3:] = matrix_to_quat(R @ quat_to_matrix(anchor[:, 3:]))
    return goal
