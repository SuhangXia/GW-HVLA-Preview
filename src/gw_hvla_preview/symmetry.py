"""Reflect a contact program across the sagittal plane, then refit both
physical arms. The mounting offsets are asymmetric, so direct sign changes
of the joints would bias the drawer pulls.
"""

from copy import copy
import numpy as np
from .prims import arms, event, phase, quat_to_matrix, matrix_to_quat


def reflected(m):
    if getattr(m, "right_chart", None) is not None:
        return m.right_chart
    assert m.task == "put_object_cabinet" and np.all(m.F[:, 7] == 0.0)
    out = copy(m)
    out.F = m.F.copy()
    out.F[:, [0, 2, 3]] *= -1.0
    out.F[:, [7, 9]] = 1.0 - out.F[:, [7, 9]]
    out.paths = []
    out.FK = []
    sign = np.asarray([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0])
    reflection = np.diag([-1.0, 1.0, 1.0])
    flip_grasp = np.diag([1.0, -1.0, 1.0])
    for x, (p0, p1) in zip(m.paths, m.FK):
        q = np.column_stack((x[:, 7:] * sign, x[:, :7] * sign))
        poses = []
        for k, p in enumerate([p1, p0]):
            ideal = p.copy()
            ideal[:, 0] *= -1.0
            ideal[:, 3:] = matrix_to_quat(reflection @ quat_to_matrix(p[:, 3:]) @ flip_grasp)
            physical = arms()[k].fk(q[:, 7 * k : 7 * k + 6])
            close = int(event(q, k)[0])
            # Keep the exact initial rest position until that arm moves.
            blend = phase(len(q), max(5, close - 47), close - 21)[:, None]
            neg = (ideal[:, 3:] * physical[:, 3:]).sum(axis=1) < 0.0
            ideal[neg, 3:] *= -1
            goal = physical + blend * (ideal - physical)
            goal[:, 3:] /= np.linalg.norm(goal[:, 3:], axis=1, keepdims=True)
            poses.append(goal)
        out.paths.append(q)
        out.FK.append(poses)
    m.right_chart = out
    return out
