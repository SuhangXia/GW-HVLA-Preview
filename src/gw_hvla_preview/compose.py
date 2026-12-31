"""Re-use short bimanual interactions with common start and end configurations.
Only demonstrator actions, camera geometry and the robot URDF enter the model.
"""

from .prims import arms, event, phase, quat_to_matrix
from .family_grip import _closed, _release
import numpy as np

JOINTS = np.r_[0:6, 7:13]
POS = [0, 3, 10]


def cuts(q):
    e = _closed(q, 0)
    if len(e) != 3:
        raise ValueError("unexpected drop sequence")
    r = [_release(q, 0, int(i)) for i in e]
    return np.r_[0, np.asarray(r[:2]) + 8, len(q)]


def library(m, exclude, holdout):
    for j, q in enumerate(m.paths):
        if int(m.ids[j]) == exclude:
            continue
        f = m.F[j]
        nl = int(f[8])
        if nl == holdout:
            continue
        b = cuts(q)
        for i in range(3):
            k = int(i >= nl)
            yield k, j, i, q[b[i] : b[i + 1]]


def canonical_reset(lib):
    # For direct picks, reset only the left wrist between two motions
    # if no close training continuation begins in the release pose.
    for k, j, i, q in lib:
        if k != 1 or i == 0:
            continue
        t0 = int(_closed(q, 1)[0])
        r = np.max(abs(q[:t0, :6]), axis=1)
        at = np.flatnonzero(r < 0.025)
        if not len(at):
            continue
        s = q[: int(at[0]) + 1].copy()
        s[:, 7:13] = 0.0
        s[:, 13] = 1.0
        if np.max(abs(np.diff(s[:, JOINTS], axis=0))) < 0.18:
            return s
    return None


def solve(q, k, xyz):
    mask = np.max(abs(xyz), axis=1) > 1e-7
    if not mask.any():
        return q, 0.0, 0.0
    robot = arms()[k]
    sl = slice(7 * k, 7 * k + 6)
    ref = q[mask, sl]
    pose = robot.fk(ref)
    pose[:, :3] += xyz[mask]
    v, ok = robot.ik(ref, pose, max_iter=14, damping=0.0035, pos_tol=6e-5, rot_tol=0.0004)
    err = 0.0
    if not ok.all():
        actual = robot.fk(v[~ok])
        goal = pose[~ok]
        t = (
            actual[:, :3]
            - goal[:, :3]
            + 0.127
            * (quat_to_matrix(actual[:, 3:])[:, :, 0] - quat_to_matrix(goal[:, 3:])[:, :, 0])
        )
        err = float(np.linalg.norm(t, axis=1).max())
    shift = float(np.max(abs(v - ref)))
    if err > 0.0038 or shift > 1.23 or not np.isfinite(v).all():
        raise ValueError("unreachable bottle")
    q[mask, sl] = v
    return q, err, shift


def retarget(template, k, xy, height, dz, first, was_first, reset):
    y = template.copy()
    n = len(y)
    if first and k and not was_first:
        # A first transfer has no previous release from which to retract.
        e0 = int(_closed(y, 1)[0])
        at = int(np.argmin(abs(y[:e0, :6]).max(axis=1)))
        if abs(y[at, :6]).max() > 0.032:
            raise ValueError("no common rest pose")
        y[: at + 1, :6] = 0.0
        y[: at + 1, 6] = 1.0
    e = _closed(y, k)
    if len(e) != 1:
        raise ValueError("unexpected pickup count")
    i = int(e[0])
    end = _release(y, k, i)
    up = phase(n, max(4, i - 72), i - 21)
    carry = phase(n, i + 19, max(i + 34, end - (42 if k else 14)))
    w = up * (1 - carry)
    z = w * dz + height * (up * (1 - phase(n, end + 5, end + 39)) if k else w)
    y, err, shift = solve(y, k, np.c_[w[:, None] * xy, z])
    if k and height:
        i = int(_closed(y, 0)[0])
        end = _release(y, 0, i)
        take = phase(n, i - 52, i - 17) * (1 - phase(n, i + 27, max(i + 39, end - 14)))
        y, b, s = solve(y, 0, np.c_[np.zeros((n, 2)), take * height])
        err = max(err, b)
        shift = max(shift, s)
    if not first and was_first:
        if reset is None:
            raise ValueError("no bridge between releases")
        y = np.concatenate((reset, y))
    jump = float(np.max(abs(np.diff(y[:, JOINTS], axis=0))))
    if jump > 0.29:
        raise ValueError("irregular transfer")
    return y, err, shift, jump


def compose(m, scene, exclude=-1, holdout=None):
    lib = list(library(m, exclude, holdout))
    reset = canonical_reset(lib)
    nl = int(scene[8])
    pieces = []
    meta = []
    for stage, u in enumerate(POS):
        arm = int(stage >= nl)
        opts = []
        for k, j, i, q in lib:
            if k != arm:
                continue
            src = m.F[j]
            o = POS[i]
            xy = scene[u : u + 2] - src[o : o + 2]
            height = scene[12 + stage] - src[12 + i]
            gap = np.linalg.norm(xy)
            if gap > 0.213:
                continue
            if stage == 0 and not k and i > 0:
                continue
            if stage > 0 and k and not i:
                continue
            bridge = stage > 0 and not i
            if bridge and reset is None:
                continue
            cost = np.hypot(gap, 1.4 * height) + 0.032 * bridge + 0.016 * (1 - src[-1])
            opts.append((float(cost), j, i, k, xy, height, q))
        best = None
        for cost, j, i, k, xy, h, q in sorted(opts, key=lambda r: r[0])[:7]:
            try:
                a, err, shift, jump = retarget(
                    q, k, xy, h, scene[6] - m.F[j, 6], stage == 0, i == 0, reset
                )
            except (IndexError, ValueError):
                continue
            if pieces:
                gap = np.max(abs(pieces[-1][-1, JOINTS] - a[0, JOINTS]))
                if gap > 0.079:
                    continue
            rank = cost + err * 9.0 + max(0.0, shift - 0.45) * 0.3 + max(0.0, jump - 0.18)
            record = (rank, a, (int(m.ids[j]), i, cost, err, shift, jump))
            if best is None or rank < best[0]:
                best = record
            if err < 0.0007 and shift < 0.56 and jump < 0.18:
                break
        if best is None:
            raise ValueError("no feasible transfer stage")
        _, seg, info = best
        if pieces and pieces[-1][-1, 6] < 0.97:
            blend = pieces[-1][-1:].repeat(4, axis=0)
            blend[:, 6] = np.linspace(blend[0, 6], 1.0, 5)[1:]
            pieces.append(blend)
        pieces.append(seg)
        meta.append(info)
    out = np.concatenate(pieces)
    if len(_closed(out, 0)) != 3 or len(_closed(out, 1)) != 3 - nl:
        raise ValueError("contact sequence changed")
    mx = float(np.max(abs(np.diff(out[:, JOINTS], axis=0))))
    if mx > 0.29 or len(out) > 1300 or not np.all(np.isfinite(out)):
        raise ValueError("unsafe continuation")
    values = np.array(meta)
    coords = values.max(axis=0)
    return out, dict(
        atom=meta[0][0],
        stages=[(m[0], m[1]) for m in meta],
        alternate=False,
        distance=round(float(coords[2]), 6),
        path_length=len(out),
        max_jump=round(mx, 6),
        max_shift=round(float(coords[4]), 6),
        max_ik_mm=round(float(coords[3]) * 1000.0, 4),
    )
