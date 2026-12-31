"""Small continuations for demonstrations that end at first contact."""

from .prims import np, T, arms, sstep


def _finish(task, path, f):
    if task not in T:
        from .family_dispatch import family

        mod = family(task)
        if hasattr(mod, "finish"):
            return mod.finish(task, path, f)
        return path
    k = int(f[7])
    if task == T[1]:
        zs = [0.059, 0.059]
    elif task in (T[2], T[4], T[5], T[6]):
        zs = [0.0, 0.0]
        zs[1 - k if task == T[4] else k] = {T[2]: 0.033, T[4]: 0.038, T[5]: -0.017, T[6]: -0.021}[
            task
        ]
    else:
        end = path[-1:].repeat(5, axis=0)
        for j in (6, 13):
            if end[0, j] > 0.65:
                end[:, j] = np.linspace(end[0, j], 1, 6)[1:]
        return np.r_[path, end]
    n = max(6, round(max(map(abs, zs)) / 0.0045))
    way = path[-1:].repeat(n, axis=0)
    for j, arm in enumerate(arms()):
        if not zs[j]:
            continue
        sl = slice(j * 7, 6 + j * 7)
        p = arm.fk(way[:, sl])
        p[:, 2] += zs[j] * sstep(np.arange(1, n + 1) / n)
        q, mask = arm.ik(way[:, sl], p, max_iter=12, damping=0.004, pos_tol=1.8e-4, rot_tol=7e-4)
        if np.max(abs(np.diff(q, axis=0))) > 0.16 or np.mean(mask) < 0.8:
            return path
        way[:, sl] = q
    return np.r_[path, way, way[-1:].repeat(3, axis=0)]


def finish(task, path, f):
    y = _finish(task, path, f)
    if task != T[6]:
        return y
    # The target may still be offset after the first approach. Lift before a
    # small tangential correction and preserve the trained hammer orientation.
    k = int(f[7])
    arm = arms()[k]
    sl = slice(7 * k, 7 * k + 6)
    seq = np.asarray(
        [
            [0, 0, 0],
            [0, 0, 0.043],
            [0, 0.019, 0.043],
            [0, 0.019, 0.005],
            [0, 0.019, 0.045],
            [0, -0.019, 0.045],
            [0, -0.019, 0.005],
            [0, -0.019, 0.045],
            [0.018, 0, 0.045],
            [0.018, 0, 0.006],
            [0.018, 0, 0.045],
            [-0.018, 0, 0.045],
            [-0.018, 0, 0.006],
        ]
    )
    segments = []
    for start, end in zip(seq, seq[1:]):
        n = max(5, int(np.linalg.norm(end - start) / 0.004))
        segments.append(start + (end - start) * sstep(np.arange(1, n + 1) / n)[:, None])
    d = np.concatenate(segments)
    end = y[-1:].repeat(len(d), axis=0)
    p = arm.fk(end[:, sl])
    p[:, :3] += d
    sol, mask = arm.ik(end[:, sl], p, max_iter=10, damping=0.004, pos_tol=1.7e-4, rot_tol=0.0008)
    if not mask.all() or np.max(np.abs(np.diff(sol, axis=0))) > 0.12:
        return y
    end[:, sl] = sol
    return np.r_[y, end]
