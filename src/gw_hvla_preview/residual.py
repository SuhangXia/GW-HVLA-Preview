"""Adaptive, demonstration-conditioned geometric corrections in millimetres."""

import numpy as np, json
from pathlib import Path
from .prims import Model, event, phase, arms, data, initial, qposes
from .localpatch import to_cloud, pose_of, basis, crop, grid, rot
from .kin import quat_to_matrix


def decide(rows):
    # Fixed training-only rule. Require improvement in median or tail,
    # at least 5 net individual improvements and no substantial tail loss.
    if len(rows) < 25:
        return False, {}
    e = np.asarray([[a["old"], a["new"]] for a in rows])
    delta = e[:, 0] - e[:, 1]
    win = int(np.sum(delta > 0.5))
    loss = int(np.sum(delta < -0.5))
    m, q = np.percentile(e, [50, 90], axis=0)
    active = (
        win - loss >= 5
        and win >= 2 * loss
        and q[1] - q[0] < 0.75
        and m[1] - m[0] < 0.30
        and (m[0] - m[1] > 0.55 or q[0] - q[1] > 1.2)
        and np.mean(np.clip(delta, -8.0, 8.0)) > 0.22
    )
    return bool(active), dict(
        n=len(e),
        wins=win,
        losses=loss,
        median=m.tolist(),
        p90=q.tolist(),
        mean_clipped=float(np.mean(np.clip(delta, -8.0, 8.0))),
    )


def pack_basis(task, folder, calibration):
    m = Model(task, folder)
    d = data(task)
    patches = []
    arms_used = 0
    for k, q in enumerate(m.paths):
        obs = initial(d, int(m.ids[k]))
        pp = np.zeros((2, 64, 3), dtype=np.int8)
        times = [min(event(q, l), default=1e6) for l in range(2)]
        for l in range(2):
            P = pose_of(q, l)
            if P is None or P[-1] > min(times) + 5:
                continue
            b = basis(to_cloud(obs), P)
            if b is None:
                continue
            pp[l] = b
            arms_used += 1
        patches.append(pp)
    p = Path(folder) / (task + ".npz")
    with np.load(p) as f:
        if "contact_patches" in f:
            raise ValueError("existing contact data")
        extra = {k: f[k] for k in f.files}
    tmp = p.with_suffix(".stage.npz")
    np.savez_compressed(
        tmp, **extra, contact_patches=np.stack(patches), calibration=json.dumps(calibration)
    )
    tmp.replace(p)
    return arms_used


def after_ik(task, folder):
    d = data(task)
    m = Model(task, folder)
    # Validate that any modeled improvement survives recomputing the actual
    # joint trajectory and motion-prefix screening. Use only training episodes.
    rows = []
    for i in range(50):
        obs = initial(d, i)
        try:
            from .geo import descriptor, decode_repr, encode_repr

            f = decode_repr(encode_repr(descriptor(task, obs), task))
            if f[-1] < 0.34:
                continue
            y, meta = m.plan(f, exclude=i)
            a, extra = adjust(m, y, meta, obs)
        except (ValueError, IndexError):
            continue
        gt = qposes(d["a" + str(i)])
        events = [min(event(gt, k), default=1000000) for k in (0, 1)]
        for k in (0, 1):
            if events[k] > min(events) + 5:
                continue
            p0 = pose_of(y, k)
            u = pose_of(gt, k)
            w = pose_of(a, k)
            if p0 is None or u is None or w is None:
                continue
            rows.append(
                dict(
                    holdout=i,
                    arm=k,
                    old=float(np.linalg.norm(u[0][:2] - p0[0][:2]) * 1000),
                    new=float(np.linalg.norm(u[0][:2] - w[0][:2]) * 1000),
                    code_bytes=sum(len(a) // 2 for a in extra["refinement_codes"]),
                    points=extra["local_points"],
                )
            )
    return rows


def choose_all(tasks, folder, metrics):
    reports = {}
    for task in tasks:
        x = Path(metrics) / (task + ".json")
        if not x.is_file():
            raise FileNotFoundError(x)
        body = json.loads(x.read_text())
        ok, res = decide(body["rows"])
        reports[task] = dict(enabled=ok, **res)
        if ok:
            n = pack_basis(task, folder, res)
            deployed = after_ik(task, folder)
            passed, summary = decide(deployed)
            reports[task]["deployed"] = summary
            reports[task]["enabled"] = passed
            (Path(folder) / (task + "_correction.json")).write_text(json.dumps(deployed))
            if not passed:
                file = Path(folder) / (task + ".npz")
                with np.load(file) as f:
                    original = {
                        k: f[k] for k in f.files if k not in ("calibration", "contact_patches")
                    }
                tmp = file.with_suffix(".stage.npz")
                np.savez_compressed(tmp, **original)
                tmp.replace(file)
            print("calibrated refinement", task, n, "enabled", passed, summary, flush=True)
    (Path(folder) / "calibration.json").write_text(json.dumps(reports, indent=2))
    return reports


def estimate(template, cloud, pose):
    # Trigger an additional 32 points only if a prefix supports the match.
    from scipy.spatial import cKDTree

    c, yaw, _ = pose
    q = crop(cloud, c, 0.093)
    if len(q) < 50:
        return np.zeros(2), 0
    tree = cKDTree(q * 1000)
    points = template.astype(float)
    points[:, :2] = points[:, :2] @ rot(yaw).T

    def solve(x):
        def cost(D):
            s = x[None, :, :] + np.pad(D, ((0, 0), (0, 1)))[:, None, :]
            u = tree.query(s.reshape(-1, 3), distance_upper_bound=11.0)[0].reshape(len(D), len(x))
            E = np.minimum(u, 11.0) ** 2
            k = int(0.7 * len(x))
            score = (
                0.67 * E.mean(1)
                + 0.33 * np.partition(E, k, axis=1)[:, :k].mean(1)
                + 0.019 * (D * D).sum(1)
            )
            return score, E

        coarse = grid(4.0, 3)
        v, _ = cost(coarse)
        fine = np.vstack([coarse[np.argmin(v)] + grid(1.0, 2), np.zeros((1, 2))])
        v, E = cost(fine)
        i = np.argmin(v)
        return fine[i], (v[-1] - v[i]) / (v[-1] + 1.0), np.mean(E[i] < 25), np.sqrt(v[i])

    u0, g0, h0, e0 = solve(points[:32])
    if e0 > 7.6 or g0 < 0.025 or h0 < 0.34:
        return np.zeros(2), 32
    u, g, h, e = solve(points)
    if e > 6.0 or h < 0.55 or g < 0.09 or np.linalg.norm(u - u0) > 3.7 or np.linalg.norm(u) > 15.2:
        return np.zeros(2), 64
    return np.rint(np.clip(u * 0.8, -10, 10)), 64


def adjust(model, y, meta, batch):
    if model.contact_patches is None:
        return y, {}
    j = int(np.flatnonzero(model.ids == meta["atom"])[0])
    cloud = to_cloud(batch)
    candidates = []
    counts = []
    for k in (0, 1):
        basis_points = model.contact_patches[j, k]
        p = pose_of(y, k)
        if p is None or not basis_points.any():
            continue
        delta, points = estimate(basis_points, cloud, p)
        counts.append(int(points))
        if not np.any(delta):
            continue
        code = np.asarray([k, *delta], dtype=np.int8).tobytes()
        candidates.append(code.hex())
    refined, codes = apply_updates(y, candidates)
    return refined, dict(refinement_codes=codes, local_points=counts)


def apply_updates(y, candidates):
    """Apply the displacement bytes. Does not read pixels or point clouds."""
    refined = y.copy()
    codes = []
    seen = set()
    for c in candidates:
        code = bytes.fromhex(c)
        if len(code) != 3:
            raise ValueError("bad correction")
        arm_id, x, y_mm = np.frombuffer(code, dtype=np.int8)
        k = int(arm_id)
        if k not in (0, 1) or k in seen or max(abs(int(x)), abs(int(y_mm))) > 10:
            raise ValueError("invalid wrist correction")
        seen.add(k)
        p = pose_of(y, k)
        if p is None:
            continue
        i = p[-1]
        ev = event(y, k)
        n = len(y)
        switch = min(i + 54, int(ev[1]) - 20 if len(ev) > 1 else n - 7)
        if switch < i + 22:
            continue
        w = phase(n, max(3, i - 48), i - 19) * (1 - phase(n, i + 18, switch))
        sl = slice(k * 7, k * 7 + 6)
        rows = w > 1e-4
        a = arms()[k]
        goal = a.fk(y[rows, sl])
        goal[:, :2] += w[rows, None] * np.array([x, y_mm], float) * 0.001
        sol, valid = a.ik(
            y[rows, sl], goal, max_iter=8, damping=0.0035, pos_tol=0.00012, rot_tol=0.0006
        )
        if (
            valid.all()
            and np.max(abs(sol - y[rows, sl])) < 0.17
            and np.max(abs(np.diff(sol, axis=0))) < 0.25
        ):
            refined[rows, sl] = sol
            codes.append(code.hex())
    return refined, codes
