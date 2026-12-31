"""A local, object-conditioned movement policy fitted to public clean demonstrations.

The dictionary stores piecewise-linear joint-space bases, indexed by quantized
object frames. Each invocation warps and solves a new bimanual motion in SE(3).
No simulator handles, success labels, evaluation seed, trial index or test data.
"""

import io, os, sys, time, json, struct, numpy as np
from pathlib import Path
from functools import lru_cache
from .geo import T, initial, data, descriptor, encode_repr, decode_repr, wrap, rot
from .family_dispatch import family
from .dictcodec import save_dict, breakpoints
from .kin import load_arm, quat_to_matrix, matrix_to_quat

ROOT = Path(__file__).absolute().parent
idx = np.r_[8:14, 7, 22:28, 21]


def qposes(a):
    return np.asarray(a[:, idx], dtype=np.float64)


def sstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def phase(n, lo, hi):
    return sstep((np.arange(n) - lo) / max(hi - lo, 1))


def encode_path(q):
    # Rate-bounded piecewise linear dictionary: stop when the L-infinity
    # angular fit is below 0.00042 rad. Keep gripper breakpoints.
    n = len(q)
    stack = [(0, n - 1)]
    keep = {0, n - 1}
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        fit = q[i] + (q[j] - q[i]) * (np.arange(1, j - i)[:, None] / (j - i))
        err = np.abs(q[i + 1 : j] - fit).max(axis=1)
        if err.max() < 0.00042:
            continue
        k = i + 1 + int(np.argmax(err))
        keep.add(k)
        stack.extend([(i, k), (k, j)])
    s = sorted(keep)
    assert np.max(abs(q)) < 4.095
    return np.asarray(s, np.uint16), np.rint(8000 * q[s]).astype(np.int16)


def decode_path(t, b):
    u = np.arange(int(t[-1]) + 1)
    return np.stack([np.interp(u, t, v) for v in b.T], axis=1) / 8000


def event(q, j):
    g = q[:, j * 7 + 6]
    return np.where(np.diff((g > 0.5).astype(int)) != 0)[0] + 1


def adapt_target(t, arm, demo, scene, anchor, q):
    # Return a geometric displacement field for both arms across phases.
    if t not in T:
        return family(t).target(t, arm, demo, scene, anchor, q)
    n = len(q)
    k = arm
    gr = q[:, k * 7 + 6]
    if gr.min() > 0.95 and np.ptp(q[:, k * 7 : k * 7 + 6]) < 0.01:
        return None
    src = demo
    dest = scene
    dz = dest[6] - src[6]
    x0, x1 = dest[:2] - src[:2], dest[3:5] - src[3:5]
    yaw = wrap(dest[2] - src[2])
    yaw2 = wrap(dest[5] - src[5])
    act = int(round(src[7]))
    w0 = np.zeros(n)
    w1 = np.zeros(n)
    z = np.zeros(n)
    origin0 = src[:2]
    origin1 = src[3:5]
    ev = event(q, arm)
    if t == T[0]:
        # first contact -> unwarped common handover frame -> receiver's pad
        if not k:
            i = ev[0]
            w0 = phase(n, 12, i - 21) * (1 - phase(n, i + 28, i + 55))
            z = w0 * dz
        else:
            i = ev[-1]
            w1 = phase(n, i - 52, i - 20)
            yaw2 = 0.0
            z = w1 * dz
    elif t == T[1]:
        # Both arms use exactly the same rigid body transform until clear.
        w0 = phase(n, 21, n - 42)
        z = dz * w0
    elif t == T[2]:
        if k != act:
            return None
        i = ev[0]
        w0 = phase(n, 6, i - 21) * (1 - phase(n, i + 25, n - 8))
        z = w0 * dz
    elif t == T[3]:
        if k != act:
            return None
        i, j = ev[:2]
        lift = phase(n, 8, i - 21)
        switch = phase(n, i + 27, j - 22)
        w0 = lift * (1 - switch)
        w1 = switch
        yaw2 = 0.0
        z = (w0 + w1) * dz
    elif t == T[4]:
        yaw = 0.0
        yaw2 = 0.0
        if k == act:
            i, j = ev[:2]
            w = phase(n, 7, i - 20)
            move = phase(n, i + 17, j - 20)
            home = 1 - phase(n, j + 18, j + 53)
            w0 = w * (1 - move)
            w1 = move * home
        else:
            i = ev[0]
            w1 = phase(n, i - 52, i - 17)
        z = (w0 + w1) * dz
        if k == act:
            # Lift once before rotating the cylinder across the basket edge.
            reach = phase(n, i + 12, i + 27) * (1 - phase(n, j - 34, j - 11))
            z = z + 0.035 * reach
            # Maintain some rim clearance while releasing a horizontal can.
            oval = dest[5] < 0.17365
            if oval:
                # A thin arch lies between the fingers when the can rolls.
                # Open and retreat above its measured top instead.
                tip = anchor[j, 2] + 0.127 * quat_to_matrix(anchor[j, 3:])[2, 0] - src[6]
                add = np.clip(dest[5] + 0.026 - tip, 0.005, 0.048)
                z += add * phase(n, j - 32, j - 12) * (1 - phase(n, j + 20, j + 39))
            else:
                z = z + 0.005 * phase(n, j - 18, j - 11) * (1 - phase(n, j + 11, j + 24))
            # Transport the physical can centre to the free side of the
            # handle. The nominal wrist can release near the outer rim.
            p = anchor[:, :3]
            R = quat_to_matrix(anchor[:, 3:])
            centre = np.r_[src[:2], src[6] + 0.5 * src[8]]
            end = p[j] + R[j] @ R[i].T @ (centre - p[i])
            rel = end[:2] - src[3:5]
            safe = np.array([np.clip(rel[0], -0.008, 0.008), np.clip(rel[1], 0.051, 0.069)])
            if oval:
                safe = np.clip(rel, [-0.004, 0.052], [0.004, 0.059])
            x1 = x1 + np.clip(safe - rel, -0.023 if oval else -0.017, 0.023 if oval else 0.017)
    elif t == T[5]:
        if k != act:
            return None
        w0 = phase(n, 4, ev[0] - 12)
        z = (dz + dest[5] - src[5]) * w0
    elif t == T[6]:
        if k != act:
            return None
        i = ev[0]
        w1 = phase(n, i + 21, n - 17)
        z = phase(n, 7, i - 21) * dz
    elif t == T[7]:
        # Red and green are independently localized in the same scene.
        arm2 = int(round(src[9]))
        if k == act:
            i, j = ev[:2]
            w0 = phase(n, 10, i - 22) * (1 - phase(n, i + 24, j - 24))
            yaw = wrap(dest[2] - src[2], np.pi / 2)
            z = phase(n, 10, i - 22) * dz
            if arm2 != k:
                z = z * (1 - phase(n, j + 24, j + 58))
        if k == arm2:
            i, j = ev[-2:]
            w1 = phase(n, i - 52, i - 23) * (1 - phase(n, i + 22, j - 23))
            yaw2 = wrap(dest[5] - src[5], np.pi / 2)
            if k != act:
                z = phase(n, i - 52, i - 23) * dz
    else:
        raise ValueError(t)
    # Rotate about the grasped object's measured center. Compose on world Z.
    xy = anchor[:, :2].copy()
    for w, d, o, b in ((w0, x0, origin0, yaw), (w1, x1, origin1, yaw2)):
        r = w * b
        cs = np.cos(r) - 1.0
        sn = np.sin(r)
        h = anchor[:, :2] - o
        xy += w[:, None] * d + np.stack(
            (cs * h[:, 0] - sn * h[:, 1], sn * h[:, 0] + cs * h[:, 1]), axis=-1
        )
    a = w0 * yaw + w1 * yaw2
    ca, sa = np.cos(a), np.sin(a)
    R = np.zeros((n, 3, 3))
    R[:, 0, 0] = R[:, 1, 1] = ca
    R[:, 0, 1] = -sa
    R[:, 1, 0] = sa
    R[:, 2, 2] = 1
    goal = anchor.copy()
    goal[:, :2] = xy
    goal[:, 2] += z
    goal[:, 3:] = matrix_to_quat(R @ quat_to_matrix(anchor[:, 3:]))
    return goal


def distance(t, A, f):
    if t not in T:
        return np.asarray(family(t).distance(t, A, f), dtype=float)
    err = A - f
    r = np.sum(err[:, :2] ** 2, axis=1)
    u = np.sum(err[:, 3:5] ** 2, axis=1)
    ang = wrap(err[:, 2])
    sides = err[:, 7] ** 2
    if t == T[0]:
        return r + (0.18 * ang) ** 2 + 0.46 * u
    if t == T[1]:
        return r + (0.25 * ang) ** 2 + 0.1 * err[:, 8] ** 2
    if t == T[2]:
        return r + (0.13 * ang) ** 2 + sides + 0.05 * ((A[:, 8] > 0.250) != (f[8] > 0.250))
    if t == T[3]:
        d = (
            r
            + 0.65 * u
            + (0.095 * ang) ** 2
            + sides
            + 0.022 * (np.digitize(A[:, 8], [0.0275, 0.039]) != np.digitize(f[8], [0.0275, 0.039]))
        )
        return (np.sqrt(d) + 0.04 * (1.0 - A[:, -1])) ** 2
    if t == T[4]:
        return (
            r
            + 2.5 * u
            + (2 * err[:, 8]) ** 2
            + 0.045 * ((A[:, 5] > 0.17365) != (f[5] > 0.17365))
            + sides
        )
    if t == T[5]:
        return r + (2.5 * err[:, 5]) ** 2 + sides
    if t == T[6]:
        return u + sides
    if t == T[7]:
        return (
            r
            + u
            + sides
            + err[:, 9] ** 2
            + (0.11 * wrap(err[:, 2], np.pi / 2)) ** 2
            + (0.11 * wrap(err[:, 5], np.pi / 2)) ** 2
        )
    raise KeyError(t)


def extract(t, i, d):
    f = decode_repr(encode_repr(descriptor(t, initial(d, i)), t))
    a = qposes(d["a" + str(i)])
    if t not in T:
        mod = family(t)
        if hasattr(mod, "refine"):
            f = np.asarray(mod.refine(t, f, a, d["s" + str(i)]), dtype=float)
        if not np.isfinite(f).all():
            raise ValueError("no descriptor")
        return f, a
    s = [event(a, k) for k in (0, 1)]
    arm = int(min(s[0], default=1e7) > min(s[1], default=1e7))
    f[7] = arm
    if t == T[7]:
        f[9] = int(max(s[0], default=0) < max(s[1], default=0))
    if t == T[3]:
        # Measure release consistency in TCP coordinates on training traces.
        obs = d["s" + str(i)][:, 14 * arm : 14 * arm + 14]
        window = obs[obs[:, 7] < 0.5][-3:]
        if len(window):
            axis = quat_to_matrix(window[:, 3:7])[:, :, 0]
            if np.all(axis[:, 2] < -0.50):
                at = (f[6] + 0.0015 - window[:, 2]) / axis[:, 2]
                xy = window[:, :2] + at[:, None] * axis[:, :2]
                offset = np.linalg.norm(np.median(xy, axis=0) - f[3:5])
                f[-1] = min(f[-1], np.exp(-0.5 * (max(0.0, offset - 0.0103) / 0.005) ** 2))
    return f, a


def fit(t, folder):
    d = data(t)
    features = []
    out = {}
    n = 0
    nk = 0
    E = []
    ids = []
    for i in range(50):
        try:
            g, q = extract(t, i, d)
        except (ValueError, IndexError) as ex:
            print(t, i, "training geometry unavailable", type(ex).__name__, str(ex)[:60])
            continue
        a, b = encode_path(q)
        n += len(q)
        nk += len(a)
        j = len(features)
        features.append(g)
        ids.append(i)
        out["t" + str(j)] = a
        out["b" + str(j)] = b
        E.append(np.max(abs(q - decode_path(a, b))))
    assert len(features) >= (35 if t in T else 18), t
    G = np.stack(features)
    path = Path(folder) / (t + ".npz")
    save_dict(path, G, np.array(ids), out)
    print(
        "fit",
        t,
        len(G),
        n,
        nk,
        "error",
        round(max(E), 6),
        "bytes",
        path.stat().st_size,
        "confidence",
        np.round(np.percentile(G[:, -1], [0, 50]), 3),
    )
    return G


def fitall(folder, tasks=T):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for t in tasks:
        fit(t, folder)


@lru_cache(maxsize=4)
def arms():
    return tuple(
        load_arm(Path(os.environ["ROBOTWIN2_SRC"]) / "assets/embodiments/aloha-agilex", side)
        for side in ["left", "right"]
    )


def pivot_transfer(arm, seed, goal):
    """When the nominal wrist frame cannot reach, hold the contact point
    fixed and allow only small posture changes. Simulated robot only."""
    import copy

    offset = 0.127
    tip = copy.copy(arm)
    tip.tool = arm.tool.copy()
    tip.tool[:3, 3] += offset * tip.tool[:3, 0]
    g = goal.copy()
    g[:, :3] += offset * quat_to_matrix(g[:, 3:])[:, :, 0]
    q, ok = tip.ik(
        seed,
        g,
        max_iter=19,
        damping=0.006,
        rot_weight=0.032,
        pos_tol=0.00008,
        rot_tol=0.0009,
        step_limit=0.175,
    )
    if not np.isfinite(q).all():
        return None
    p = tip.fk(q)
    err = np.linalg.norm(p[:, :3] - g[:, :3], axis=1).max()
    ori = 2 * np.arccos(np.clip(np.abs((p[:, 3:] * g[:, 3:]).sum(axis=1)).min(), 0.0, 1.0))
    if err > 0.0035 or ori > 0.134 or np.max(abs(q - seed)) > 1.27:
        return None
    return q, err, ori


class Model:
    def __init__(self, task, folder):
        self.task = task
        dat = np.load(Path(folder) / (task + ".npz"))
        self.F = dat["F"]
        self.ids = dat["train_id"]
        self.contact_patches = dat["contact_patches"] if "contact_patches" in dat.files else None
        self.paths = [decode_path(t, b) for t, b in breakpoints(dat)]
        self.FK = [
            [arm.fk(q[:, k * 7 : k * 7 + 6]) for k, arm in enumerate(arms())] for q in self.paths
        ]
        # A rigid grasp may admit several local contact directions. Under
        # a change of support height an entire direction can hit a wrist
        # singularity. Learn a per-demonstration approach axis in object space.
        self.axes = []
        if task == T[0]:
            for j, q in enumerate(self.paths):
                at = event(q, 0)[0]
                u = quat_to_matrix(self.FK[j][0][at, 3:])[:, 0]
                self.axes.append(rot(-self.F[j, 2]) @ u[:2])
            self.axes = np.array(self.axes)

    def plan(self, f, exclude=-1, top=5, force_id=None, profile=None):
        if self.task == "put_object_cabinet" and f[7] > 0.5 and not np.any(self.F[:, 7] > 0.5):
            from .symmetry import reflected

            y, b = reflected(self)._plan(f, exclude, top, force_id)
            b["reflected"] = True
            return y, b
        if self.task == "put_bottles_dustbin" and force_id is None:
            from .compose import compose

            try:
                return compose(self, f, exclude=exclude)
            except (IndexError, ValueError):
                pass
        if self.task not in ("shake_bottle", "shake_bottle_horizontally"):
            return self._plan(f, exclude, top, force_id)
        # Decoding the coarse frame first is sufficient for unambiguous grasps.
        base = f.copy()
        base[3:6] = 0.0
        base[9] = 0.0
        code = encode_repr(base, self.task)
        coarse, meta = self._plan(decode_repr(code), exclude, top, force_id)
        meta.update(code=code.hex(), refinement_codes=[])
        source = f.copy()
        if profile is not None:
            source[3:6] = profile
        pred = family(self.task).neck_offsets(self.F, self.ids, source, exclude)
        if pred is None:
            return coarse, meta
        j = int(np.flatnonzero(self.ids == meta["atom"])[0])
        nominal = self.F[j, 9] * np.sign(np.cos(f[2] - self.F[j, 2]))
        delta = pred[9] - nominal
        if abs(delta) < 0.012:
            return coarse, meta
        value = np.asarray([np.clip(np.rint(1000 * delta), -38, 38)], dtype=np.int8).tobytes()
        try:
            y, refined = self._shifted(code, value, meta["atom"], exclude, top)
        except (IndexError, ValueError):
            return coarse, meta
        if refined["max_jump"] > 0.26 or refined["max_ik_mm"] > max(0.98, meta["max_ik_mm"] + 0.25):
            return coarse, meta
        refined.update(code=code.hex(), refinement_codes=[value.hex()])
        return y, refined

    def _shifted(self, code, value, atom, exclude=-1, top=5):
        # No image or height-profile access in this decoder.
        scene = decode_repr(code)
        scene[9] = int.from_bytes(value, "little", signed=True) * 0.001
        return self._plan(scene, exclude, top, atom)

    def replay(self, code, refinement_codes, exclude=-1):
        assert self.task in ("shake_bottle", "shake_bottle_horizontally")
        coarse, meta = self._plan(decode_repr(code), exclude)
        if not refinement_codes:
            return coarse
        assert len(refinement_codes) == 1 and len(refinement_codes[0]) == 2
        return self._shifted(code, bytes.fromhex(refinement_codes[0]), meta["atom"], exclude)[0]

    def _plan(self, f, exclude=-1, top=5, force_id=None):
        dist = distance(self.task, self.F, f)
        opts = [j for j in np.argsort(dist) if self.ids[j] != exclude and dist[j] < 0.36]
        if force_id is not None:
            opts = [j for j in opts if self.ids[j] == force_id]
        if not opts:
            raise ValueError("no trajectory in local chart")
        best = None
        selected = opts[:top]
        if self.task == T[0]:
            # Keep the compact local neighbourhood and two orthogonal grasps.
            extra = [j for j in opts[top:] if abs(self.axes[j] @ self.axes[opts[0]]) < 0.65]
            selected += extra[:2]
        # The critic is defined only for valid motions. A geometrically
        # close yet infeasible trajectory cannot suppress a valid motion.
        normal = len(selected)
        more = [j for j in opts if j not in selected and dist[j] < 0.29**2][:13]
        trials = [(j, False) for j in selected + more] + [
            (j, True) for j in selected[:4] + more[:2]
        ]
        for rank, (j, use_tip) in enumerate(trials):
            if rank >= normal and best is not None:
                break
            if rank >= top and best is not None:
                prev = best[2]
                if prev["max_jump"] < 0.21 and prev["max_ik_mm"] < 0.8:
                    break
            q = self.paths[j]
            out = q.copy()
            res = []
            worst = 0.0
            max_angle = 0.0
            for k, arm in enumerate(arms()):
                sl = slice(7 * k, 7 * k + 6)
                base = self.FK[j][k]
                try:
                    goal = adapt_target(self.task, k, self.F[j], f, base, q)
                except (ValueError, IndexError):
                    worst = 1000.0
                    break
                if goal is None:
                    continue
                move = (np.linalg.norm(goal[:, :3] - base[:, :3], axis=1) > 1e-6) | (
                    1 - np.abs((goal[:, 3:] * base[:, 3:]).sum(axis=1)) > 1.0e-8
                )
                if not move.any():
                    continue
                if use_tip:
                    result = pivot_transfer(arm, q[move, sl], goal[move])
                    if result is None:
                        worst = 1000.0
                        break
                    sol, err, angle = result
                    worst = max(worst, float(err))
                    max_angle = max(max_angle, float(angle))
                    mask = np.ones(len(sol), dtype=bool)
                else:
                    sol, mask = arm.ik(
                        q[move, sl],
                        goal[move],
                        max_iter=10,
                        damping=0.0035,
                        pos_tol=6e-5,
                        rot_tol=4e-4,
                    )
                out[move, sl] = sol
                off = np.max(abs(sol - q[move, sl]))
                nr = (~mask).sum()
                if nr:
                    p = arm.fk(sol[~mask])
                    err = np.linalg.norm(p[:, :3] - goal[move][~mask, :3], axis=-1)
                    worst = max(worst, np.max(err))
                res.append(off)
            if worst > 1.0:
                continue
            jump = float(np.max(np.abs(np.diff(out[:, np.r_[0:6, 7:13]], axis=0))))
            if jump > (0.31 if use_tip else 0.45) or worst > 0.007 or not np.isfinite(out).all():
                continue
            diff = float(max(res, default=0.0))
            score = float(
                np.sqrt(dist[j])
                + max(0, jump - 0.185) * 2.0
                + max(0, diff - 0.48) * 0.4
                + worst * 10
            )
            report = dict(
                atom=int(self.ids[j]),
                alternate=rank >= top,
                pivot=use_tip,
                rot_slack_deg=round(max_angle * 180 / np.pi, 3),
                candidates=rank + 1,
                distance=round(float(np.sqrt(dist[j])), 6),
                path_length=len(q),
                max_jump=round(jump, 6),
                max_shift=round(diff, 6),
                max_ik_mm=round(1000 * float(worst), 4),
            )
            if best is None or score < best[0]:
                best = (score, out, report)
            if jump < 0.21 and diff < 0.53 and worst < 0.0008:
                break
        if best is None:
            raise ValueError("no feasible trajectory")
        _, y, report = best
        if report["max_jump"] > 0.45 or report["max_ik_mm"] > 7 or not np.isfinite(y).all():
            raise ValueError("IK failed " + str(report))
        return y, report


if __name__ == "__main__":
    fitall(sys.argv[1], sys.argv[2:] or T)
