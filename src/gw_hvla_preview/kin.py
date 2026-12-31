"""Kinematics for RoboTwin Aloha-AgileX in the Hi3R observation frame.

Positions are metres and rotations are unit quaternions [x, y, z, w]. Joint
order follows the configured arm, not the order in the XML. No simulator or
test-case state is read. Requires only NumPy at run time after construction.
"""

from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def _array(a, width, name):
    x = np.asarray(a, dtype=np.float64)
    if x.ndim == 0 or x.shape[-1] != width or not np.isfinite(x).all():
        raise ValueError(f"{name} must have shape (...,{width}) and be finite")
    return x


def quat_to_matrix(q):
    """Normalize and convert XYZW quaternions to rotation matrices."""
    q = _array(q, 4, "quaternion")
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(n < 1e-12):
        raise ValueError("zero quaternion")
    x, y, z, w = np.moveaxis(q / n, -1, 0)
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def matrix_to_quat(r):
    """XYZW with the largest-magnitude component positive, as in Hi3R."""
    m = np.asarray(r, dtype=np.float64)
    if m.shape[-2:] != (3, 3):
        raise ValueError("rotation must have shape (...,3,3)")
    a, b, c = m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]
    xy, xz, yz = (
        m[..., 0, 1] + m[..., 1, 0],
        m[..., 0, 2] + m[..., 2, 0],
        m[..., 1, 2] + m[..., 2, 1],
    )
    xw, yw, zw = (
        m[..., 2, 1] - m[..., 1, 2],
        m[..., 0, 2] - m[..., 2, 0],
        m[..., 1, 0] - m[..., 0, 1],
    )
    qq = np.stack(
        (
            1 + a - b - c,
            xy,
            xz,
            xw,
            xy,
            1 - a + b - c,
            yz,
            yw,
            xz,
            yz,
            1 - a - b + c,
            zw,
            xw,
            yw,
            zw,
            1 + a + b + c,
        ),
        axis=-1,
    ).reshape(-1, 4, 4)
    ind = np.argmax(np.diagonal(qq, axis1=-2, axis2=-1), axis=-1)
    q = qq[np.arange(ind.size), ind]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return q.reshape(m.shape[:-2] + (4,))


def _rotvec(r):
    """Principal log in world axes, including small angles and rotations near pi."""
    v = 0.5 * np.stack(
        (r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]), axis=1
    )
    s = np.linalg.norm(v, axis=1)
    c = 0.5 * (np.trace(r, axis1=1, axis2=2) - 1)
    a = np.arctan2(s, c)
    v *= np.divide(a, s, out=np.ones_like(a), where=s > 1e-10)[:, None]
    k = c < -0.99999
    if np.any(k):
        q = matrix_to_quat(r[k])
        q[q[:, 3] < 0] *= -1
        v[k] = q[:, :3] * (a[k] / np.linalg.norm(q[:, :3], axis=1))[:, None]
    return v


def _rpy(a):
    sr, sp, sy = np.sin(a)
    cr, cp, cy = np.cos(a)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _tf(r, p):
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = p
    return m


def _pose_tf(a):
    p = _array(a, 7, "pose")
    return _tf(quat_to_matrix(p[3:]), p[:3])


def _triple(s):
    a = np.array([float(v) for v in s.split()])
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"invalid xyz {s!r}")
    return a


def _origin(j):
    f = j.find("origin")
    if f is None:
        return np.eye(4)
    return _tf(_rpy(_triple(f.get("rpy", "0 0 0"))), _triple(f.get("xyz", "0 0 0")))


def _skew(a):
    x, y, z = a
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _chain(urdf, names, tip):
    root = ET.parse(urdf).getroot()
    joints = root.findall("joint")
    by_name = {j.attrib["name"]: j for j in joints}
    by_child = {j.find("child").attrib["link"]: j for j in joints}
    if len(names) != 6 or len(set(names)) != 6:
        raise ValueError("expected six distinct arm joints")
    if tip in by_name:
        tip = by_name[tip].find("child").attrib["link"]
    branch = []
    while tip in by_child:
        j = by_child[tip]
        branch.append(j)
        if len(branch) > len(joints):
            raise ValueError("cyclic URDF")
        tip = j.find("parent").attrib["link"]
    chain, axes, limits, order = [], [], [], []
    offset = np.eye(4)
    for j in reversed(branch):
        name, kind = j.attrib["name"], j.attrib["type"]
        offset = offset @ _origin(j)
        if kind == "fixed":
            continue
        if kind not in ("revolute", "continuous") or name not in names:
            raise ValueError(f"unexpected joint on chain: {name} ({kind})")
        axis = j.find("axis")
        a = _triple(axis.get("xyz", "1 0 0") if axis is not None else "1 0 0")
        norm = np.linalg.norm(a)
        if norm < 1e-12:
            raise ValueError(f"zero axis for {name}")
        axes.append(a / norm)
        lim = j.find("limit")
        limits.append(
            (-np.inf, np.inf)
            if kind == "continuous"
            else (float(lim.attrib["lower"]), float(lim.attrib["upper"]))
        )
        chain.append(offset)
        order.append(name)
        offset = np.eye(4)
    if order != list(names):
        raise ValueError(f"URDF arm order {order} differs from configured order {names}")
    return np.array(chain), np.array(axes), np.array(limits), offset


class Arm:
    """Vectorized FK, Jacobians and local damped IK. Instances are per arm."""

    def __init__(self, name, chain, axes, limits, base, tool):
        self.side = name
        self.axes = axes
        self.limits = limits
        self.lower, self.upper = limits.T
        self.base = base.copy()
        self.tool = tool.copy()
        self._joint = chain.copy()
        self._joint[0] = base @ chain[0]
        self._J = np.stack([_skew(a) for a in axes])
        self._J2 = self._J @ self._J
        rot = self._joint[:, :3, :3]
        self._R0 = rot.copy()
        self._R1 = rot @ self._J
        self._R2 = rot @ self._J2
        self._axis0 = (rot @ axes[..., None]).squeeze(-1)
        self._origin0 = self._joint[:, :3, 3].copy()

    def _eval(self, q, need_jac):
        # q: (N,6), no object loops over N. Fixed links folded into each origin.
        a = q[:, :, None, None]
        local = self._R0 + np.sin(a) * self._R1 + (1.0 - np.cos(a)) * self._R2
        n = len(q)
        p = np.broadcast_to(self._origin0[0], (n, 3))
        if need_jac:
            starts = np.empty((n, 6, 3))
            axes = np.empty_like(starts)
            axes[:, 0] = self._axis0[0]
            starts[:, 0] = p
        r = local[:, 0]
        for i in range(1, 6):
            p = p + r @ self._origin0[i]
            if need_jac:
                starts[:, i] = p
                axes[:, i] = r @ self._axis0[i]
            r = r @ local[:, i]
        p = p + r @ self.tool[:3, 3]
        r = r @ self.tool[:3, :3]
        if not need_jac:
            return p, r
        v = np.cross(axes, p[:, None, :] - starts, axis=-1)
        return p, r, np.concatenate((v, axes), axis=-1).swapaxes(1, 2)

    def fk(self, q):
        """(...,6) radians -> (...,7) world xyz and XYZW, EEF not TCP."""
        q = _array(q, 6, "q")
        p, r = self._eval(q.reshape(-1, 6), False)
        return np.concatenate((p, matrix_to_quat(r)), axis=1).reshape(q.shape[:-1] + (7,))

    def jacobian(self, q):
        """(...,6,6) world geometric Jacobian, translation rows then angular."""
        q = _array(q, 6, "q")
        return self._eval(q.reshape(-1, 6), True)[2].reshape(q.shape[:-1] + (6, 6))

    def calibrate(self, state0):
        """Use a stationary Hi3R initial observation to refine fixed tool alignment."""
        s = np.asarray(state0, dtype=np.float64)
        if s.shape == (28,):
            s = s.reshape(2, 14)[0 if self.side == "left" else 1]
        if s.shape != (14,):
            raise ValueError("state0 must be (28,) or an arm's (14,) Hi3R observation")
        f = _pose_tf(self.fk(s[8:14]))
        corr = np.linalg.solve(f, _pose_tf(s[:7]))
        self.tool = self.tool @ corr
        return self

    def within_limits(self, q, tol=1e-7):
        q = _array(q, 6, "q")
        return np.all((self.lower - tol <= q) & (q <= self.upper + tol), axis=-1)

    def ik(
        self,
        q0,
        target,
        *,
        max_iter=24,
        damping=0.004,
        step_limit=0.25,
        pos_tol=2e-5,
        rot_tol=2e-4,
        rot_weight=0.18,
        max_delta=None,
    ):
        """Damped local solve, broadcast q0 (...,6) and target (...,3) or (...,7).

        A seven-column target also constrains orientation. For position only,
        q0 selects a nearby posture but orientation can drift. All returned
        candidates obey URDF bounds. ok indicates convergence in metres/radians.
        If a row failed, its closest iterate is still returned, *not* replaced
        by the seed; callers must handle feasibility for the whole trajectory.
        Optional max_delta constrains each joint to an interval around q0.
        """
        q0 = _array(q0, 6, "q0")
        t = np.asarray(target, dtype=np.float64)
        if t.ndim == 0 or t.shape[-1] not in (3, 7) or not np.isfinite(t).all():
            raise ValueError("target must contain finite (...,3) xyz or (...,7) xyz + XYZW")
        if (
            not isinstance(max_iter, (int, np.integer))
            or max_iter < 0
            or not np.all(np.isfinite([damping, step_limit, pos_tol, rot_tol, rot_weight]))
            or min(damping, step_limit, pos_tol, rot_tol, rot_weight) <= 0
        ):
            raise ValueError("invalid IK parameters")
        shape = np.broadcast_shapes(q0.shape[:-1], t.shape[:-1])
        q0 = np.broadcast_to(q0, shape + (6,)).reshape(-1, 6)
        t = np.broadcast_to(t, shape + (t.shape[-1],)).reshape(-1, t.shape[-1])
        goal = quat_to_matrix(t[:, 3:]) if t.shape[-1] == 7 else None
        lo, hi = self.lower, self.upper
        if max_delta is not None:
            delta = np.asarray(max_delta, dtype=np.float64)
            if not np.isfinite(delta).all() or np.any(delta < 0):
                raise ValueError("max_delta must be finite and nonnegative")
            lo = np.maximum(lo, q0 - delta)
            hi = np.minimum(hi, q0 + delta)
            if np.any(lo > hi):
                raise ValueError("no feasible point within max_delta of initial guess")
        lo, hi = np.broadcast_to(lo, q0.shape), np.broadcast_to(hi, q0.shape)
        n = len(q0)
        best = np.clip(q0, lo, hi)
        merit = np.full(n, np.inf)
        ok = np.zeros(n, dtype=bool)
        idx = np.arange(n)
        lam = np.full(n, float(damping))
        q = best.copy()
        for step in range(max_iter + 1):
            if not len(idx):
                break
            p, r, j = self._eval(q, True)
            dp = t[idx, :3] - p
            solved = (dp * dp).sum(axis=1) <= pos_tol**2
            if goal is not None:
                dr = _rotvec(goal[idx] @ r.swapaxes(1, 2))
                solved &= (dr * dr).sum(axis=1) <= rot_tol**2
                residual = np.concatenate((dp, rot_weight * dr), axis=1)
                j[:, 3:, :] *= rot_weight
            else:
                residual, j = dp, j[:, :3, :]
            cost = np.square(residual).sum(axis=1)
            better = (cost <= merit[idx]) | solved
            improved = idx[better]
            best[improved] = q[better]
            merit[improved] = cost[better]
            ok[idx[solved]] = True
            if step == max_iter or solved.all():
                break
            lam[idx] = np.clip(lam[idx] * np.where(better, 0.65, 4.0), 0.00015, 0.5)
            # A rejected step increases damping. Recompute at the best point.
            keep = ~solved & better
            next_idx = idx[~solved]
            q = best[next_idx].copy()
            if keep.any():
                ji = j[keep]
                e = residual[keep]
                active = idx[keep]
                jt = ji.swapaxes(1, 2)
                normal = jt @ ji
                diagonal = np.arange(6)
                normal[:, diagonal, diagonal] += lam[active, None] ** 2
                rhs = jt @ e[..., None]
                dq = np.linalg.solve(normal, rhs)[..., 0]
                # Re-solve for free joints if an active limit blocks the step.
                x = best[active]
                stop = ((x <= lo[active] + 1e-9) & (dq < 0)) | ((x >= hi[active] - 1e-9) & (dq > 0))
                if stop.any():
                    normal[stop] = 0.0
                    normal.swapaxes(1, 2)[stop] = 0.0
                    normal[:, diagonal, diagonal] += stop
                    rhs[stop] = 0.0
                    dq = np.linalg.solve(normal, rhs)[..., 0]
                dq *= step_limit / np.maximum(step_limit, np.max(np.abs(dq), axis=1, keepdims=True))
                q[better[~solved]] = np.clip(x + dq, lo[active], hi[active])
            idx = next_idx
        return best.reshape(shape + (6,)), ok.reshape(shape)


def load_arm(asset_dir, side, state0=None):
    """Build one branch of the official dual-arm URDF, using Hi3R XYZW state0."""
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    i = int(side == "right")
    path = Path(asset_dir)
    try:
        from yaml import safe_load
    except ImportError:
        # Matrices below are the published Aloha-AgileX config.yml values.
        # Permit the minimal NumPy-only desktop runtime for this asset only.
        cfg = (path / "config.yml").read_text(encoding="utf8")
        if not all(
            x in cfg
            for x in [
                "arx5_description_isaac.urdf",
                "fl_joint6",
                "fr_joint6",
                "gripper_bias: 0.12",
                "dual_arm: true",
            ]
        ):
            raise ValueError("PyYAML required for other robot configurations")
        robot = dict(
            robot_pose=[[0, -0.65, 0, 0.707, 0, 0, 0.707]],
            urdf_path="urdf/arx5_description_isaac.urdf",
            gripper_bias=0.12,
            global_trans_matrix=np.diag([1.0, -1.0, -1.0]),
            delta_matrix=np.eye(3),
            ee_joints=["fl_joint6", "fr_joint6"],
            arm_joints_name=[[f"{arm}_joint{x}" for x in range(1, 7)] for arm in ("fl", "fr")],
        )
    else:
        robot = safe_load((path / "config.yml").read_text(encoding="utf8"))
    poses = robot["robot_pose"]
    bp = np.asarray(poses[i if len(poses) > 1 else 0], dtype=np.float64)
    base = _pose_tf(bp[[0, 1, 2, 4, 5, 6, 3]])
    urdf = path / robot["urdf_path"]
    chain, axes, limits, offset = _chain(urdf, robot["arm_joints_name"][i], robot["ee_joints"][i])
    # For AgileX, SAPIEN's joint6 frame is defined on the parent side.
    # Its fixed parent-to-child Rx(pi) cancels the global hand convention.
    tool_r = (
        np.diag([1.0, -1.0, -1.0])
        @ np.asarray(robot["global_trans_matrix"])
        @ np.asarray(robot["delta_matrix"])
    )
    tool_d = np.array([float(robot["gripper_bias"]) - 0.12, 0.0, 0.0])
    arm = Arm(side, chain, axes, limits, base, offset @ _tf(tool_r, tool_r @ tool_d))
    return arm if state0 is None else arm.calibrate(state0)
