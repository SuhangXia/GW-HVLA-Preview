"""Lossless, trajectory-local predictive coding of the int16 path breakpoints."""

from pathlib import Path
import numpy as np


def save_dict(path, F, train_id, paths):
    length = np.asarray([len(paths["t" + str(i)]) for i in range(len(F))], dtype="<u2")
    dt = []
    velocity = []
    for i in range(len(F)):
        tau = paths["t" + str(i)].astype("int32")
        knots = paths["b" + str(i)].astype("int32")
        assert (
            tau[0] == 0
            and (np.diff(tau) > 0).all()
            and tau[-1] < 65536
            and knots.shape == (len(tau), 14)
        )
        dt.append(np.diff(tau, prepend=0))
        v = np.diff(knots, axis=0, prepend=np.zeros_like(knots[:1]))
        assert (-32768 <= v).all() and (v <= 32767).all()
        velocity.append((v << 1) ^ (v >> 31))
    delta = np.concatenate(velocity).T.astype("<u2").copy(order="C")
    # Separate low and high bytes so small signed residuals share long runs.
    planes = delta.view(np.uint8).reshape(14, -1, 2).transpose(0, 2, 1).copy()
    np.savez_compressed(
        path, F=F, train_id=train_id, length=length, dt=np.concatenate(dt).astype("<u2"), dq=planes
    )


def breakpoints(dat):
    if "dq" not in dat.files:
        for j in range(len(dat["F"])):
            yield dat["t" + str(j)], dat["b" + str(j)]
        return
    u = dat["dq"].astype(np.int32)
    code = (u[:, 0, :] + (u[:, 1, :] << 8)).T
    v = (code >> 1) ^ -(code & 1)
    dt = dat["dt"]
    i = 0
    assert len(dat["length"]) == len(dat["F"]) and len(dt) == len(v)
    for n in dat["length"]:
        j = i + int(n)
        t = np.cumsum(dt[i:j], dtype=np.int32)
        q = np.cumsum(v[i:j], axis=0, dtype=np.int32)
        assert t[0] == 0 and np.min(np.diff(t)) > 0 and t[-1] < 65536 and abs(q).max() < 32768
        yield t.astype(np.uint16), q.astype(np.int16)
        i = j
    assert i == len(dt)
