"""Leave one demo out, including its contact patch. No held-out rollout outcomes used."""

from pathlib import Path
import json, numpy as np
from .prims import Model, data, fit, initial, event, qposes, descriptor, decode_repr, encode_repr
from .localpatch import to_cloud, basis, pose_of, align, gate


def measure(t, folder):
    d = data(t)
    if not (folder / (t + ".npz")).is_file():
        fit(t, folder)
    m = Model(t, folder)
    bank = {}
    rows = []
    reasons = {}

    def reject(reason):
        reasons[reason] = reasons.get(reason, 0) + 1

    for i in range(50):
        gt = qposes(d["a" + str(i)])
        event_gt = [event(gt, k) for k in (0, 1)]
        first = min([a[0] for a in event_gt if len(a)] or [100000])
        eligible = [
            k
            for k in (0, 1)
            if len(event_gt[k]) and event_gt[k][0] <= first + 5 and pose_of(gt, k) is not None
        ]
        if not eligible:
            reject("outside")
            continue
        obs = initial(d, i)
        try:
            x = decode_repr(encode_repr(descriptor(t, obs), t))
            if x[-1] < 0.34:
                raise ValueError("geometry")
            y, r = m.plan(x, exclude=i)
        except (ValueError, IndexError):
            reject("gated")
            continue
        cloud = to_cloud(obs)
        j = r["atom"]
        assert i != j
        for k in eligible:
            p = pose_of(y, k)
            ref = pose_of(gt, k)
            if p is None:
                reject("no event")
                continue
            if (j, k) not in bank:
                q = m.paths[int(np.flatnonzero(m.ids == j)[0])]
                bank[(j, k)] = basis(to_cloud(initial(d, j)), pose_of(q, k))
            patch = bank[(j, k)]
            if patch is None:
                reject("no patch")
                continue
            results = align(patch, cloud, p)
            delta = gate(results)
            error = 1000 * (p[0][:2] - ref[0][:2])
            rows.append(
                dict(
                    task=t,
                    holdout=i,
                    atom=int(j),
                    arm=k,
                    old=float(np.linalg.norm(error)),
                    new=float(np.linalg.norm(error + delta)),
                    error=error.tolist(),
                    update=delta.tolist(),
                    rates=[[a.tolist(), float(b), float(c), float(v)] for a, b, c, v in results]
                    if results
                    else [],
                )
            )
    err = np.asarray([[a["old"], a["new"]] for a in rows])
    print(
        "LOO",
        t,
        len(rows),
        reasons,
        (
            "median p90 "
            + str(np.percentile(err, [50, 90], axis=0).round(2).tolist())
            + " improved/hurt "
            + str(
                [
                    (err[:, 0] > err[:, 1] + 0.5).sum().item(),
                    (err[:, 1] > err[:, 0] + 0.5).sum().item(),
                ]
            )
        )
        if rows
        else "-",
        flush=True,
    )
    (folder / (t + ".json")).write_text(json.dumps(dict(task=t, reasons=reasons, rows=rows)))
