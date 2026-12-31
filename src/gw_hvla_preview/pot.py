"""Current-frame pot pose by gravity alignment, a circular lid, a top bar, and two side handles.

All dimensions are from the released clean RGB-D demonstrations. No dependencies
on simulator state, index, seeds, labels, camera pose beyond measured calibration,
or previous episodes. Call on the initial head view before the hands move in.
"""

import numpy as np


def _axis(pts):
    centered = pts - pts.mean(axis=0)
    cov = centered.T @ centered
    theta = 0.5 * np.arctan2(2 * cov[0, 1], cov[0, 0] - cov[1, 1])
    cs, sn = np.cos(theta), np.sin(theta)
    return theta, np.array([[cs, -sn], [sn, cs]])


def _seed_center(lid):
    # A broad 100 mm square near the lid centre is densely covered by the
    # lid surface. A local search avoids bias from raised distractors.
    ids = ((lid + 0.30) * 200).astype(np.int32)
    occ = np.bincount(ids[:, 0] * 120 + ids[:, 1], minlength=120 * 120).reshape(120, 120)
    A = np.pad(occ, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    F = A[20:, 20:] - A[20:, :-20] - A[:-20, 20:] + A[:-20, :-20]
    i, j = np.unravel_index(F.argmax(), F.shape)
    return np.array([i + 10.0, j + 10.0]) * 0.005 - 0.30


def fitpot(xyz, valid, rgb, z):
    """Return [cx_m, cy_m, yaw_rad, variant, confidence]. Failure -> zeros.

    Axis runs left to right in the horizontal plane. The observable reference
    point is the lid centre. Variant is zero, because geometry in the clean
    examples does not warrant a separate estimator. No appearance assumptions.
    Confidence describes geometric support (0..1), not success probability.
    """
    bad = np.zeros(5, dtype=np.float64)
    if not np.isfinite(z):
        return bad
    X, Y, Z = np.moveaxis(xyz, -1, 0)
    dz = Z - z
    # Head-view workspace. Ignore high arm links and the supporting plane.
    mask = valid & (np.abs(X) < 0.25) & (np.abs(Y) < 0.25) & (dz > 0.060) & (dz < 0.105)
    xy = xyz[mask, :2].astype(np.float64)
    H = dz[mask]
    lid = xy[(H > 0.0715) & (H < 0.0745)]
    if len(lid) < 300:
        return bad
    c = _seed_center(lid)
    bar = xy[(H > 0.095) & (H < 0.1015) & (np.sum((xy - c) ** 2, axis=1) < 0.047**2)]
    if len(bar) < 20:
        return bad
    # The raised bar is ~60 mm long and only a few mm thick. Fit, reject
    # detached surfaces, then refit after trimming orthogonal residuals.
    yaw, R = _axis(bar)
    proj = bar @ R
    med = np.median(proj, axis=0)
    good = (np.abs(proj[:, 1] - med[1]) < 0.005) & (np.abs(proj[:, 0] - med[0]) < 0.037)
    bar = bar[good]
    if len(bar) < 20:
        return bad
    yaw, R = _axis(bar)
    endpoints = np.quantile(bar @ R, [0.01, 0.99], axis=0)
    length, width = endpoints[1] - endpoints[0]
    if not (0.038 < length < 0.072 and width < 0.013):
        return bad
    c = endpoints.mean(axis=0) @ R.T
    # Check the ring around the lid using angular coverage. The median
    # circle fit is insensitive to isolated edge points or missing sectors.
    p = xy[(H > 0.074) & (H < 0.0768)]
    delta = p - c
    rad = np.linalg.norm(delta, axis=1)
    ann = (rad > 0.066) & (rad < 0.076)
    if ann.sum() < 25:
        return bad
    A = delta[ann] / rad[ann, None]
    b = rad[ann]
    M = np.column_stack((A, np.ones(len(A))))
    for _ in range(2):
        sol = np.linalg.lstsq(M, b, rcond=None)[0]
        keep = np.abs(M @ sol - b) < 0.0018
        if keep.sum() < 20:
            return bad
        M, b = M[keep], b[keep]
    cov = len(np.unique(np.floor(np.arctan2(M[:, 1], M[:, 0]) * (8 / np.pi)).astype(int)))
    if cov < 7 or abs(sol[2] - 0.0713) > 0.004 or np.linalg.norm(sol[:2]) > 0.006:
        return bad
    c = c + sol[:2]
    # Two handles at equal radii should be visible from above. Estimate their
    # orientation from each extreme's midpoint rather than one-sided means.
    local = (xy - c) @ R
    d = local[:, 0]
    sel = (
        (np.abs(d) > 0.097)
        & (np.abs(d) < 0.112)
        & (np.abs(local[:, 1]) < 0.037)
        & (H > 0.068)
        & (H < 0.083)
    )
    handles = [local[sel & (d * s > 0)] for s in (-1, 1)]
    support = min(map(len, handles))
    if support >= 15:
        means = [np.quantile(h, [0.01, 0.99], axis=0).mean(axis=0) for h in handles]
        diff = means[1] - means[0]
        offset = np.arctan2(diff[1], diff[0])
        if abs(offset) < 0.045:
            yaw += 0.5 * offset
    quality = (
        min(1.0, len(bar) / 75.0)
        * min(1.0, len(M) / 125.0)
        * min(1.0, cov / 14.0)
        * min(1.0, length / 0.052)
        * min(1.0, 0.008 / max(width, 1.0e-6))
        * (0.60 + 0.40 * min(1.0, support / 50.0))
    )
    return np.array([c[0], c[1], yaw, 0.0, quality], dtype=np.float64)
