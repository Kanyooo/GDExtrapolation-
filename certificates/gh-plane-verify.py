"""Numerical checks of the finite planar construction in Appendix A.4 of the paper.

The finite checks below are diagnostics, not certificates of the asymptotics.
Coordinates use the F=hf normalization of the proof.
"""
from math import log, sqrt
from pathlib import Path
import json
import numpy as np


def backsum(v):
    return np.cumsum(v[::-1])[::-1]


def check_profile(h, n, b_ratio):
    lam = 1 / h
    nu = min(lam, 2 * lam - 1)
    threshold = lam if lam >= 1 else sqrt(nu)
    a = b_ratio * threshold / sqrt(log(n))
    sigma = max(20 * lam + 4, 2 * lam**2)
    delta = a / n
    c = 1 + delta
    total = n + a + lam
    vn = delta / (nu + a)
    beta = (nu - lam) * vn
    i = np.arange(n, dtype=float)
    j = n - i
    r = j + a
    length = r + lam
    d = 1 / ((i + sigma) * (j + sigma))
    d *= nu / (total * (nu + a) * np.sum(d))
    v = vn + backsum(d)
    u = v + (length - 1) * d
    diff = np.append(u[:-1] - u[1:], u[-1])
    y = length * v + beta
    Y = y - lam * u
    t = Y / r
    gap = length * (length - 1) * d / r
    B = np.sum((i + 1) * t * diff)
    Q = c**2 - 2 * c * total * B
    correction = ((1 - lam) * length * d + beta) / r
    B0 = total * v[0] ** 2 / 2 + (2 * n - total) * vn**2 / 2 - np.sum(
        ((i + 1) * length - total / 2) * d**2
    )
    assert abs((B0 + np.sum((i + 1) * correction * diff)) / B - 1) < 1e-10
    assert abs(np.sum(u) - 1) < 1e-11
    assert np.min(diff) > 0 and np.min(Y) > 0
    assert np.max(lam * diff[:-1] / gap[:-1]) < 1
    assert np.min(t[:-1] - t[1:]) > 0
    data = dict(h=h, N=n, threshold=threshold, b_ratio=b_ratio, alpha=a, Q=Q)
    if Q >= 0:
        return data
    # An amplitude slightly above the distance-improvement threshold is sufficient
    # at these finite budgets. The asymptotic proof uses a uniform, larger amplitude.
    s = 2.5 * n * a / (-Q)
    p = np.ones(n)
    for iteration in range(100):
        # R = lambda + delta*sum(p) + sum_{k>i}p_k + (1-lambda)*p_i
        R = lam + delta * np.sum(p) + backsum(p) - lam * p
        slopes = Y / R
        new = 1 - s * backsum(slopes * diff)
        resid = np.max(np.abs(new - p))
        if resid < 1e-13:
            break
        p = new
    assert resid < 1e-12
    # Positive normals, decreasing slopes and edge orthogonality certify the
    # support inequalities for all pairs in exact arithmetic.
    assert min(np.min(p), np.min(R)) > 0
    assert np.min(slopes[:-1] - slopes[1:]) > 0
    ortho = np.max(np.abs(np.append(p[:-1] - p[1:], p[-1] - 1) + s * slopes * diff))
    assert ortho < 1e-12
    x0norm = np.hypot(lam + c * np.sum(p), c * sqrt(s))
    data.update(
        s=s, min_p=float(np.min(p)), fixed_point_residual=float(resid),
        normalized_edge_residual=float(ortho),
        min_slope_gap=float(np.min(slopes[:-1] - slopes[1:])),
        distance_deficit=float(n + lam - x0norm),
        bound_on_gain=float(x0norm - (n + lam)),
    )
    assert x0norm < n + lam
    return data


if __name__ == "__main__":
    cases = [check_profile(h, n, ratio)
             for h in (0.5, 0.8, 1.0, 1.221, 1.5, 1.9)
             for n in (10000, 100000)
             for ratio in (2.0, 2.5)]
    assert all('distance_deficit' in x for x in cases)
    destination = Path(__file__).with_suffix('.json')
    destination.write_text(json.dumps(cases, indent=2) + '\n')
    print("Checked", len(cases), "profiles.")
    print("Largest normalized edge residual", max(x["normalized_edge_residual"] for x in cases))
    print("Smallest distance deficit", min(x["distance_deficit"] for x in cases))
