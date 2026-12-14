"""Finite sufficient test for the Huber gradient bound after terminal extrapolation.

Requires Python 3 and NumPy. Running the file writes gh-finite-test.json next
to the script. See Appendix D.3 of the paper.
The reported values are numerically tested gains, not exact thresholds or
interval-arithmetic certificates. The scalar argument alpha is N*(c-1).
"""
from pathlib import Path
import json
import math
import numpy as np


def parameters(h):
    if not (0 < h < 2):
        raise ValueError("Require 0 < h < 2")
    lam = 1.0 / h
    gamma = max(1.0 - lam, 0.0) / (2.0 * lam - 1.0)
    constant = lam if lam >= 1.0 else math.sqrt(2.0 * lam - 1.0)
    return lam, gamma, constant


def choose_prefix(h):
    """Return a fixed prefix p and a strict lower bound eta on lambda-1/H_p.

    For h>1 the auxiliary H in (h,2) is chosen so 1/H is halfway
    between 1/h and 1/2. Enlarge p until (H-1)^p (1+pH) < 1.
    """
    lam, gamma, _ = parameters(h)
    if h <= 1:
        return 0, 0.0
    H = 2 / (lam + 0.5)
    p = math.floor(gamma + 1.0) + 1
    while p * math.log(H - 1.0) + math.log1p(p * H) >= -1e-10:
        p += 1
    return p, lam - 1.0 / H


def suffix_weights(h, m):
    lam, _, _ = parameters(h)
    if m < 1:
        raise ValueError("Require m >= 1")
    if lam <= 1.0:
        if m != 1:
            raise ValueError("Use m=1 for h>=1")
        return np.ones(1)
    j = np.arange(1.0, m + 1.0)
    w = j * np.power(1.0 - 1.0 / lam, j - 1.0)
    return w / w.sum()


def make_prefix(t, h):
    lam, gamma, _ = parameters(h)
    prefix, eta = choose_prefix(h)
    if t <= prefix:
        raise ValueError("Ordinary prefix too short for the chosen history estimate")
    # Compute B_i, p_i and D_i from the weighted history inequality.
    i = np.arange(t, dtype=np.float64)
    n = t - i
    kappa = 2.0 * i + lam - gamma
    kappa[:prefix] = eta
    B = np.cumsum(kappa) / (n + gamma)
    p = (B + kappa) / (n + gamma + 1.0)
    # Represent D_i' as D_i * (1 - tau * loss_i) for stability.
    scale = n * (n - 1.0)
    D = scale * ((n - 1.0) * p + B)
    D[-1] = lam * p[-1]
    return t * t / D, scale / D


def matrix(h, N, alpha, w, prefix_data):
    """Matrix of the finite certificate/N^2 for variables (A/N, u_1,...,u_m).

    Returns (minimum relative prefix weight, matrix). A nonpositive
    prefix weight gives no certificate and no matrix.
    """
    if alpha < 0:
        raise ValueError("Require alpha >= 0")
    lam = 1.0 / h
    m = len(w)
    t = N - m
    delta = alpha / N
    T = N + alpha + lam
    tau = T * delta
    base, loss = prefix_data
    relative = 1 - tau * loss
    relative_min = float(np.min(relative))
    if relative_min <= 0:
        return relative_min, None
    QA = 1.0 / np.sum(base / relative) - tau / t
    # d = delta * [A + t u_m + sum_{j<=m}u_j].
    d = np.full(m + 1, delta)
    d[0] = alpha
    d[m] += delta * t
    coeff = ((t * (t + lam) + tau * t) * w + T * (1 + delta)) / N**2
    mat = np.zeros((m + 1, m + 1))
    mat[0, 0] = QA
    for j in range(1, m + 1):
        scale = coeff[j - 1] / (j + alpha)
        mat[j, j] += (2.0 * lam + j + alpha - 2.0) * scale
        direction = d.copy()
        direction[1:j] += 1
        mat[j, :] -= scale * direction
        mat[:, j] -= scale * direction
        mat[j, j] -= T * (1 + delta) / N**2
    mat[m, m] -= tau * t / N**2
    mat[m, 0] -= tau / N
    mat[0, m] -= tau / N
    return relative_min, mat


def check(h, N, alpha, m=1):
    """Direct single-coefficient test. Positive margins are sufficient."""
    w = suffix_weights(h, m)
    gap, mat = matrix(h, N, alpha, w, make_prefix(N - m, h))
    eig = None if mat is None else float(np.linalg.eigvalsh(mat)[0])
    return gap, eig


def propose(h, N, max_tail=12):
    """Search for a positive test point, then check it directly with slack.

    No monotonicity of the finite test is required for validity.
    """
    _, _, constant = parameters(h)
    reference = constant / math.sqrt(math.log(N))
    best = None
    for m in range(1, (max_tail if h < 1 else 1) + 1):
        w = suffix_weights(h, m)
        data = make_prefix(N - m, h)

        def passes(alpha):
            gap, mat = matrix(h, N, alpha, w, data)
            return gap > 1e-9 and np.linalg.eigvalsh(mat)[0] > 1e-11

        if not passes(0.0):
            continue
        lo, hi = 0.0, 2 * reference
        for _ in range(30):
            mid = (lo + hi) / 2.0
            if passes(mid):
                lo = mid
            else:
                hi = mid
        if best is None or lo > best[0]:
            best = (lo, m)
    if best is None:
        raise ArithmeticError("No passing coefficient found for chosen tail range")
    alpha = float(f"{0.99 * best[0]:.8g}")
    gap, eig = check(h, N, alpha, best[1])
    assert gap > 1e-9 and eig is not None and eig > 1e-11
    p, eta = choose_prefix(h)
    return dict(h=h, N=N, initial_prefix=p, initial_weight=eta,
                suffix_length=best[1], alpha=alpha, c=1+alpha/N,
                min_relative_prefix_weight=gap, min_eigenvalue=eig,
                asymptotic_equivalent=reference, alpha_to_asymptotic=alpha/reference)


if __name__ == "__main__":
    rows = []
    for h in (0.5, 1.0, 1.221, 1.5, 1.9):
        for N in (10_000, 100_000, 1_000_000):
            row = propose(h, N)
            print(json.dumps(row), flush=True)
            rows.append(row)
    path = Path(__file__).with_name("gh-finite-test.json")
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
