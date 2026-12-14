"""Paired controls for the last true squared gradient on f(x)=x^2/2.

Requirements: Python 3.10+ and NumPy. Run this file without arguments.
All outputs are written alongside this file. Columns labeled 'pe_minus'
refer to pairwise differences on the same independent Gaussian paths.
"""
import csv
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

import numpy as np

DEST = Path(__file__).resolve().parent
C = F(6, 5)
SEED = 20261212
N_PATHS = 2**20
BATCH = 2**14
BUDGETS = (2, 4, 6, 8, 10, 20, 40)
METHODS = ("sgd", "pe", "matched")
CONDITIONS = [(F(1, 2), F(1, 10**i)) for i in (3, 2, 1)] + [
    (h, F(1, 100)) for h in (F(1), F(5, 4))
]


def constants(h):
    """Return (multiplier per pair, stationary second moment / sigma^2)."""
    g = C * h
    assert 0 < h < 2 / C and C < 2 and (2*C-1)*h < 2
    rho = (1-h)**2
    r = 1-C+C*rho
    stationary = g*g*(1+rho)/(1-r*r)
    matched = g/(2-g)
    assert stationary / matched - 1 == (
        2*h*(1-h)*(C-1)/((2-h)*(2-g*(2-h)))
    )
    return {"sgd": (rho, h/(2-h)), "pe": (r, stationary),
            "matched": ((1-g)**2, matched)}


def exact(h, sigma, n, method):
    # For n=2m, the contribution of x_0^2=1 is (q^m)^2=q^n.
    q, S = constants(h)[method]
    return q**n + (1-q**n)*S*sigma**2


def write_csv(name, rows):
    with (DEST / name).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    # Every row is one independent path. Noise is shared across methods
    # and settings but independent across calls and across rows.
    assert N_PATHS % BATCH == 0
    rng = np.random.Generator(np.random.PCG64(SEED))
    records = {}
    for b in range(N_PATHS // BATCH):
        noises = rng.standard_normal((max(BUDGETS), BATCH))
        for h, sigma in CONDITIONS:
            t, c, s = float(h), float(C), float(sigma)
            ts = float(h*C)
            x = np.ones(BATCH)
            y = np.ones(BATCH)
            z = np.ones(BATCH)
            for n in range(2, max(BUDGETS)+1, 2):
                prev = y.copy()
                for i in (n-2, n-1):
                    noise = s*noises[i]
                    # Two independent oracle calls, with common random
                    # numbers across runs. All three methods use the
                    # gradient at their own current iterate.
                    x -= t*(x + noise)
                    y -= t*(y + noise)
                    z -= ts*(z + noise)
                y = prev + c*(y-prev)
                if n not in BUDGETS:
                    continue
                samples = (x*x, y*y, z*z)
                for name, a in zip(
                    METHODS+("pe_minus_sgd", "pe_minus_matched"),
                    samples+(samples[1]-samples[0], samples[1]-samples[2])
                ):
                    key = (h, sigma, n, name)
                    rec = records.setdefault(key, np.zeros(2))
                    rec[0] += a.sum()
                    rec[1] += (a*a).sum()
    moments = []
    means = []
    comparisons = []
    for (h, sigma, n, name), (total, sq) in records.items():
        est = total / N_PATHS
        se = sqrt(max(0.0, (sq/N_PATHS-est**2)/(N_PATHS-1)))
        if name in METHODS:
            truth = exact(h, sigma, n, name)
        else:
            alt = name.replace("pe_minus_", "")
            truth = exact(h, sigma, n, "pe")-exact(h, sigma, n, alt)
        z_score = (est-float(truth))/se
        assert abs(z_score) < 6
        data = dict(
            h=float(h), sigma=float(sigma), N=n, statistic=name,
            exact=float(truth), estimate=est, standard_error=se, z=z_score,
            exact_scaled=float(truth/sigma**2),
            estimated_scaled=est / float(sigma**2),
            se_scaled=se / float(sigma**2)
        )
        moments.append(data)
        (means if name in METHODS else comparisons).append(data)
    write_csv("moments.csv", means)
    write_csv("paired_differences.csv", comparisons)
    limits = []
    for h in (F(1, 2), F(1), F(5, 4)):
        spec = constants(h)
        for name in METHODS:
            q, S = spec[name]
            state = dict(h=str(h), method=name, pair_multiplier=str(q),
                         variance_factor=str(S),
                         ratio_pe_to_method=str(spec["pe"][1]/S))
            limits.append(state)
    write_csv("stationary.csv", limits)
    cross = []
    h = F(1, 2)
    q, S = constants(h)["pe"]
    for n in BUDGETS:
        for alt in ("sgd", "matched"):
            b, T = constants(h)[alt]
            # PE has lower squared bias and higher cumulative variance.
            delta_v = S*(1-q**n) - T*(1-b**n)
            assert delta_v > 0 and b**n > q**n
            threshold = (b**n-q**n)/delta_v
            cross.append(dict(h=float(h), N=n, alternative=alt,
                              sigma_equal=sqrt(float(threshold))))
    write_csv("crossovers.csv", cross)
    print(f"NumPy {np.__version__}, {N_PATHS} paths, seed {SEED}.")
    print(f"Max |z| among {len(means)} means: {max(abs(d['z']) for d in means):.4f}")
    print(f"Max |z| among {len(comparisons)} paired contrasts: "
          f"{max(abs(d['z']) for d in comparisons):.4f}")
    print("MSE / sigma^2: exact (MC estimate ± SE)")
    for h, s in CONDITIONS:
        for n in BUDGETS:
            if (s==F(1, 100) and h==F(1,2) and n in (6, 8, 10)) or (
                    s==F(1, 100) and n==40) or (s!=F(1, 100) and n==6):
                row = [d for d in means if d["N"]==n and d["h"]==float(h)
                       and d["sigma"]==float(s)]
                print(float(h), float(s), n, " ".join(
                    f"{d['exact_scaled']:.6g} ({d['estimated_scaled']:.6g} ± {d['se_scaled']:.3g})"
                    for d in row))


if __name__ == "__main__":
    run()
