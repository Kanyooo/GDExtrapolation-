"""Verify finite-budget brackets for the optimal terminal gain (Python standard library).

Use the finite-amplitude planar construction in the proof for h=1 and
the interval checks in the numerical appendix. All coefficient subintervals
are covered. No SDP, interpolation between sampled factors, or floating-point
optimization is used to validate an upper bound. The harmonic sum is evaluated directly with integer
floors, and upper-bound verification uses rational arithmetic throughout.
"""

import json
from decimal import Decimal
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path


GRID = 10**24
ROOT_GRID = 10**8
GAMMA = F(11, 10)
TARGETS = {100: "0.449740", 320: "0.396775", 1000: "0.362215",
           10000: "0.315832", 100000: "0.284500", 1000000: "0.261098"}


def down(x):
    return F((x.numerator * GRID) // x.denominator, GRID)


def up(x):
    return -down(-x)


@lru_cache(maxsize=None)
def harmonic(n, a):
    """Enclose the defining finite sum with integers, without transcendental evaluations."""
    t = n + 1 + a
    p, q = t.numerator, t.denominator
    numerator = GRID * p
    # D_j=(2j+1)p-2j(j+1)q. Successive first differences decrease by 4q.
    denominator = p
    increment = 2*p - 4*q
    decrement = 4*q
    total = 0
    for _ in range(n):
        total += numerator // denominator
        denominator += increment
        increment -= decrement
    return F(total, GRID), F(total+n, GRID)


def a_factor(n, a):
    return a*a + a*(1+a)**2/n


def endpoint_bracket(n):
    # Strictly increasing A*H=1 defines the endpoint. Both signs at the
    # final decimal brackets are independently checked.
    left, right = 0, ROOT_GRID
    while right - left > 1:
        middle = (left+right)//2
        a = F(middle, ROOT_GRID)
        if a_factor(n, a)*harmonic(n, a)[1] <= 1:
            left = middle
        else:
            right = middle
    lo, hi = F(left, ROOT_GRID), F(right, ROOT_GRID)
    assert a_factor(n, lo)*harmonic(n, lo)[1] <= 1
    assert a_factor(n, hi)*harmonic(n, hi)[0] >= 1
    return lo, hi


def verify_cell(n, left, right, target):
    # H(a)=sum T/[(2j+1)T-2j(j+1)] is nonincreasing in a.
    h_lo, h_hi = harmonic(n, right)[0], harmonic(n, left)[1]
    t_lo, t_hi = n+1+left, n+1+right
    c_lo, c_hi = 1+left/n, 1+right/n
    neg = 1/h_lo - a_factor(n, left)
    if neg >= 0:
        return False
    q_hi = up(c_lo*neg/(1+right)**2)
    b_hi = up((c_hi + max(0, a_factor(n, right)-1/h_hi)/(1+left)**2)/(2*t_lo))
    u0_hi = up(c_hi/t_lo + (1-1/t_hi)/((1+left)*h_lo))
    a0_hi = up(c_hi*u0_hi/t_lo)
    d_lo, d_hi = (3+2*left)*n-(1+left), (3+2*right)*n-(1+right)
    ul_hi = up((right/n + (right+2)/(d_lo*h_lo))/(1+left))
    support_lo = down((left+2)/(d_hi*h_hi))
    # Choose one amplitude for the entire cell. Positive eta ensures the
    # box endpoints and the last normal-order condition are strict.
    eta = F(999999999, 1000000000)
    feasible = min(1/(GAMMA*a0_hi), (1-1/GAMMA)*n/(GAMMA*b_hi),
                   support_lo/(GAMMA*(right/n)*b_hi*ul_hi))
    cb2 = up((c_hi*b_hi)**2)
    s = down(min(eta*feasible, -q_hi/(2*cb2)))
    if s <= 0:
        return False
    # Expand T^2-(n+1+target)^2 before computing the sign.
    diff = (right-target)*(2*(n+1)+right+target) + s*q_hi + s*s*cb2
    return diff <= 0


def certify(n, limit):
    lo, hi = endpoint_bracket(n)
    target = F(limit)
    stack = [(target, F(1), 0)]
    leaves = depth = 0
    while stack:
        l, r, d = stack.pop()
        if verify_cell(n, l, r, target):
            leaves += 1
            depth = max(depth, d)
            continue
        if d >= 34:
            raise ValueError(f"N={n}: target not verified near a={float(l):.10f}")
        m = (l+r)/2
        stack.extend(((l, m, d+1), (m, r, d+1)))
    def decimal_string(x, digits):
        return f"{Decimal(x.numerator)/Decimal(x.denominator):.{digits}f}"
    return {"N": n, "lower": decimal_string(lo, 8), "endpoint_upper": decimal_string(hi, 8),
            "upper": limit, "max_gap": decimal_string(target-lo, 8),
            "verified_cells": leaves, "max_dyadic_depth": depth}


def main():
    rows = []
    for n, limit in TARGETS.items():
        row = certify(n, limit)
        rows.append(row)
        print(row, flush=True)
        harmonic.cache_clear()
    result = {"gamma": "11/10", "coefficient": "alpha=N(c-1)",
              "domain": "0 <= alpha <= upper: Huber; upper <= alpha <= 1: planar; alpha >= 1: quadratic",
              "dimension": "all fixed d >= 2, and unrestricted dimension", "rows": rows}
    assert result == json.loads((Path(__file__).parent / "data" / "finite_gain_bounds.json").read_text())
    print("All six verified intervals match the archived endpoints and counts.")


if __name__ == "__main__":
    main()
