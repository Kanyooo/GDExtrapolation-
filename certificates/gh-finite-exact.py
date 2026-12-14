"""Independent exact verification of every passing point in gh-finite-test.json.

Only Python standard library is needed. Run this file after gh-finite-test.py.
The proposed h and alpha are interpreted exactly as the finite decimals in
the JSON. The verification rounds each positive t^2 / D_i' upward to the
next multiple of 2^(-80) using integer arithmetic, providing a rigorous lower
bound for Q_A. All other calculations, including LDL pivots, use rationals.
"""
from fractions import Fraction as Q
from math import lcm
from pathlib import Path
import json

BITS = 80


def lower_Q(t, lam, tau, p):
    """Lower bound for Q_A, with p the length of the initial history estimate."""
    gamma = max(1-lam, Q(0)) / (2*lam-1)
    if lam >= 1:
        assert p == 0
        eta = Q(0)
    else:
        H = 2/(lam+Q(1, 2))
        assert p > gamma+1 and (H-1)**p*(1+p*H) < 1 and 1/lam < H < 2
        eta = lam-1/H
    assert 0 <= p < t
    L = lcm(lam.denominator, gamma.denominator, eta.denominator)
    g, k, e = int(gamma*L), int((lam-gamma)*L), int(eta*L)
    num, den = tau.numerator, tau.denominator
    z = total = 0
    factor = (t*t) << BITS
    for i in range(t):
        n = t-i
        ki = e if i < p else 2*i*L+k
        assert ki > 0
        z += ki
        G = n*L+g
        P = G+L
        # B_i = z/G, p_i = (ki G + z L)/(G P).
        pnum = ki*G + z*L
        pden = G*P
        if n > 1:
            dnum = n*(n-1)*(((n-1)*pnum+z*P)*den-num*pden)
            dden = den*pden
        else:
            dnum = lam.numerator*pnum
            dden = lam.denominator*pden
        assert dnum > 0
        total += (factor*dden + dnum-1)//dnum
    return Q(1 << BITS, total)-tau/t


def verify(h, N, alpha, m, p):
    lam = 1/h
    assert 0 < h < 2 and 1 <= m < N and alpha >= 0
    assert m == 1 or lam > 1
    t, delta, T = N-m, alpha/N, N+alpha+lam
    tau = T*delta
    QA = lower_Q(t, lam, tau, p)
    w = [j*(1-h)**(j-1) for j in range(1, m+1)]
    w = [a/sum(w) for a in w]
    # Evaluate the exact lower bound on the finite certificate on vectors (A/N,u_1,...,u_m).
    def form(x):
        A, u = N*x[0], x[1:]
        d = delta*(A+t*u[-1]+sum(u))
        result = QA*A*A - T*(1+delta)*sum(y*y for y in u)
        result -= tau*(t*u[-1]**2+2*A*u[-1])
        for j, y in enumerate(u, 1):
            b = (t*(t+lam)+tau*t)*w[j-1]+T*(1+delta)
            J = ((2*lam+j+alpha-2)*y*y-2*y*(d+sum(u[:j-1])))/(j+alpha)
            result += b*J
        return result/(N*N)

    indices = range(m+1)
    basis = [[Q(j == i) for j in indices] for i in indices]
    diag = [form(e) for e in basis]
    mat = [[(form([a+b for a,b in zip(e, v)])-diag[i]-diag[j])/2
            for j,v in enumerate(basis)] for i,e in enumerate(basis)]
    pivots = []
    for k in indices:
        pivot = mat[k][k]
        assert pivot > 0, (h,N,alpha,k,pivot)
        pivots.append(pivot)
        for i in range(k+1,m+1):
            for j in range(k+1,m+1):
                mat[i][j] -= mat[i][k]*mat[k][j]/pivot
    return min(pivots)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run Python without -O so all verification checks apply")
    path = Path(__file__).with_name("gh-finite-test.json")
    rows = json.loads(path.read_text(), parse_float=Q)
    report = []
    for row in rows:
        h, N, alpha = row["h"], row["N"], row["alpha"]
        m, p = row["suffix_length"], row["initial_prefix"]
        smallest = verify(h, N, alpha, m, p)
        report.append(dict(h_exact=str(h), N=N, alpha_exact=str(alpha),
                           c_exact=str(1+alpha/N), suffix=m, prefix=p,
                           smallest_LDL_pivot_exact=str(smallest),
                           smallest_LDL_pivot_display=float(smallest)))
        print(f"PASS  h={float(h)}  N={N}  alpha={float(alpha)}  min pivot={float(smallest):.5g}",flush=True)
    out = path.with_name("gh-finite-exact.json")
    out.write_text(json.dumps(dict(precision_bits=BITS, passed=report), indent=2)+"\n")
