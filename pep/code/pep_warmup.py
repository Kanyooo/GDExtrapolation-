"""Small-budget performance estimation of the switched two-step method.

Open in VS Code and run with NumPy, SciPy, CVXPY and Clarabel available.
The Gram SDP includes both GD queries in every block, the returned point and
a minimizer. The gradient at the returned point serves only as a performance
metric. The admissible class has L=D=1 in unrestricted finite dimension.
"""
import math
import warnings
from fractions import Fraction
from itertools import permutations

import cvxpy as cp
import numpy as np
from scipy import sparse



def design(step):
    h = Fraction(step)
    pairs = 1
    while abs(1-h)**(2*pairs)*(1+2*h*pairs) > 1:
        pairs += 1
    return 2*pairs, 1+(2-h)/(4*h)


def sample_points(h, coefficients, scale):
    calls = 2*len(coefficients)
    dimension = calls+2
    basis = np.eye(dimension)
    anchor = scale*basis[0]
    gradients = [*basis[1:], np.zeros(dimension)]
    points = []
    for block, coefficient in enumerate(coefficients):
        first, second = gradients[2*block:2*block+2]
        middle = anchor-h*first
        end = middle-h*second
        points.extend((anchor, middle))
        anchor = anchor+coefficient*(end-anchor)
    points.extend((anchor, np.zeros(dimension)))
    return points, gradients


def solve_pep(h, coefficients):
    calls = 2*len(coefficients)
    dimension = calls+2
    # Changing the units of x0 keeps numerical objectives near 1.
    scale = 1+h*calls
    points, gradients = sample_points(h, coefficients, scale)
    rows, balances = [], []
    value_units = np.eye(dimension)[:, :-1]  # f*=0
    for i, j in permutations(range(dimension), 2):
        dx = points[i]-points[j]
        dg = gradients[i]-gradients[j]
        outer = np.outer(gradients[j], dx)
        rows.append(((outer+outer.T+np.outer(dg, dg))/2).ravel())
        balances.append(value_units[i]-value_units[j])
    lhs, rhs = sparse.csr_matrix(balances), sparse.csr_matrix(rows)
    gram = cp.Variable((dimension, dimension), symmetric=True)
    values = cp.Variable(dimension-1)
    interpolation = lhs@values >= rhs@cp.vec(gram, order="C")
    # Homogeneity permits fixing the output norm and minimizing initial
    # radius. The reciprocal radius gives the worst norm for unit radius.
    normalization = gram[-1,-1] == 1
    problem = cp.Problem(cp.Minimize(gram[0,0]),
                         [normalization, interpolation, gram >> 0])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        problem.solve(solver="CLARABEL", max_threads=1, max_iter=350,
                      tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    if problem.status not in {"optimal", "optimal_inaccurate"}:
        raise RuntimeError(f"Clarabel returned {problem.status} for N={calls}, h={h}")
    # The normalization equality is the only nonzero constant in the SDP.
    # Consequently its negative dual multiplier is the dual objective.
    primal = float(problem.value)
    dual = -float(normalization.dual_value)
    slack = lhs@values.value-rhs@gram.value.ravel()
    return {
        "status": problem.status,
        "gradient_norm": 1/(scale*math.sqrt(primal)),
        "scaled_primal_objective": primal,
        "scaled_dual_objective": dual,
        "absolute_primal_dual_gap": abs(primal-dual),
        "min_interpolation_slack": float(min(slack)),
        "min_gram_eigenvalue": float(np.linalg.eigvalsh(gram.value)[0]),
        "output_normalization_error": abs(float(gram.value[-1,-1])-1),
    }


