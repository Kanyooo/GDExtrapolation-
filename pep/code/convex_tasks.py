"""Run in VS Code with NumPy, SciPy and scikit-learn. All data ship with sklearn.

Protocol: three smooth convex empirical risks, five fixed 80% subsets, eight h,
same full gradients, zero start, common certified L. The same subset defines
the objective and all diagnostics. Outcomes are optimization metrics.
A target is set by GD's gradient norm after 20 active periods; follow both
methods for an additional 20 periods and evaluate targets at even budgets.
"""
from fractions import Fraction

import numpy as np
from scipy.special import expit, logsumexp
from sklearn.datasets import load_breast_cancer, load_diabetes, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


STEPS = ("0.5", "1", "1.221", "1.5", "1.6", "1.75", "1.9", "1.99")
SEEDS = tuple(range(5))
LOADERS = {"breast_cancer_logistic": load_breast_cancer,
           "diabetes_ridge": load_diabetes, "digits_softmax": load_digits}


def plan(step):
    h = Fraction(step)
    m = 1
    while abs(1-h)**(2*m)*(1+2*m*h) > 1:
        m += 1
    return m, float(1+(2-h)/(4*h))


def task(name, seed):
    X, labels = LOADERS[name](return_X_y=True)
    train, _ = train_test_split(np.arange(len(X)), train_size=0.8,
                                random_state=seed,
                                stratify=None if name == "diabetes_ridge" else labels)
    X = np.ascontiguousarray(StandardScaler().fit_transform(X[train]))
    labels = labels[train]
    n, dim = X.shape
    gram = X.T @ X/n
    peak = np.linalg.eigvalsh(gram)[-1]
    curvature = {"breast_cancer_logistic": .25, "diabetes_ridge": 1.,
                 "digits_softmax": .5}[name] * peak
    penalty = curvature / 1000
    L = float(curvature + penalty)

    if name == "diabetes_ridge":
        y = (labels-labels.mean())/labels.std()
        xy = X.T @ y/n
        hessian = gram + penalty*np.eye(dim)

        def gradient(w):
            return hessian @ w - xy

        def objective(w):
            return .5*(np.mean((X @ w-y)**2)+penalty*np.sum(w*w))

        w0 = np.zeros(dim)
    elif name == "breast_cancer_logistic":
        y = labels.astype(float)

        def gradient(w):
            return X.T @ (expit(X @ w)-y)/n+penalty*w

        def objective(w):
            scores = X @ w
            return np.mean(np.logaddexp(0.,scores)-y*scores)+.5*penalty*np.sum(w*w)

        w0 = np.zeros(dim)
    else:
        classes = len(np.unique(labels))
        idx = np.arange(n)

        def gradient(w):
            scores = X @ w
            probabilities = np.exp(scores-scores.max(axis=1,keepdims=True))
            probabilities /= probabilities.sum(axis=1,keepdims=True)
            probabilities[idx,labels] -= 1
            return X.T @ probabilities/n+penalty*w

        def objective(w):
            scores = X @ w
            return np.mean(logsumexp(scores,axis=1)-scores[idx,labels])+.5*penalty*np.sum(w*w)

        w0 = np.zeros((dim,classes))
    return w0, gradient, objective, L, float(penalty), n


