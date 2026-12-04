"""Checks of the nested REML fit: dense Gaussian likelihood and recovery of simulated components."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from analysis import variance_reml_nested as vn


def dense_objective(y, v):
    """-2 REML log-likelihood from the full N x N covariance (no spectral shortcut)."""
    a, b, r = y.shape
    i, j, k = (x.ravel() for x in np.indices(y.shape))
    same = lambda x: x[:, None] == x[None, :]
    cov = (
        v[0] * same(i)
        + v[1] * same(j)
        + v[2] * same(i * b + j)
        + v[3] * same(j * r + k)
        + v[4] * np.eye(y.size)
    )
    factor = cho_factor(cov)
    one = np.ones(y.size)
    inv_one = cho_solve(factor, one)
    inv_y = cho_solve(factor, y.ravel())
    return (
        2 * np.log(np.diag(factor[0])).sum()
        + np.log(one @ inv_one)
        + y.ravel() @ inv_y
        - (one @ inv_y) ** 2 / (one @ inv_one)
    )


def dense_check(y, starts=3, seed=0):
    """Compare spectral and dense objectives at the fit, and the fit with a dense optimiser.

    Returns (max |spectral + log N - dense| over test points, fitted dense objective,
    best dense optimum found by L-BFGS-B from several starts).
    """
    fit = vn.fit(y)
    v = fit["variance"]
    ss, df = vn.sufficient(y)
    rng = np.random.default_rng(seed)
    points = [v] + [v + rng.uniform(0, v.max(), 5) for _ in range(3)]
    gap = max(
        abs(vn.objective(p, ss, df, *y.shape) + np.log(y.size) - dense_objective(y, p))
        for p in points
    )
    scale = y.var()
    best = np.inf
    for s in range(starts):
        x0 = rng.uniform(0.05, 0.5, 5)
        res = minimize(
            lambda x: dense_objective(y / np.sqrt(scale), x),
            x0,
            method="L-BFGS-B",
            bounds=[(0, None)] * 4 + [(1e-8, None)],
            options=dict(ftol=1e-12, gtol=1e-8),
        )
        best = min(
            best, res.fun + (y.size - 1) * np.log(scale)
        )  # undo the scaling of y (REML: N-1)
    fitted = dense_objective(y, v)
    return gap, fitted, best


def simulate(variances, a, b, r, reps, rng):
    sd = np.sqrt(np.asarray(variances, float))
    E = rng.normal(size=(reps, a, 1, 1)) * sd[0]
    S = rng.normal(size=(reps, 1, b, 1)) * sd[1]
    ES = rng.normal(size=(reps, a, b, 1)) * sd[2]
    D = rng.normal(size=(reps, 1, b, r)) * sd[3]
    e = rng.normal(size=(reps, a, b, r)) * sd[4]
    return E + S + ES + D + e


def simulation_recovery(truth=(0.02, 0.3, 0.1, 0.3, 0.2), a=10, b=12, r=5, reps=2000, seed=11):
    """Mean REML estimate over simulated balanced data with known components."""
    rng = np.random.default_rng(seed)
    y = simulate(truth, a, b, r, reps, rng)
    est = vn.fit(y)["variance"]
    return np.asarray(truth), est.mean(axis=0), est.std(axis=0) / np.sqrt(reps)
