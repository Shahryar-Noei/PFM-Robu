"""Balanced Gaussian REML with a seed-within-setting term shared by all encoders.

Model, per task and head:

    y_ijk = mu + E_i + S_j + ES_ij + D_jk + e_ijk

i = encoder (a), j = setting (b), k = seed (r). D_jk is the shift that one
seed's source allocation induces in every encoder of a setting. All effects are
independent zero-mean Gaussians; mu is a fixed intercept.

The complete balanced grid diagonalises the covariance into five orthogonal
strata. With variances (E, S, ES, D, e) the stratum eigenvalues (expected mean
squares) are

    E   a-1           e + r ES + b r E
    S   b-1           e + a D + r ES + a r S
    ES  (a-1)(b-1)    e + r ES
    D   b(r-1)        e + a D
    e   (a-1)b(r-1)   e

and -2 x REML log-likelihood is, up to a constant,
sum_s df_s log(lambda_s) + SS_s / lambda_s. It is minimised over non-negative
variances with L-BFGS-B (analytic gradient, several starts). Negative ANOVA
moment estimates are never clipped; they are only used as starting values.

With D fixed at zero the D and e strata pool, which reproduces the four-
component model in variance_reml.py.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

COMPONENTS = ("encoder", "setting", "interaction", "shared_seed", "encoder_seed")
STRATA = ("E", "S", "ES", "D", "e")


def design(a, b, r):
    """Rows: strata; columns: variance components. lambda = design @ variances."""
    return np.array(
        [
            [b * r, 0, r, 0, 1],
            [0, a * r, r, a, 1],
            [0, 0, r, 0, 1],
            [0, 0, 0, a, 1],
            [0, 0, 0, 0, 1],
        ],
        dtype=float,
    )


def degrees_of_freedom(a, b, r):
    return np.array(
        [a - 1, b - 1, (a - 1) * (b - 1), b * (r - 1), (a - 1) * b * (r - 1)], dtype=float
    )


def sufficient(y):
    """Sums of squares for the five strata; the last three axes are encoder, setting, seed."""
    y = np.asarray(y, dtype=float)
    a, b, r = y.shape[-3:]
    assert a > 1 and b > 1 and r > 1 and np.isfinite(y).all()
    axes = (-3, -2, -1)
    grand = y.mean(axis=axes, keepdims=True)
    enc = y.mean(axis=(-2, -1), keepdims=True)
    sett = y.mean(axis=(-3, -1), keepdims=True)
    cell = y.mean(axis=-1, keepdims=True)
    seed = y.mean(axis=-3, keepdims=True)  # setting x seed means over encoders
    ss = np.stack(
        [
            b * r * np.square(enc - grand).sum(axis=axes),
            a * r * np.square(sett - grand).sum(axis=axes),
            r * np.square(cell - enc - sett + grand).sum(axis=axes),
            a * np.square(seed - sett).sum(axis=axes),
            np.square(y - cell - seed + sett).sum(axis=axes),
        ],
        axis=-1,
    )
    total = np.square(y - grand).sum(axis=axes)
    np.testing.assert_allclose(ss.sum(axis=-1), total, rtol=1e-10, atol=1e-12)
    return ss, degrees_of_freedom(a, b, r)


def objective(variances, ss, df, a, b, r):
    """-2 REML log-likelihood without the constant (as in variance_reml)."""
    lam = design(a, b, r) @ np.asarray(variances, dtype=float)
    return float((df * np.log(lam) + ss / lam).sum())


def moments(ss, df, a, b, r):
    """Unconstrained ANOVA moment estimates (may be negative)."""
    return np.linalg.solve(design(a, b, r), np.asarray(ss) / df)


def _fit_one(ss, df, a, b, r, fix_shared_zero=False):
    ss = np.asarray(ss, dtype=float)
    assert ss[-1] > 0, "Zero encoder-specific seed variance: degenerate REML"
    scale = ss.sum() / df.sum()
    s = ss / scale
    M = design(a, b, r)
    free = np.ones(5, bool)
    if fix_shared_zero:
        free[3] = False

    def full(x):
        v = np.zeros(5)
        v[free] = x
        return v

    def f(x):
        lam = M @ full(x)
        value = (df * np.log(lam) + s / lam).sum()
        grad_lam = df / lam - s / lam**2
        return value, (M.T @ grad_lam)[free]

    mom = moments(s, df, a, b, r)
    starts = [np.maximum(mom, 0.0) + 0.05 * mom[4], np.full(5, 0.2)]
    bounds = [(0.0, None)] * 4 + [(1e-10, None)]
    bounds = [bd for bd, keep in zip(bounds, free) if keep]
    best = None
    for start in starts:
        x0 = start[free].copy()
        x0[-1] = max(x0[-1], 1e-6)
        res = minimize(
            f,
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(ftol=1e-13, gtol=1e-9, maxiter=2000),
        )
        if best is None or res.fun < best.fun:
            best = res
    v = full(best.x)
    # Polish: Newton steps on the free, non-boundary components.
    v = _polish(v, s, df, M, free)
    return v * scale, objective(v * scale, ss, df, a, b, r)


def _polish(v, s, df, M, free, steps=20):
    active = free & (v > 1e-9 * max(v.max(), 1e-12))
    active[4] = True
    for _ in range(steps):
        lam = M @ v
        g_lam = df / lam - s / lam**2
        h_lam = -df / lam**2 + 2 * s / lam**3
        A = M[:, active]
        g = A.T @ g_lam
        H = A.T @ (h_lam[:, None] * A)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        new = v.copy()
        new[active] -= step
        if (new < 0).any() or ((M @ new) <= 0).any():
            break
        old_value = (df * np.log(lam) + s / lam).sum()
        lam_new = M @ new
        if (df * np.log(lam_new) + s / lam_new).sum() > old_value + 1e-12:
            break
        v = new
        if np.abs(step).max() < 1e-15:
            break
    return v


def fit(y, fix_shared_zero=False):
    """Fit every leading index of y (..., a, b, r). Returns variances, shares and diagnostics."""
    y = np.asarray(y, dtype=float)
    a, b, r = y.shape[-3:]
    ss, df = sufficient(y)
    flat = ss.reshape(-1, 5)
    variances = np.empty_like(flat)
    obj = np.empty(len(flat))
    for n, row in enumerate(flat):
        variances[n], obj[n] = _fit_one(row, df, a, b, r, fix_shared_zero)
    variances = variances.reshape(ss.shape)
    return dict(
        variance=variances,
        shares=variances / variances.sum(axis=-1, keepdims=True),
        objective=obj.reshape(ss.shape[:-1]),
        ss=ss,
        df=df,
        moments=np.apply_along_axis(lambda x: moments(x, df, a, b, r), -1, ss),
    )


def implied_reliability(variances, r=5):
    """Reliability of within-setting encoder ranks of the r-seed mean.

    Signal: encoder + encoder x setting. Noise: encoder-specific seed variance / r.
    The shared seed shift moves all encoders together and does not change ranks.
    """
    v = np.asarray(variances)
    signal = v[..., 0] + v[..., 2]
    return signal / (signal + v[..., 4] / r)
