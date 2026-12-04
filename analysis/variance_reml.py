"""Exact balanced crossed Gaussian REML and a two-way fixed-effects ANOVA.

Model: y_ijs = mu + encoder_i + setting_j + interaction_ij + error_ijs.
All four effects are independent zero-mean Gaussians, except fixed intercept mu.
The complete balanced design diagonalizes the covariance into four orthogonal
ANOVA subspaces. REML reduces to four mean squares subject to variance ordering.
Every active-constraint partition is enumerated (15), including boundary fits.
This fits the random-effects likelihood; it does not truncate ANOVA estimates.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import f as f_distribution

COMPONENTS = ("encoder", "setting", "interaction", "seed_residual")


def partitions(items):
    if not items:
        yield ()
        return
    first, *rest = items
    for part in partitions(rest):
        yield ((first,),) + part
        for i in range(len(part)):
            yield part[:i] + ((first,) + part[i],) + part[i + 1 :]


PARTITIONS = tuple(partitions(tuple(range(4))))
assert len(PARTITIONS) == 15


def anova_sufficient(y):
    """Return SS, degrees of freedom, mean squares; final axes encoder/setting/seed."""
    y = np.asarray(y, dtype=float)
    a, b, r = y.shape[-3:]
    assert a > 1 and b > 1 and r > 1 and np.isfinite(y).all()
    axes = (-3, -2, -1)
    grand = y.mean(axis=axes, keepdims=True)
    encoder = y.mean(axis=(-2, -1), keepdims=True)
    setting = y.mean(axis=(-3, -1), keepdims=True)
    cell = y.mean(axis=-1, keepdims=True)
    ss = np.stack(
        [
            b * r * np.square(encoder - grand).sum(axis=axes),
            a * r * np.square(setting - grand).sum(axis=axes),
            r * np.square(cell - encoder - setting + grand).sum(axis=axes),
            np.square(y - cell).sum(axis=axes),
        ],
        axis=-1,
    )
    df = np.array([a - 1, b - 1, (a - 1) * (b - 1), a * b * (r - 1)], dtype=float)
    total = np.square(y - grand).sum(axis=axes)
    np.testing.assert_allclose(ss.sum(axis=-1), total, atol=1e-10, rtol=1e-10)
    return ss, df, ss / df


def moments(ms, a, b, r):
    """Unconstrained random-effects ANOVA moment estimates; negatives are retained."""
    return np.stack(
        [
            (ms[..., 0] - ms[..., 2]) / (b * r),
            (ms[..., 1] - ms[..., 2]) / (a * r),
            (ms[..., 2] - ms[..., 3]) / r,
            ms[..., 3],
        ],
        axis=-1,
    )


def spectral_variances(vc, a, b, r):
    """Covariance eigenvalues for encoder, setting, interaction and residual spaces."""
    vc = np.asarray(vc)
    residual = vc[..., 3]
    interaction = residual + r * vc[..., 2]
    return np.stack(
        [interaction + b * r * vc[..., 0], interaction + a * r * vc[..., 1], interaction, residual],
        axis=-1,
    )


def reml_from_sufficient(ss, df, a, b, r):
    ss = np.asarray(ss, dtype=float)
    assert ss.shape[-1] == 4 and np.isfinite(ss).all()
    assert np.all(ss[..., 3] > 0), "Zero within-cell variance: degenerate Gaussian REML"
    best_objective = np.full(ss.shape[:-1], np.inf)
    best_eigenvalues = np.zeros_like(ss)
    for part in PARTITIONS:
        eigenvalues = np.empty_like(ss)
        for block in part:
            value = ss[..., list(block)].sum(axis=-1) / df[list(block)].sum()
            eigenvalues[..., list(block)] = value[..., None]
        feasible = (
            (eigenvalues[..., 0] >= eigenvalues[..., 2])
            & (eigenvalues[..., 1] >= eigenvalues[..., 2])
            & (eigenvalues[..., 2] >= eigenvalues[..., 3])
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            objective = (df * np.log(eigenvalues) + ss / eigenvalues).sum(axis=-1)
        better = feasible & (objective < best_objective)
        best_objective = np.where(better, objective, best_objective)
        best_eigenvalues = np.where(better[..., None], eigenvalues, best_eigenvalues)
    assert np.isfinite(best_objective).all()
    vc = moments(best_eigenvalues, a, b, r)
    assert vc.min() >= -1e-12
    vc = np.maximum(vc, 0.0)  # Only possible roundoff at an equality constraint.
    return vc, best_objective


def fit(y):
    y = np.asarray(y, dtype=float)
    a, b, r = y.shape[-3:]
    ss, df, ms = anova_sufficient(y)
    vc, objective = reml_from_sufficient(ss, df, a, b, r)
    shares = vc / vc.sum(axis=-1, keepdims=True)
    anova_shares = ss / ss.sum(axis=-1, keepdims=True)
    f = ms[..., :3] / ms[..., 3, None]
    p = f_distribution.sf(f, df[:3], df[3])
    return dict(
        variance=vc,
        shares=shares,
        objective=objective,
        ss=ss,
        df=df,
        ms=ms,
        anova_shares=anova_shares,
        anova_moments=moments(ms, a, b, r),
        f=f,
        p=p,
        boundary=(vc <= 1e-12),
    )
