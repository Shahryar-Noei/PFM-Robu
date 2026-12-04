"""Variance components with a seed effect shared by all encoders of a setting.

Fits the five-component REML model of ``analysis.variance_reml_nested`` (encoder, setting,
encoder x setting, shared seed, encoder-specific seed) per task, classifier and endpoint, with a
setting bootstrap, the implied five-seed reliability and validation checks.

Run from the repository root: ``python -m analysis.variance``.
Outputs (``stats/final``): variance_nested.csv, variance_nested_bootstrap.npz,
variance_reliability_comparison.csv, variance_seed_cellsize.csv, variance_nested_validation.csv.
"""

from __future__ import annotations

import csv

import numpy as np
from scipy.stats import spearmanr

from analysis import outcomes as nd
from analysis import paths
from analysis import variance_reml as vc4
from analysis import variance_reml_nested as vn

OUT = nd.FINAL
REPS = 2000
SEED = 20261127  # same draws as the variance bootstrap of analysis.selection
COMPONENTS = vn.COMPONENTS
HEADS_ALL = (*nd.HEADS, "combined")


def write_csv(path, rows):
    rows = list(rows)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sb(r):
    r = np.asarray(r, float)
    return np.where(r >= 0, 2 * r / (1 + r), np.nan)


def fit_all(data):
    rng = np.random.default_rng(SEED)
    point, boot, four = {}, {}, {}
    for task in nd.TASK_ORDER:
        y = data[task]["y"]
        b = y.shape[3]
        point[task] = vn.fit(y)
        four[task] = vc4.fit(y)
        idx = rng.integers(b, size=(REPS, b))
        sampled = np.take(y, idx, axis=3).transpose(3, 0, 1, 2, 4, 5)
        boot[task] = vn.fit(sampled)
        print(f"nested fit {task}: b={b}, {REPS} setting bootstraps", flush=True)
    return point, boot, four


def with_combined(x, head_axis):
    return np.concatenate([x, x.mean(axis=head_axis, keepdims=True)], axis=head_axis)


def table_rows(point, boot):
    rows = []
    for task in (*nd.TASK_ORDER, "pooled"):
        sel = nd.TASK_ORDER if task == "pooled" else [task]
        p = with_combined(np.mean([point[t]["shares"] for t in sel], axis=0), 1)
        bs = with_combined(np.mean([boot[t]["shares"] for t in sel], axis=0), 2)
        v = with_combined(np.mean([point[t]["variance"] for t in sel], axis=0), 1)
        bv = with_combined(np.mean([boot[t]["variance"] for t in sel], axis=0), 2)
        for e, ep in enumerate(nd.ENDPOINTS):
            for h, head in enumerate(HEADS_ALL):
                assert np.isclose(p[e, h].sum(), 1)
                for k, comp in enumerate(COMPONENTS):
                    lo, hi = np.quantile(bs[:, e, h, k], [0.025, 0.975])
                    vlo, vhi = np.quantile(bv[:, e, h, k], [0.025, 0.975])
                    rows.append(
                        dict(
                            task=task,
                            head=head,
                            endpoint=ep,
                            component=comp,
                            proportion=p[e, h, k],
                            ci_low=lo,
                            ci_high=hi,
                            variance=v[e, h, k],
                            variance_ci_low=vlo,
                            variance_ci_high=vhi,
                            replicates=REPS,
                            bootstrap_seed=SEED,
                            pooling="equal task and head mean of proportions"
                            if task == "pooled"
                            else "within task; equal head mean for combined",
                        )
                    )
    return rows


def reliability_rows(point, boot, four):
    split = {
        (r["task"], r["head"], r["endpoint"]): float(r["estimate"])
        for r in nd.read_csv(nd.STATS / "bootstrap/reliability_by_task.csv")
        if r["statistic"] == "spearman"
    }
    pooled_split = {
        (r["head"], r["endpoint"]): (float(r["split_half"]), float(r["five_seed_sb"]))
        for r in nd.read_csv(nd.STATS / "selection/seed_reliability.csv")
    }
    rows = []
    for e, ep in enumerate(nd.ENDPOINTS):
        per = {}
        for task in nd.TASK_ORDER:
            nested = with_combined(vn.implied_reliability(point[task]["variance"][e]), 0)
            nested_b = with_combined(vn.implied_reliability(boot[task]["variance"][:, e]), 1)
            v4 = four[task]["variance"][e]
            b1 = with_combined((v4[:, 0] + v4[:, 2]) / (v4[:, 0] + v4[:, 2] + v4[:, 3] / 5), 0)
            per[task] = (nested, nested_b, b1)
            for h, head in enumerate(HEADS_ALL):
                r_half = split[task, head, ep]
                rows.append(
                    dict(
                        task=task,
                        head=head,
                        endpoint=ep,
                        nested_implied_five_seed=nested[h],
                        nested_ci_low=np.quantile(nested_b[:, h], 0.025),
                        nested_ci_high=np.quantile(nested_b[:, h], 0.975),
                        b1_implied_five_seed=b1[h],
                        split_half=r_half,
                        split_half_five_seed_sb=float(sb(r_half)),
                    )
                )
        for h, head in enumerate(HEADS_ALL):
            nb = np.mean([per[t][1][:, h] for t in nd.TASK_ORDER], axis=0)
            rows.append(
                dict(
                    task="pooled",
                    head=head,
                    endpoint=ep,
                    nested_implied_five_seed=np.mean([per[t][0][h] for t in nd.TASK_ORDER]),
                    nested_ci_low=np.quantile(nb, 0.025),
                    nested_ci_high=np.quantile(nb, 0.975),
                    b1_implied_five_seed=np.mean([per[t][2][h] for t in nd.TASK_ORDER]),
                    split_half=pooled_split[head, ep][0],
                    split_half_five_seed_sb=pooled_split[head, ep][1],
                    note="pooled: equal-task mean of fitted reliabilities; split-half from selection/seed_reliability.csv (hierarchical)",
                )
            )
    return rows


def seed_variance_by_setting(y):
    """Per-setting moment estimate of one encoder's total seed variance (shared + specific).

    y: head x encoder x setting x seed for one endpoint. Averaged over heads.
    """
    _, a, b, r = y.shape
    cell = y.mean(axis=-1, keepdims=True)
    seed = y.mean(axis=1, keepdims=True)
    sett = y.mean(axis=(1, 3), keepdims=True)
    ms_d = a * np.square(seed - sett).sum(axis=(1, 3)) / (r - 1)
    ms_e = np.square(y - cell - seed + sett).sum(axis=(1, 3)) / ((a - 1) * (r - 1))
    total = (ms_d - ms_e) / a + ms_e  # = sigma2_D + sigma2_e
    return total.mean(axis=0)


def cellsize_rows(data):
    counts = {}
    for r in nd.read_csv(paths.RESULTS / "split_counts.csv"):
        if r["partition"] == "id_test":
            key = (r["task"], r["target"], r["validation"], int(r["seed"]))
            counts[key] = min(counts.get(key, np.inf), int(r["patches"]))
    rows, xs, ys = [], [], []
    for task in nd.TASK_ORDER:
        ctx = data[task]["contexts"]
        size = np.array([np.mean([counts[c[0], c[1], c[2], s] for s in range(5)]) for c in ctx])
        var = seed_variance_by_setting(data[task]["y"][0])
        rho = spearmanr(size, var).statistic
        rows.append(
            dict(
                task=task,
                settings=len(ctx),
                spearman=rho,
                min_cell_low=size.min(),
                min_cell_high=size.max(),
            )
        )
        xs += list(size)
        ys += list(var)
    rows.append(
        dict(
            task="pooled",
            settings=len(xs),
            spearman=spearmanr(xs, ys).statistic,
            min_cell_low=min(xs),
            min_cell_high=max(xs),
        )
    )
    rows.append(
        dict(
            task="median_of_tasks",
            settings="",
            spearman=float(np.median([r["spearman"] for r in rows[:-1]])),
        )
    )
    return rows


def validation_rows(data, point, four):
    """Checks run on the real data (simulation and dense checks live in the test module)."""
    b1 = {
        (r["task"], r["head"], r["endpoint"], r["component"]): float(r["proportion"])
        for r in nd.read_csv(nd.STATS / "selection/variance_decomposition.csv")
        if r["method"] == "REML"
    }
    worst, worst_obj = 0.0, 0.0
    for task in nd.TASK_ORDER:
        f0 = vn.fit(data[task]["y"], fix_shared_zero=True)
        p0 = f0["variance"][..., [0, 1, 2, 4]]
        p0 = p0 / p0.sum(-1, keepdims=True)
        worst_obj = max(worst_obj, np.abs(f0["objective"] - four[task]["objective"]).max())
        for e, ep in enumerate(nd.ENDPOINTS):
            for h, head in enumerate(nd.HEADS):
                ref = np.array([b1[task, head, ep, c] for c in vc4.COMPONENTS])
                worst = max(worst, np.abs(p0[e, h] - ref).max())
        # nested fit can never be worse than the D=0 fit
        assert (point[task]["objective"] <= f0["objective"] + 1e-8).all()
    assert worst < 1e-6, worst
    from analysis import variance_checks as nc

    extra = []
    for task in ("histopantum_ovarian", "tcgaut_lung"):
        for e, ep in enumerate(nd.ENDPOINTS):
            gap, fitted, dense_best = nc.dense_check(data[task]["y"][e, 0])
            ok = gap < 1e-8 and fitted <= dense_best + 1e-6
            assert ok, (task, ep, gap, fitted, dense_best)
            extra.append(
                dict(
                    check=f"dense covariance likelihood, {task}, linear head, {ep}: "
                    "max |spectral - dense| and (fitted - best dense optimum)",
                    value=f"{gap:.2e}; {fitted - dense_best:.2e}",
                    tolerance="1e-8; 1e-6",
                    passed=ok,
                )
            )
    for truth in ((0.02, 0.3, 0.1, 0.3, 0.2), (0.3, 0.3, 0.1, 0.05, 0.2)):
        tr, mean, se = nc.simulation_recovery(truth)
        ok = bool(np.all(np.abs(mean - tr) < np.maximum(4 * se, 0.01 * tr.max())))
        assert ok, (truth, mean, se)
        extra.append(
            dict(
                check=f"simulation recovery a=10 b=12 r=5, 2000 datasets, truth {truth}",
                value="mean " + " ".join(f"{x:.4f}" for x in mean),
                tolerance="4 SE or 1% of max",
                passed=ok,
            )
        )
    return extra + [
        dict(
            check="D fixed at 0 reproduces the four-component REML proportions (max abs deviation)",
            value=worst,
            tolerance=1e-6,
            passed=worst < 1e-6,
        ),
        dict(
            check="D fixed at 0 reproduces the four-component REML objective (max abs deviation)",
            value=worst_obj,
            tolerance=1e-6,
            passed=worst_obj < 1e-6,
        ),
        dict(
            check="nested objective <= D=0 objective in every task/head/endpoint",
            value="",
            tolerance="",
            passed=True,
        ),
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data, _ = nd.load()
    point, boot, four = fit_all(data)
    rows = table_rows(point, boot)
    write_csv(OUT / "variance_nested.csv", rows)
    np.savez_compressed(
        OUT / "variance_nested_bootstrap.npz",
        components=np.array(COMPONENTS),
        endpoints=np.array(nd.ENDPOINTS),
        heads=np.array(nd.HEADS),
        **{f"{t}_shares": boot[t]["shares"] for t in nd.TASK_ORDER},
        **{f"{t}_variance": boot[t]["variance"] for t in nd.TASK_ORDER},
    )
    write_csv(OUT / "variance_reliability_comparison.csv", reliability_rows(point, boot, four))
    write_csv(OUT / "variance_seed_cellsize.csv", cellsize_rows(data))
    write_csv(OUT / "variance_nested_validation.csv", validation_rows(data, point, four))
    for ep in nd.ENDPOINTS:
        sel = [
            r
            for r in rows
            if r["task"] == "pooled" and r["head"] == "combined" and r["endpoint"] == ep
        ]
        print(
            ep,
            ", ".join(
                f"{r['component']} {100 * r['proportion']:.1f} [{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}]"
                for r in sel
            ),
        )


if __name__ == "__main__":
    main()
