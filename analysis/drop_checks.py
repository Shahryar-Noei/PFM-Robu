"""Robustness checks of the drop result, from the stored per-setting correlations.

1. Settings split at the median held-out source set size within each task (smaller and larger
   halves), each aggregated with the standard hierarchy and its own hierarchical bootstrap.
2. Smaller-drop rho per task (targets within task, settings within target), bootstrap within task.
3. Alternative endpoints: retention rho and partial Spearman (target MCC given held-out source
   MCC), with hierarchical-bootstrap intervals.
4. Size of the validation calibration set per seeded experiment.

Run from the repository root: ``python -m analysis.drop_checks``. Outputs in ``stats/final``.
"""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from analysis import bootstrap as checks
from analysis import outcomes as nd
from analysis import paths

R, OUT = nd.STATS, nd.FINAL
METRICS = {
    "biological_boundary_margin": "SBBM",
    "within_mean": "WBM",
    "pathorob_ri": "RI",
    "validation_mcc": "Validation MCC",
    "literature__validation__leep__source_temperature": "LEEP (S-cal)",
}
ENDPOINTS = ("negative_drop_rho", "retention_rho", "partial_spearman")


def write_csv(path, rows):
    rows = list(rows)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def setting_values():
    """context -> metric -> endpoint -> equal-head mean of per-setting correlations."""
    raw = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in nd.read_csv(R / "setting_statistics.csv"):
        if r["metric"] in METRICS:
            for ep in ENDPOINTS:
                raw[r["task"], r["target"], r["validation"]][r["metric"]][ep].append(float(r[ep]))
    out = {}
    for c, by_metric in raw.items():
        out[c] = {
            m: {ep: float(np.mean(v)) for ep, v in eps.items()} for m, eps in by_metric.items()
        }
        assert all(
            len(v) == 3 and np.isfinite(v).all() for eps in by_metric.values() for v in eps.values()
        )
    assert len(out) == 106
    return out


def summarise(contexts, values, endpoint):
    contexts = sorted(contexts)
    point_w, draws = checks.weights(contexts)
    res = {}
    for m in METRICS:
        v = np.array([values[c][m][endpoint] for c in contexts])
        b = draws @ v
        res[m] = (float(point_w @ v), *map(float, np.quantile(b, [0.025, 0.975])))
    return res


def heldout_sizes():
    per = defaultdict(int)
    for r in nd.read_csv(paths.RESULTS / "split_counts.csv"):
        if r["partition"] == "id_test":
            per[r["task"], r["target"], r["validation"], int(r["seed"])] += int(r["patches"])
    size = defaultdict(list)
    for (t, tg, v, s), n in per.items():
        size[t, tg, v].append(n)
    assert all(len(x) == 5 for x in size.values())
    return {c: float(np.mean(x)) for c, x in size.items()}


def calibration_sizes():
    per = defaultdict(int)
    for r in nd.read_csv(paths.RESULTS / "split_counts.csv"):
        if r["partition"] == "validation_geometry":
            per[r["task"], r["target"], r["validation"], int(r["seed"])] += int(r["patches"])
    assert len(per) == 530
    x = np.array(list(per.values()))
    return dict(
        experiments=len(x),
        median=float(np.median(x)),
        min=int(x.min()),
        max=int(x.max()),
        q25=float(np.quantile(x, 0.25)),
        q75=float(np.quantile(x, 0.75)),
    )


def main():
    values = setting_values()
    sizes = heldout_sizes()
    # 1. median split within task
    halves = {"smaller": [], "larger": []}
    split_rows = []
    for task in nd.TASK_ORDER:
        ctx = sorted((c for c in values if c[0] == task), key=lambda c: (sizes[c], c))
        cut = int(np.ceil(len(ctx) / 2))
        halves["smaller"] += ctx[:cut]
        halves["larger"] += ctx[cut:]
        split_rows.append(
            dict(
                task=task,
                settings=len(ctx),
                smaller_n=cut,
                larger_n=len(ctx) - cut,
                smaller_max_size=sizes[ctx[cut - 1]],
                larger_min_size=sizes[ctx[cut]],
                median_size=float(np.median([sizes[c] for c in ctx])),
            )
        )
    rows = []
    for half, ctx in halves.items():
        for m, (est, lo, hi) in summarise(ctx, values, "negative_drop_rho").items():
            rows.append(
                dict(
                    half=half,
                    metric=m,
                    name=METRICS[m],
                    settings=len(ctx),
                    negative_drop_rho=est,
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    strict = {
        "strict_smaller": [],
        "strict_larger": [],
    }  # sensitivity: settings tied at the median excluded
    for task in nd.TASK_ORDER:
        ctx = [c for c in values if c[0] == task]
        med = np.median([sizes[c] for c in ctx])
        strict["strict_smaller"] += [c for c in ctx if sizes[c] < med]
        strict["strict_larger"] += [c for c in ctx if sizes[c] > med]
    for half, ctx in strict.items():
        for m, (est, lo, hi) in summarise(ctx, values, "negative_drop_rho").items():
            rows.append(
                dict(
                    half=half,
                    metric=m,
                    name=METRICS[m],
                    settings=len(ctx),
                    negative_drop_rho=est,
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    allc = summarise(list(values), values, "negative_drop_rho")
    published = {
        r["metric"]: float(r["estimate"])
        for r in nd.read_csv(R / "bootstrap/bootstrap_ci.csv")
        if r["head"] == "combined" and r["endpoint"] == "negative_drop_rho"
    }
    for m, (est, lo, hi) in allc.items():  # equals the full-sample value of analysis.bootstrap
        assert abs(est - published[m]) < 1e-12, m
        rows.append(
            dict(
                half="all",
                metric=m,
                name=METRICS[m],
                settings=106,
                negative_drop_rho=est,
                ci_low=lo,
                ci_high=hi,
            )
        )
    write_csv(OUT / "drop_by_heldout_size.csv", rows)
    write_csv(OUT / "drop_heldout_split_definition.csv", split_rows)
    # 2. per task
    trows = []
    for task in nd.TASK_ORDER:
        ctx = [c for c in values if c[0] == task]
        for m, (est, lo, hi) in summarise(ctx, values, "negative_drop_rho").items():
            trows.append(
                dict(
                    task=task,
                    metric=m,
                    name=METRICS[m],
                    settings=len(ctx),
                    negative_drop_rho=est,
                    ci_low=lo,
                    ci_high=hi,
                )
            )
    write_csv(OUT / "drop_by_task.csv", trows)
    # 3. alternative endpoints
    summary = {
        r["metric"]: r
        for r in nd.read_csv(R / "robustness_summary.csv")
        if r["head"] == "combined" and r["task"] == "all"
    }
    arows = []
    for ep in ("retention_rho", "partial_spearman"):
        for m, (est, lo, hi) in summarise(list(values), values, ep).items():
            assert abs(est - float(summary[m][ep])) < 1e-12, (m, ep)
            arows.append(
                dict(endpoint=ep, metric=m, name=METRICS[m], estimate=est, ci_low=lo, ci_high=hi)
            )
    write_csv(OUT / "drop_alternative_endpoints.csv", arows)
    # 4. calibration set size
    write_csv(OUT / "validation_calibration_size.csv", [calibration_sizes()])
    for r in rows:
        print(
            r["half"],
            r["name"],
            f"{r['negative_drop_rho']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",
        )
    print(calibration_sizes())


if __name__ == "__main__":
    main()
