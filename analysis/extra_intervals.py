"""Intervals for source-reference MCC (selection) and pooled biological silhouette (retention).

Uses the same hierarchical bootstrap draws (seed 20261126) as the other selection and drop
results; point estimates are checked against the stored summaries.

Run from the repository root: ``python -m analysis.extra_intervals``.
Outputs: ``stats/review_extras/selection_extra.csv``, ``stats/review_extras/retention_extra.csv``.
"""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np

from analysis import bootstrap as checks
from analysis import outcomes as nd
from analysis import paths
from analysis import selection as rb
from analysis.paired_comparisons import selection_values

OUT = nd.STATS / "review_extras"
SELECTION_METRIC = "source_reference_mcc"
RETENTION_METRIC = "pooled_biology_silhouette"


def write_csv(path, rows):
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def selection_extra(metric=SELECTION_METRIC):
    data = rb.load_data()
    methods = [metric, "random"]
    point, draws, _ = rb.aggregate_array(selection_values(data, methods), data)
    h = rb.HEADS.index("combined")
    stored = {
        r["metric"]: r
        for r in nd.read_csv(paths.RESULTS / "selector_results.csv")
        if r["head"] == "combined"
    }
    out = []
    for e, (endpoint, key) in enumerate(
        zip(rb.SELECTION_ENDPOINTS, ("spearman", "top1", "regret"))
    ):
        assert abs(point[h, 0, e] - float(stored[metric][key])) < 1e-12, endpoint
        out.append(
            dict(
                metric=metric,
                endpoint=endpoint,
                estimate=point[h, 0, e],
                **checks.interval(draws[:, h, 0, e]),
            )
        )
    e = rb.SELECTION_ENDPOINTS.index("regret")
    r0, d0 = point[h, 1, e], draws[:, h, 1, e]
    dist = (d0 - draws[:, h, 0, e]) / d0
    lo, hi = np.quantile(dist, [0.025, 0.975])
    out.append(
        dict(
            metric=metric,
            endpoint="reduction",
            estimate=(r0 - point[h, 0, e]) / r0,
            ci_low=lo,
            ci_high=hi,
        )
    )
    for r in out:
        r.update(replicates=len(d0), bootstrap="hierarchical bootstrap draws (seed 20261126)")
    return out


def retention_extra():
    raw = defaultdict(list)
    for r in nd.read_csv(nd.STATS / "setting_statistics.csv"):
        if r["metric"] == RETENTION_METRIC and r["head"] != "combined":
            raw[r["task"], r["target"], r["validation"]].append(float(r["retention_rho"]))
    assert len(raw) == 106 and all(len(v) == 3 and np.isfinite(v).all() for v in raw.values())
    contexts = sorted(raw)
    point_w, draws = checks.weights(contexts)
    v = np.array([np.mean(raw[c]) for c in contexts])
    est = float(point_w @ v)
    stored = next(
        r
        for r in nd.read_csv(nd.STATS / "robustness_summary.csv")
        if r["head"] == "combined" and r["task"] == "all" and r["metric"] == RETENTION_METRIC
    )
    assert abs(est - float(stored["retention_rho"])) < 1e-12
    lo, hi = np.quantile(draws @ v, [0.025, 0.975])
    return [
        dict(
            metric=RETENTION_METRIC,
            endpoint="retention_rho",
            estimate=est,
            ci_low=lo,
            ci_high=hi,
            replicates=len(draws),
            bootstrap="hierarchical bootstrap draws (seed 20261126)",
        )
    ]


def main():
    OUT.mkdir(exist_ok=True)
    sel, ret = selection_extra(), retention_extra()
    write_csv(OUT / "selection_extra.csv", sel)
    write_csv(OUT / "retention_extra.csv", ret)
    for r in sel + ret:
        print(
            r["metric"],
            r["endpoint"],
            f"{r['estimate']:.4f} [{r['ci_low']:.4f}, {r['ci_high']:.4f}]",
        )


if __name__ == "__main__":
    main()
