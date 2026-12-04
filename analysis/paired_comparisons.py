"""Paired comparisons between scores, with hierarchical-bootstrap intervals and per-task wins.

Main comparisons: SBBM and WBM against RI, validation MCC and the best fixed encoder in hindsight
(regret), and validation-calibrated against raw confidence. Also: SBBM and WBM against source and
validation Fisher separation, and exploratory comparisons (LEEP against validation MCC and the best
fixed encoder, SBBM against WBM). Pairs already computed by ``analysis.selection`` and
``analysis.bootstrap`` are reproduced to 1e-12.

Run from the repository root: ``python -m analysis.paired_comparisons``.
Output: ``stats/final/paired_comparisons.csv``.
"""

from __future__ import annotations

import csv

import numpy as np

from analysis import bootstrap as checks
from analysis import endpoints as base
from analysis import outcomes as nd
from analysis import selection as rb

SBBM, WBM, RI, VAL = "biological_boundary_margin", "within_mean", "pathorob_ri", "validation_mcc"
LEEP, UNI = "literature__validation__leep__source_temperature", "always__uni2-h"
CAL, RAW = "validation_confidence__validation_temperature", "validation_confidence__uncalibrated"
SFI, VFI = "source_fisher_regularized", "validation_fisher_regularized"
SELECTION = [
    (SBBM, RI, "pre-specified"),
    (WBM, RI, "pre-specified"),
    (SBBM, VAL, "pre-specified"),
    (WBM, VAL, "pre-specified"),
    (SBBM, UNI, "pre-specified"),
    (WBM, UNI, "pre-specified"),
    (CAL, RAW, "pre-specified"),
    (LEEP, VAL, "exploratory"),
    (LEEP, UNI, "exploratory"),
    (VAL, UNI, "exploratory"),
    (CAL, UNI, "exploratory"),
    (SBBM, SFI, "task-awareness"),
    (SBBM, VFI, "task-awareness"),
    (WBM, SFI, "task-awareness"),
    (WBM, VFI, "task-awareness"),
]
DEGRADATION = [
    (SBBM, RI, "pre-specified"),
    (WBM, RI, "pre-specified"),
    (SBBM, VAL, "pre-specified"),
    (WBM, VAL, "pre-specified"),
    (SBBM, WBM, "exploratory"),
]


def selection_values(data, methods):
    target = data["target"].mean(axis=-1)
    scores = data["scores"].mean(axis=-1)
    values = np.full((106, 3, len(methods), 3), np.nan)
    for s in range(106):
        for h in range(3):
            for m, method in enumerate(methods):
                if method.startswith("always__"):
                    synthetic = np.zeros(10)
                    synthetic[data["models"].index(method.removeprefix("always__"))] = 1
                    values[s, h, m] = rb.selection_stats(synthetic, target[s, h])
                    values[s, h, m, 0] = np.nan
                elif method == "random":  # all encoders tied: uniform choice
                    values[s, h, m] = rb.selection_stats(np.zeros(10), target[s, h])
                else:
                    values[s, h, m] = rb.selection_stats(
                        scores[s, h, data["metrics"].index(method)], target[s, h]
                    )
    return values


def wins(delta_by_task, regret=False):
    d = np.array(delta_by_task)
    if regret:
        d = -d
    return int((d > base.TOL).sum()), int((np.abs(d) <= base.TOL).sum()), int((d < -base.TOL).sum())


def main():
    data = rb.load_data()
    methods = sorted({x for a, b, _ in SELECTION for x in (a, b)})
    point, draws, tasks = rb.aggregate_array(selection_values(data, methods), data)
    h = 3  # combined head
    published = {
        (r["first"], r["second"], r["endpoint"]): r
        for r in nd.read_csv(nd.STATS / "selection/selection_paired_differences.csv")
        if r["head"] == "combined"
    }
    out = []
    for a, b, status in SELECTION:
        i, j = methods.index(a), methods.index(b)
        for e, ep in enumerate(rb.SELECTION_ENDPOINTS):
            if b.startswith("always__") and ep != "regret":
                continue
            est = point[h, i, e] - point[h, j, e]
            lo, hi = np.quantile(draws[:, h, i, e] - draws[:, h, j, e], [0.025, 0.975])
            if (a, b, ep) in published:
                p = published[a, b, ep]
                assert (
                    abs(est - float(p["estimate"])) < 1e-12 and abs(lo - float(p["ci_low"])) < 1e-12
                ), (a, b, ep)
            w, t, l = wins(
                [tasks[task][h, i, e] - tasks[task][h, j, e] for task in rb.TASK_ORDER],
                ep == "regret",
            )
            favour = hi < 0 if ep == "regret" else lo > 0
            against = lo > 0 if ep == "regret" else hi < 0
            out.append(
                dict(
                    family="selection",
                    status=status,
                    first=a,
                    second=b,
                    endpoint=ep,
                    estimate=est,
                    ci_low=lo,
                    ci_high=hi,
                    favours_first=favour,
                    favours_second=against,
                    wins=w,
                    ties=t,
                    losses=l,
                    tasks=8,
                )
            )
    # degradation endpoints
    stats = {}
    want = {SBBM, WBM, RI, VAL}
    for r in nd.read_csv(nd.STATS / "setting_statistics.csv"):
        if r["metric"] in want:
            stats[r["head"], r["task"], r["target"], r["validation"], r["metric"]] = r
    with np.load(nd.STATS / "bootstrap/bootstrap_draws.npz") as d:
        contexts = [tuple(c) for c in d["contexts"].tolist()]
        bw = d["weights"]
    pw, _ = checks.weights(contexts, repetitions=1)
    dpub = {
        (r["first"], r["second"], r["endpoint"]): r
        for r in nd.read_csv(nd.STATS / "bootstrap/paired_differences.csv")
        if r["head"] == "combined"
    }
    for a, b, status in DEGRADATION:
        for ep in ("negative_drop_rho", "source_adjusted_rho"):
            va = np.array(
                [
                    np.mean([float(stats[(hd, *c, a)][ep]) for hd in base.HEAD_NAMES])
                    for c in contexts
                ]
            )
            vb = np.array(
                [
                    np.mean([float(stats[(hd, *c, b)][ep]) for hd in base.HEAD_NAMES])
                    for c in contexts
                ]
            )
            diff = va - vb
            est = float(pw @ diff)
            lo, hi = np.quantile(bw @ diff, [0.025, 0.975])
            if (a, b, ep) in dpub:
                p = dpub[a, b, ep]
                assert (
                    abs(est - float(p["estimate"])) < 1e-12 and abs(lo - float(p["ci_low"])) < 1e-12
                ), (a, b, ep)
            per_task = []
            for task in rb.TASK_ORDER:
                ids = [k for k, c in enumerate(contexts) if c[0] == task]
                w = pw[ids] / pw[ids].sum()
                per_task.append(float(w @ diff[ids]))
            w_, t_, l_ = wins(per_task)
            out.append(
                dict(
                    family="degradation",
                    status=status,
                    first=a,
                    second=b,
                    endpoint=ep,
                    estimate=est,
                    ci_low=lo,
                    ci_high=hi,
                    favours_first=lo > 0,
                    favours_second=hi < 0,
                    wins=w_,
                    ties=t_,
                    losses=l_,
                    tasks=8,
                )
            )
    with open(nd.FINAL / "paired_comparisons.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(out)
    for r in out:
        print(
            r["family"][:4],
            r["status"][:3],
            r["first"][:12],
            r["second"][:12],
            r["endpoint"][:10],
            f"{r['estimate']:+.4f} [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]",
            r["wins"],
            r["ties"],
            r["losses"],
        )


if __name__ == "__main__":
    main()
