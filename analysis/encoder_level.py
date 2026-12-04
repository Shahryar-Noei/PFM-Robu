"""Encoder-level orderings with bootstrap intervals, and regret reduction relative to random choice.

Within each setting and classifier, the ten encoders are ranked on seed-averaged values (rank 1 =
highest score, highest target MCC, smallest drop, highest held-out source MCC). Ranks are averaged
over validation centres within targets, targets within tasks, tasks and classifiers, and the
average-rank orderings are compared by Spearman correlation; the partial correlation adjusts the
score and drop orderings for the held-out source MCC ordering. Bias-corrected and accelerated
intervals come from resampling settings within tasks (2,000 draws, seed 20261127).

Regret reduction is (regret_random - regret) / regret_random, with the hierarchical bootstrap
draws of ``analysis.bootstrap``.

Run from the repository root: ``python -m analysis.encoder_level``.
Outputs: ``stats/final/encoder_level.csv``, ``stats/final/regret_reduction.csv``.
"""

from __future__ import annotations

import csv

import numpy as np
from scipy.stats import rankdata, spearmanr

from analysis import outcomes as nd
from analysis import selection as rb

SEED, REPS = 20261127, 2000
SCORES = {"biological_boundary_margin": "SBBM", "within_mean": "WBM", "pathorob_ri": "RI"}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        w.writeheader()
        w.writerows(rows)


def setting_ranks(data):
    """ranks[setting, head, quantity, encoder]; quantities: scores..., target, drop, source."""
    src = data["source"].mean(-1)
    tgt = data["target"].mean(-1)
    sc = data["scores"].mean(-1)
    keys = list(SCORES)
    q = [sc[:, :, data["metrics"].index(k)] for k in keys] + [tgt, -(src - tgt), src]
    values = np.stack(q, axis=2)  # setting x head x quantity x encoder; larger = better
    return rankdata(-values, axis=-1, method="average")


def hierarchy_weights(contexts, chosen):
    """Weights for a multiset of setting indices: tasks equal, targets within task, settings within target."""
    w = np.zeros(len(contexts))
    tasks = sorted({contexts[i][0] for i in chosen})
    for t in tasks:
        members = [i for i in chosen if contexts[i][0] == t]
        targets = sorted({contexts[i][1] for i in members})
        for tg in targets:
            m = [i for i in members if contexts[i][1] == tg]
            for i in m:
                w[i] += 1 / (len(tasks) * len(targets) * len(m))
    return w


def correlations(avg):
    """avg: quantity x encoder average ranks -> dict of statistics."""
    n = len(SCORES)
    target, drop, source = avg[n], avg[n + 1], avg[n + 2]
    out = {}
    for k, key in enumerate(SCORES):
        s = avg[k]
        out[key, "target"] = spearmanr(s, target).statistic
        out[key, "drop"] = spearmanr(s, drop).statistic
        rs, rd, rc = (rankdata(x) - 5.5 for x in (s, drop, source))
        res_s = rs - rc * (rc @ rs) / (rc @ rc)
        res_d = rd - rc * (rc @ rd) / (rc @ rc)
        den = np.sqrt((res_s @ res_s) * (res_d @ res_d))
        out[key, "drop_partial_source"] = (
            res_s @ res_d / den if den > 1e-12 else np.nan
        )  # undefined if collinear
    return out


def bca(estimate, boot, jack, alpha=0.05):
    """Bias-corrected and accelerated percentile interval (Efron 1987).

    z0 uses the proportion of draws below the estimate, counting ties as half (the
    statistics are discrete Spearman correlations over ten encoders); the acceleration
    comes from the leave-one-setting-out jackknife. Undefined draws are dropped.
    """
    from scipy.stats import norm

    b = boot[np.isfinite(boot)]
    jk = jack[np.isfinite(jack)]
    prop = (np.sum(b < estimate) + 0.5 * np.sum(np.isclose(b, estimate, atol=1e-12))) / len(b)
    prop = min(max(prop, 0.5 / len(b)), 1 - 0.5 / len(b))
    z0 = norm.ppf(prop)
    d = jk.mean() - jk
    acc = float((d**3).sum() / (6 * ((d**2).sum()) ** 1.5)) if (d**2).sum() > 0 else 0.0
    qs = []
    for z in (norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)):
        qs.append(norm.cdf(z0 + (z0 + z) / (1 - acc * (z0 + z))))
    lo, hi = np.quantile(b, qs)
    return float(lo), float(hi), float(z0), acc


def encoder_level(data):
    ranks = setting_ranks(data)  # 106 x 3 x Q x 10
    contexts = data["contexts"]
    head_mean = ranks.mean(axis=1)  # heads weighted equally
    w0 = hierarchy_weights(contexts, list(range(106)))
    point = correlations(np.tensordot(w0, head_mean, axes=(0, 0)))
    rng = np.random.default_rng(SEED)
    idx_by_task = {}
    for task in rb.TASK_ORDER:
        ids = [i for i, c in enumerate(contexts) if c[0] == task]
        idx_by_task[task] = (ids, rng.integers(len(ids), size=(REPS, len(ids))))
    boot = {k: np.empty(REPS) for k in point}
    for b in range(REPS):
        chosen = [ids[j] for task, (ids, draws) in idx_by_task.items() for j in draws[b]]
        stats = correlations(
            np.tensordot(hierarchy_weights(contexts, chosen), head_mean, axes=(0, 0))
        )
        for k, v in stats.items():
            boot[k][b] = v
    # jackknife (leave one setting out) for the BCa acceleration
    jack = {k: np.empty(106) for k in point}
    for i in range(106):
        stats = correlations(
            np.tensordot(
                hierarchy_weights(contexts, [j for j in range(106) if j != i]),
                head_mean,
                axes=(0, 0),
            )
        )
        for k, v in stats.items():
            jack[k][i] = v
    rows = []
    stats_list = [
        ("correlation", SCORES[key], ep, point[key, ep], boot[key, ep], jack[key, ep])
        for key in SCORES
        for ep in ("target", "drop", "drop_partial_source")
    ]
    stats_list += [
        (
            "difference_vs_RI",
            SCORES[key],
            ep,
            point[key, ep] - point["pathorob_ri", ep],
            boot[key, ep] - boot["pathorob_ri", ep],
            jack[key, ep] - jack["pathorob_ri", ep],
        )
        for key in ("biological_boundary_margin", "within_mean")
        for ep in ("target", "drop", "drop_partial_source")
    ]
    for kind, name, ep, est, b, jk in stats_list:
        lo, hi = np.nanquantile(b, [0.025, 0.975])
        blo, bhi, z0, acc = bca(est, b, jk)
        rows.append(
            dict(
                kind=kind,
                score=name,
                endpoint=ep,
                estimate=est,
                ci_low=blo,
                ci_high=bhi,
                interval="BCa",
                percentile_low=lo,
                percentile_high=hi,
                bootstrap_median=float(np.nanmedian(b)),
                bias_z0=z0,
                acceleration=acc,
                undefined_draws=int(np.isnan(b).sum()),
                share_positive=float(np.mean(b[np.isfinite(b)] > 0))
                if kind == "difference_vs_RI"
                else "",
            )
        )
    for r in rows:
        r.update(replicates=REPS, bootstrap_seed=SEED, resampling="settings within tasks")
    return rows


def regret_reduction(data):
    names = {
        r["metric"]: r["name"]
        for r in nd.read_csv(nd.STATS / "selection/selection_ci.csv")
        if r["head"] == "combined"
    }
    methods = (
        [m for m in dict.fromkeys(names) if m != "random"]
        + [f"always__{m}" for m in data["models"] if f"always__{m}" not in names]
        + ["random"]
    )
    from analysis.paired_comparisons import selection_values

    point, draws, _ = rb.aggregate_array(selection_values(data, methods), data)
    h, e = 3, rb.SELECTION_ENDPOINTS.index("regret")
    r0, d0 = point[h, -1, e], draws[:, h, -1, e]
    published = {
        r["metric"]: float(r["estimate"])
        for r in nd.read_csv(nd.STATS / "selection/selection_ci.csv")
        if r["head"] == "combined" and r["endpoint"] == "regret"
    }
    rows = []
    for m, method in enumerate(methods[:-1]):
        if method in published:
            assert abs(point[h, m, e] - published[method]) < 1e-12, method
        red = (r0 - point[h, m, e]) / r0
        dist = (d0 - draws[:, h, m, e]) / d0
        lo, hi = np.quantile(dist, [0.025, 0.975])
        rows.append(
            dict(
                metric=method,
                name=names.get(method, "Always " + method.removeprefix("always__")),
                regret=point[h, m, e],
                random_regret=r0,
                reduction=red,
                ci_low=lo,
                ci_high=hi,
                replicates=len(d0),
                bootstrap="hierarchical bootstrap draws (seed 20261126)",
            )
        )
    return rows


def main():
    data = rb.load_data()
    enc = encoder_level(data)
    write_csv(nd.FINAL / "encoder_level.csv", enc)
    red = regret_reduction(data)
    write_csv(nd.FINAL / "regret_reduction.csv", red)
    for r in enc:
        print(
            r["kind"][:5],
            r["score"],
            r["endpoint"],
            f"{r['estimate']:+.3f} BCa [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] pct [{r['percentile_low']:+.3f}, {r['percentile_high']:+.3f}] med {r['bootstrap_median']:+.3f} z0 {r['bias_z0']:+.2f}",
            r["undefined_draws"],
            r["share_positive"],
        )
    for r in red:
        print(
            r["name"][:34].ljust(34),
            f"{100 * r['reduction']:5.1f}% [{100 * r['ci_low']:5.1f}, {100 * r['ci_high']:5.1f}]",
        )


if __name__ == "__main__":
    main()
