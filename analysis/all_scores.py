"""Drop-endpoint correlations with hierarchical-bootstrap intervals for all 39 reference scores.

Uses the per-setting correlations of ``analysis.endpoints`` and the bootstrap draws of
``analysis.bootstrap``; also writes the largest smaller-drop correlation within each score family.
Outputs (``stats/final``): degradation_all_scores.csv, degradation_family_max.csv.

Run from the repository root: ``python -m analysis.all_scores``.
"""

from __future__ import annotations

import csv

import numpy as np

from analysis import outcomes as nd

R = nd.STATS
OUT = nd.FINAL
ENDPOINTS = ("negative_drop_rho", "source_adjusted_rho")
HEADS = nd.HEADS
# Rows shown individually in the degradation table; family maxima exclude them.
LISTED = (
    "biological_boundary_margin",
    "pathorob_ri",
    "within_mean",
    "validation_mcc",
    "literature__validation__leep__source_temperature",
)


def write_csv(path, rows):
    rows = list(rows)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def reference_scores():
    rows = [
        r
        for r in nd.read_csv(R / "robustness_summary.csv")
        if r["head"] == "combined" and r["task"] == "all" and r["is_reference"] == "True"
    ]
    assert len(rows) == 39
    return rows


def degradation_ci(metrics):
    """Hierarchical-bootstrap intervals with the same draws as analysis.bootstrap."""
    with np.load(R / "bootstrap/bootstrap_draws.npz") as d:
        contexts = [tuple(c) for c in d["contexts"].tolist()]
        draws = d["weights"]
    stats = {}
    wanted = set(metrics)
    for r in nd.read_csv(R / "setting_statistics.csv"):
        if r["metric"] in wanted:
            stats[r["head"], r["task"], r["target"], r["validation"], r["metric"]] = r
    out = {}
    for metric in metrics:
        v = np.array(
            [
                [[float(stats[(h, *c, metric)][ep]) for ep in ENDPOINTS] for h in HEADS]
                for c in contexts
            ]
        )
        assert np.isfinite(v).all(), metric
        combined = v.mean(axis=1)  # setting x endpoint, equal heads
        boot = draws @ combined
        out[metric] = (combined, boot)
    return contexts, out


def point_weights(contexts):
    tree = {}
    for i, (task, target, _) in enumerate(contexts):
        tree.setdefault(task, {}).setdefault(target, []).append(i)
    w = np.zeros(len(contexts))
    for task, targets in tree.items():
        for members in targets.values():
            w[members] = 1 / (len(tree) * len(targets) * len(members))
    return w


def main():
    refs = reference_scores()
    metrics = [r["metric"] for r in refs]
    contexts, cis = degradation_ci(metrics)
    w = point_weights(contexts)
    rows = []
    for r in refs:
        combined, boot = cis[r["metric"]]
        point = w @ combined
        for e, ep in enumerate(ENDPOINTS):
            assert abs(point[e] - float(r[ep])) < 1e-12, (r["metric"], ep)
        rows.append(
            dict(
                metric=r["metric"],
                name=r["reference_score"],
                family=r["family"],
                negative_drop_rho=point[0],
                negative_drop_ci_low=np.quantile(boot[:, 0], 0.025),
                negative_drop_ci_high=np.quantile(boot[:, 0], 0.975),
                source_adjusted_rho=point[1],
                source_adjusted_ci_low=np.quantile(boot[:, 1], 0.025),
                source_adjusted_ci_high=np.quantile(boot[:, 1], 0.975),
                partial_spearman=float(r["partial_spearman"]),
                target_rho=float(r["target_rho"]),
                replicates=len(boot),
                bootstrap_seed=20261126,
            )
        )
    write_csv(OUT / "degradation_all_scores.csv", rows)
    fam = []
    for family in (
        "robustness/shift",
        "separability",
        "feature transferability",
        "prediction-based",
    ):
        pool = [r for r in rows if r["family"] == family and r["metric"] not in LISTED]
        best = max(pool, key=lambda r: r["negative_drop_rho"])
        fam.append(
            dict(
                best,
                rule="maximum smaller-drop rho within family, excluding individually listed rows",
            )
        )
    write_csv(OUT / "degradation_family_max.csv", fam)
    print("max |drop rho| over 39 scores:", max(abs(r["negative_drop_rho"]) for r in rows))


if __name__ == "__main__":
    main()
