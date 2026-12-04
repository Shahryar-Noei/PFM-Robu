"""Hierarchical bootstrap intervals, seed-split reliability and sign checks for the drop endpoints.

The bootstrap resamples tasks, then target centres within each sampled task, then validation centres
within each sampled target (2,000 replicates, seed 20261126); the same draws are used for every
score, endpoint and classifier, so differences between scores are paired. Seed-split reliability
compares the encoder rankings of the ten 2/3 splits of the five seeds.

Run from the repository root: ``python -m analysis.bootstrap`` (after ``analysis.endpoints``).
"""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from analysis import endpoints as base

OUT = base.OUT / "bootstrap"
REPETITIONS = 2000
BOOTSTRAP_SEED = 20261126
METRICS = (
    "biological_boundary_margin",
    "pathorob_ri",
    "within_mean",
    "validation_mcc",
    "literature__validation__leep__source_temperature",
)
NAMES = dict(zip(METRICS, ("SBBM", "RI", "WBM", "Validation MCC", "LEEP (S-cal)")))
ENDPOINTS = ("negative_drop_rho", "source_adjusted_rho")
PAIRS = ((METRICS[0], METRICS[1]), (METRICS[0], METRICS[2]), (METRICS[2], METRICS[3]))
PARTITIONS = tuple(
    (left, tuple(i for i in range(5) if i not in left))
    for left in itertools.combinations(range(5), 2)
)


def finite_rho(x, y):
    if np.ptp(x) <= base.TOL or np.ptp(y) <= base.TOL:
        return np.nan
    return float(spearmanr(x, y).statistic)


def finite_pearson(x, y):
    if np.ptp(x) <= base.TOL or np.ptp(y) <= base.TOL:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def hierarchy(contexts):
    tree = defaultdict(lambda: defaultdict(list))
    for i, (task, target, validation) in enumerate(contexts):
        tree[task][target].append(i)
    assert len(contexts) == len(set(contexts))
    return {
        task: {target: np.array(values, dtype=int) for target, values in targets.items()}
        for task, targets in sorted(tree.items())
    }


def weights(contexts, repetitions=REPETITIONS, seed=BOOTSTRAP_SEED):
    """One paired cluster draw for all scores, endpoints and existing heads."""
    tree = hierarchy(contexts)
    tasks = list(tree)
    point = np.zeros(len(contexts))
    for task in tasks:
        for indices in tree[task].values():
            point[indices] = 1 / (len(tasks) * len(tree[task]) * len(indices))
    rng = np.random.default_rng(seed)
    draws = np.zeros((repetitions, len(contexts)))
    for b in range(repetitions):
        for task_index in rng.integers(len(tasks), size=len(tasks)):
            task = tasks[task_index]
            targets = list(tree[task].values())
            for target_index in rng.integers(len(targets), size=len(targets)):
                members = targets[target_index]
                sampled = rng.choice(members, size=len(members), replace=True)
                np.add.at(draws[b], sampled, 1 / (len(tasks) * len(targets) * len(members)))
    assert np.allclose(draws.sum(axis=1), 1)
    assert np.isclose(point.sum(), 1)
    return point, draws


def interval(draws):
    return dict(zip(("ci_low", "ci_high"), map(float, np.quantile(draws, [0.025, 0.975]))))


def audit_ri(outcomes, config, head_manifest):
    """Verify every used RI against stored SO/(SO+OS) and its checksummed score file."""
    folder = Path(head_manifest["corrected_ri"]["run"])
    seal = base.load_json(
        folder / "scores_manifest.json", head_manifest["corrected_ri"]["manifest_sha256"]
    )
    assert seal["metrics"]["pathorob_ri"]["direction"] == "higher_is_better"
    raw = defaultdict(list)
    for row in outcomes:
        raw[tuple(row[k] for k in ("cohort", "model", "seed", "target", "validation"))].append(row)
    assert len(raw) == 5300
    audit = []
    for j, ep in enumerate(config["episodes"]):
        task, plan = ep["cohort"], ep["plan"]
        for model in config["models"]:
            relative = f"scores/{task}/{plan['key']}/{model}.json"
            result = base.load_json(folder / relative, seal["files"][relative])["result"]
            diagnostic = result["diagnostics"]["pathorob_ri"]
            so, os = int(diagnostic["so"]), int(diagnostic["os"])
            assert so + os > 0
            reconstructed = so / (so + os)
            stored = float(result["scores"]["pathorob_ri"])
            assert 0 <= stored <= 1 and abs(reconstructed - stored) < 1e-14
            key = (task, model, str(plan["seed"]), plan["target"], plan["validation"])
            assert len(raw[key]) == 3
            assert all(float(r["pathorob_ri"]) == stored for r in raw[key])
            audit.append(
                dict(
                    task=task,
                    target=plan["target"],
                    validation=plan["validation"],
                    model=model,
                    seed=plan["seed"],
                    so=so,
                    os=os,
                    ri=stored,
                    reconstructed_ri=reconstructed,
                    risk=1 - stored,
                    heads_matched=3,
                )
            )
        if (j + 1) % 100 == 0:
            print(f"RI count/sign audit: {j + 1}/530 settings", flush=True)
    base.write_csv("ri_sign_audit.csv", audit)
    return audit


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base.OUT = OUT
    prior_manifest = base.load_json(OUT.parent / "manifest.json")
    # Setting statistics from analysis.endpoints; recomputed below to check signs.
    setting_rows = base.read_csv(
        OUT.parent / "setting_statistics.csv",
        prior_manifest["outputs_sha256"]["setting_statistics.csv"],
    )
    saved = {
        (r["head"], r["task"], r["target"], r["validation"], r["metric"]): r for r in setting_rows
    }
    selected = [r for r in setting_rows if r["metric"] in METRICS]
    contexts = sorted({(r["task"], r["target"], r["validation"]) for r in selected})
    assert len(contexts) == 106
    values = np.array(
        [
            [
                [
                    [float(saved[(head, *context, metric)][ep]) for ep in ENDPOINTS]
                    for metric in METRICS
                ]
                for head in base.HEAD_NAMES
            ]
            for context in contexts
        ]
    )
    assert values.shape == (106, 3, 5, 2) and np.isfinite(values).all()
    values = np.concatenate([values, values.mean(axis=1, keepdims=True)], axis=1)
    point_weights, bootstrap_weights = weights(contexts)
    point = np.einsum("s,shme->hme", point_weights, values)
    draws = np.einsum("bs,shme->bhme", bootstrap_weights, values)
    existing_summary = base.read_csv(
        OUT.parent / "robustness_summary.csv",
        prior_manifest["outputs_sha256"]["robustness_summary.csv"],
    )
    summary_map = {(r["head"], r["metric"]): r for r in existing_summary}
    heads = (*base.HEAD_NAMES, "combined")
    ci_rows = []
    for h, head in enumerate(heads):
        for m, metric in enumerate(METRICS):
            for e, ep in enumerate(ENDPOINTS):
                assert np.isclose(
                    point[h, m, e], float(summary_map[head, metric][ep]), atol=1e-12, rtol=0
                )
                ci_rows.append(
                    dict(
                        head=head,
                        metric=metric,
                        endpoint=ep,
                        estimate=point[h, m, e],
                        **interval(draws[:, h, m, e]),
                        replicates=REPETITIONS,
                        seed=BOOTSTRAP_SEED,
                        settings=106,
                        tasks=8,
                    )
                )
    base.write_csv("bootstrap_ci.csv", ci_rows)
    np.savez_compressed(
        OUT / "bootstrap_draws.npz",
        weights=bootstrap_weights,
        draws=draws,
        contexts=np.asarray(contexts),
        heads=np.asarray(heads),
        metrics=np.asarray(METRICS),
        endpoints=np.asarray(ENDPOINTS),
    )
    paired = []
    for first, second in PAIRS:
        a, b = METRICS.index(first), METRICS.index(second)
        for h, head in enumerate(heads):
            for e, ep in enumerate(ENDPOINTS):
                paired.append(
                    dict(
                        head=head,
                        first=first,
                        second=second,
                        endpoint=ep,
                        estimate=point[h, a, e] - point[h, b, e],
                        **interval(draws[:, h, a, e] - draws[:, h, b, e]),
                        replicates=REPETITIONS,
                        seed=BOOTSTRAP_SEED,
                    )
                )
    base.write_csv("paired_differences.csv", paired)
    tasks = sorted({c[0] for c in contexts})
    task_points = {}
    for task in tasks:
        indices = np.array([i for i, context in enumerate(contexts) if context[0] == task])
        w = point_weights[indices]
        task_points[task] = np.einsum("s,shme->hme", w / w.sum(), values[indices])
    wins, task_differences = [], []
    for first, second in PAIRS:
        a, b = METRICS.index(first), METRICS.index(second)
        for h, head in enumerate(heads):
            for e, ep in enumerate(ENDPOINTS):
                differences = np.array(
                    [task_points[task][h, a, e] - task_points[task][h, b, e] for task in tasks]
                )
                wins.append(
                    dict(
                        head=head,
                        first=first,
                        second=second,
                        endpoint=ep,
                        wins=int((differences > base.TOL).sum()),
                        ties=int((np.abs(differences) <= base.TOL).sum()),
                        losses=int((differences < -base.TOL).sum()),
                        tasks=8,
                    )
                )
                for task, difference in zip(tasks, differences):
                    task_differences.append(
                        dict(
                            head=head,
                            task=task,
                            first=first,
                            second=second,
                            endpoint=ep,
                            first_value=task_points[task][h, a, e],
                            second_value=task_points[task][h, b, e],
                            difference=difference,
                        )
                    )
    base.write_csv("per_task_wins.csv", wins)
    base.write_csv("per_task_differences.csv", task_differences)
    print("Hierarchical bootstrap complete; loading existing seed-level outcomes.", flush=True)
    head_manifest = base.load_json(base.HEADS / "evaluation/manifest.json")
    outcomes = base.read_csv(
        base.HEADS / "evaluation/model_outcomes.csv",
        head_manifest["files"]["evaluation/model_outcomes.csv"],
    )
    config = base.load_json(base.HEADS / "run.json")["config"]
    prepared = base.load_json(base.PARENT / "prepared.json", config["prepared_sha256"])
    parent_seal = base.load_json(
        base.PARENT / "predictions_manifest.json", config["parent_predictions_sha256"]
    )
    base.source_predictions(outcomes, config, prepared, parent_seal)
    group = defaultdict(dict)
    for row in outcomes:
        key = tuple(row[k] for k in ("head", "cohort", "target", "validation", "model"))
        seed = int(row["seed"])
        assert seed not in group[key]
        group[key][seed] = row
    models = sorted(config["models"])
    reliability_raw, sign_rows, spreads = [], [], []
    reliability = np.empty((106, 3, 3, 2))
    # endpoint axis is drop/source/target; statistic axis is Spearman/Pearson.
    for s, context in enumerate(contexts):
        for h, head in enumerate(base.HEAD_NAMES):
            source, target = [], []
            for model in models:
                rows = group[(head, *context, model)]
                assert set(rows) == set(range(5))
                source.append([float(rows[seed]["source_mcc"]) for seed in range(5)])
                target.append([float(rows[seed]["target_mcc"]) for seed in range(5)])
            source, target = np.array(source), np.array(target)
            drop = source - target
            context_fields = dict(
                head=head, task=context[0], target=context[1], validation=context[2]
            )
            for endpoint, matrix in [
                ("drop", drop),
                ("source_mcc", source),
                ("target_mcc", target),
            ]:
                rs = []
                for split_id, (left, right) in enumerate(PARTITIONS):
                    x, y = matrix[:, left].mean(axis=1), matrix[:, right].mean(axis=1)
                    rs.append((finite_rho(x, y), finite_pearson(x, y)))
                    reliability_raw.append(
                        dict(
                            **context_fields,
                            endpoint=endpoint,
                            split=split_id,
                            left_seeds=",".join(map(str, left)),
                            right_seeds=",".join(map(str, right)),
                            spearman=rs[-1][0],
                            pearson=rs[-1][1],
                        )
                    )
                assert np.isfinite(rs).all()
                index = ("drop", "source_mcc", "target_mcc").index(endpoint)
                reliability[s, h, index] = np.mean(rs, axis=0)
                full = matrix.mean(axis=1)
                spreads.append(
                    dict(
                        **context_fields,
                        endpoint=endpoint,
                        across_encoder_sd=float(full.std(ddof=1)),
                        across_encoder_range=float(np.ptp(full)),
                    )
                )
            # Recompute the smaller-drop and source-adjusted correlations from the raw scores to check signs.
            score_matrix = np.array(
                [
                    [
                        np.mean(
                            [
                                float(group[(head, *context, model)][seed][metric])
                                for seed in range(5)
                            ]
                        )
                        for model in models
                    ]
                    for metric in METRICS
                ]
            )
            source_mean, target_mean = source.mean(axis=1), target.mean(axis=1)
            independently, _, _ = base.endpoint_values(score_matrix, source_mean, target_mean)
            for m, metric in enumerate(METRICS):
                good_rho = finite_rho(score_matrix[m], target_mean - source_mean)
                bad_rho = finite_rho(score_matrix[m], source_mean - target_mean)
                assert abs(good_rho + bad_rho) < 1e-12
                for e, ep in enumerate(ENDPOINTS):
                    assert abs(independently[ep][m] - values[s, h, m, e]) < 1e-12
                assert abs(good_rho - values[s, h, m, 0]) < 1e-12
                if metric == "pathorob_ri":
                    flipped = finite_rho(-score_matrix[m], target_mean - source_mean)
                    assert abs(flipped + good_rho) < 1e-12
                sign_rows.append(
                    dict(
                        **context_fields,
                        metric=metric,
                        smaller_drop_rho=good_rho,
                        positive_drop_rho=bad_rho,
                        sum_check=good_rho + bad_rho,
                    )
                )
    base.write_csv("split_half_reliability.csv", reliability_raw)
    base.write_csv("sign_convention.csv", sign_rows)
    base.write_csv("within_setting_endpoint_spread.csv", spreads)
    reliability = np.concatenate([reliability, reliability.mean(axis=1, keepdims=True)], axis=1)
    reliability_point = np.einsum("s,shqt->hqt", point_weights, reliability)
    reliability_draws = np.einsum("bs,shqt->bhqt", bootstrap_weights, reliability)
    reliability_summary = []
    for h, head in enumerate(heads):
        for q, endpoint in enumerate(("drop", "source_mcc", "target_mcc")):
            for t, statistic in enumerate(("spearman", "pearson")):
                reliability_summary.append(
                    dict(
                        head=head,
                        endpoint=endpoint,
                        statistic=statistic,
                        estimate=reliability_point[h, q, t],
                        **interval(reliability_draws[:, h, q, t]),
                        partitions=10,
                        replicates=REPETITIONS,
                        seed=BOOTSTRAP_SEED,
                    )
                )
    base.write_csv("reliability_summary.csv", reliability_summary)
    reliability_task = []
    for task in tasks:
        indices = np.array([i for i, context in enumerate(contexts) if context[0] == task])
        w = point_weights[indices]
        task_reliability = np.einsum("s,shqt->hqt", w / w.sum(), reliability[indices])
        for h, head in enumerate(heads):
            for q, endpoint in enumerate(("drop", "source_mcc", "target_mcc")):
                for t, statistic in enumerate(("spearman", "pearson")):
                    reliability_task.append(
                        dict(
                            task=task,
                            head=head,
                            endpoint=endpoint,
                            statistic=statistic,
                            estimate=task_reliability[h, q, t],
                        )
                    )
    base.write_csv("reliability_by_task.csv", reliability_task)
    audit_ri(outcomes, config, head_manifest)
    manifest = dict(
        code_sha256=base.sha(Path(__file__)),
        inputs_sha256=base.INPUTS,
        outputs_sha256={p.name: base.sha(p) for p in OUT.iterdir() if p.suffix in {".csv", ".npz"}},
        bootstrap=dict(
            replicates=REPETITIONS,
            seed=BOOTSTRAP_SEED,
            method="Paired task -> target -> validation cluster percentile bootstrap; classifiers kept together.",
        ),
        split_half=dict(partitions=10, halves=[2, 3]),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Bootstrap results written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
