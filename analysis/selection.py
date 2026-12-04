"""Variance components, seed reliability, selection intervals and the Fisher-adjusted comparison.

- Variance decomposition (balanced crossed REML) of target MCC and drop per task and classifier, with
  setting-bootstrap intervals (2,000 replicates, seed 20261127).
- Seed reliability of within-setting encoder rankings (split halves with Spearman-Brown).
- Selection rho, best rate and regret with hierarchical-bootstrap intervals, and paired differences.
- Agreement of SBBM, WBM and RI with source Fisher separation, and selection after partialling it out.

Run from the repository root: ``python -m analysis.selection`` (after ``analysis.bootstrap``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from analysis import bootstrap as checks
from analysis import endpoints as base
from analysis import summaries
from analysis import variance_reml as vc

OUT = base.OUT / "selection"
REPS = 2000
VARIANCE_SEED = 20261127
HEADS = (*base.HEAD_NAMES, "combined")
COMPONENTS = vc.COMPONENTS
SELECTION_ENDPOINTS = ("target_rho", "best_rate", "regret")
DISPLAY = {
    "camelyon": "Lymph node",
    "tcga": "Pan-cancer",
    "ccrcc": "Renal",
    "histopantum_ovarian": "Ovarian",
    "tcgaut_lung": "Lung",
    "tcgaut_breast": "Breast",
    "tcgaut_brain": "Brain",
    "tcgaut_endometrial": "Endometrial",
}
TASK_ORDER = tuple(DISPLAY)


def load_data():
    prior = base.load_json(OUT.parent / "manifest.json")
    catalogue = base.read_csv(
        OUT.parent / "selector_catalogue.csv", prior["outputs_sha256"]["selector_catalogue.csv"]
    )
    metrics = sorted(
        {
            key
            for row in catalogue
            if row["family"] != "fixed/random"
            for key in row["configuration_keys"].split("|")
        }
    )
    assert len(metrics) == 100
    manifest = base.load_json(base.HEADS / "evaluation/manifest.json")
    rows = base.read_csv(
        base.HEADS / "evaluation/model_outcomes.csv",
        manifest["files"]["evaluation/model_outcomes.csv"],
    )
    config = base.load_json(base.HEADS / "run.json")["config"]
    prepared = base.load_json(base.PARENT / "prepared.json", config["prepared_sha256"])
    parent_seal = base.load_json(
        base.PARENT / "predictions_manifest.json", config["parent_predictions_sha256"]
    )
    base.source_predictions(rows, config, prepared, parent_seal)
    indexed = {
        tuple(str(row[k]) for k in ("head", "cohort", "target", "validation", "model", "seed")): row
        for row in rows
    }
    assert len(indexed) == len(rows) == 15900
    models = sorted(config["models"])
    contexts = sorted({(r["cohort"], r["target"], r["validation"]) for r in rows})
    assert len(contexts) == 106
    source, target = np.empty((106, 3, 10, 5)), np.empty((106, 3, 10, 5))
    scores = np.empty((106, 3, len(metrics), 10, 5))
    for s, context in enumerate(contexts):
        for h, head in enumerate(base.HEAD_NAMES):
            for m, model in enumerate(models):
                for seed in range(5):
                    row = indexed[(head, *context, model, str(seed))]
                    source[s, h, m, seed] = float(row["source_mcc"])
                    target[s, h, m, seed] = float(row["target_mcc"])
                    scores[s, h, :, m, seed] = [float(row[key]) for key in metrics]
    with np.load(base.record(OUT.parent / "bootstrap/bootstrap_draws.npz")) as data:
        assert contexts == [tuple(row) for row in data["contexts"].tolist()]
        draws = data["weights"]
    point_weights, independent_draws = checks.weights(contexts)
    np.testing.assert_array_equal(draws, independent_draws)
    return dict(
        contexts=contexts,
        models=models,
        metrics=metrics,
        catalogue=catalogue,
        source=source,
        target=target,
        scores=scores,
        weights=point_weights,
        bootstrap=draws,
    )


def aggregate_array(values, data):
    """Input context x head x ...; append equal-head combined then hierarchy-average."""
    assert values.shape[:2] == (106, 3)
    values = np.concatenate([values, values.mean(axis=1, keepdims=True)], axis=1)
    point = np.tensordot(data["weights"], values, axes=(0, 0))
    draws = np.tensordot(data["bootstrap"], values, axes=(1, 0))
    tasks = {}
    for task in TASK_ORDER:
        ids = [i for i, c in enumerate(data["contexts"]) if c[0] == task]
        w = data["weights"][ids]
        tasks[task] = np.tensordot(w / w.sum(), values[ids], axes=(0, 0))
    return point, draws, tasks


def variance_decomposition(data):
    rng = np.random.default_rng(VARIANCE_SEED)
    rows, anova_rows, task_fits, draws_by_task = [], [], {}, {}
    for task in TASK_ORDER:
        ids = [i for i, c in enumerate(data["contexts"]) if c[0] == task]
        # endpoint x head x encoder x setting x seed
        y = np.stack([data["source"][ids] - data["target"][ids], data["target"][ids]])
        y = y.transpose(0, 2, 3, 1, 4)
        assert y.shape == (2, 3, 10, len(ids), 5)
        point = vc.fit(y)
        sampled_indices = rng.integers(len(ids), size=(REPS, len(ids)))
        # Bootstrap an entire setting with all encoders/seeds/heads/endpoints together.
        sampled = np.take(y, sampled_indices, axis=3).transpose(3, 0, 1, 2, 4, 5)
        assert sampled.shape == (REPS, 2, 3, 10, len(ids), 5)
        boot = vc.fit(sampled)
        task_fits[task] = point
        draws_by_task[task] = boot
        for e, endpoint in enumerate(("drop", "target_mcc")):
            for h, head in enumerate(base.HEAD_NAMES):
                for k, component in enumerate(COMPONENTS):
                    anova_rows.append(
                        dict(
                            task=task,
                            head=head,
                            endpoint=endpoint,
                            component=component,
                            df=point["df"][k],
                            ss=point["ss"][e, h, k],
                            ms=point["ms"][e, h, k],
                            ss_proportion=point["anova_shares"][e, h, k],
                            f_vs_seed_residual=point["f"][e, h, k] if k < 3 else "",
                            classical_p=point["p"][e, h, k] if k < 3 else "",
                            unconstrained_moment_variance=point["anova_moments"][e, h, k],
                        )
                    )
        print(f"Variance components fitted for {task}.", flush=True)
    for task in (*TASK_ORDER, "pooled"):
        selected = TASK_ORDER if task == "pooled" else [task]
        for method, key in [("REML", "shares"), ("ANOVA_SS", "anova_shares")]:
            values = np.mean([task_fits[t][key] for t in selected], axis=0)
            boot = np.mean([draws_by_task[t][key] for t in selected], axis=0)
            variances = np.mean([task_fits[t]["variance"] for t in selected], axis=0)
            boot_v = np.mean([draws_by_task[t]["variance"] for t in selected], axis=0)
            values = np.concatenate([values, values.mean(axis=1, keepdims=True)], axis=1)
            boot = np.concatenate([boot, boot.mean(axis=2, keepdims=True)], axis=2)
            variances = np.concatenate([variances, variances.mean(axis=1, keepdims=True)], axis=1)
            boot_v = np.concatenate([boot_v, boot_v.mean(axis=2, keepdims=True)], axis=2)
            for e, endpoint in enumerate(("drop", "target_mcc")):
                for h, head in enumerate(HEADS):
                    assert np.isclose(values[e, h].sum(), 1)
                    for k, component in enumerate(COMPONENTS):
                        rows.append(
                            dict(
                                task=task,
                                head=head,
                                endpoint=endpoint,
                                method=method,
                                component=component,
                                proportion=values[e, h, k],
                                **checks.interval(boot[:, e, h, k]),
                                variance=variances[e, h, k] if method == "REML" else "",
                                variance_ci_low=np.quantile(boot_v[:, e, h, k], 0.025)
                                if method == "REML"
                                else "",
                                variance_ci_high=np.quantile(boot_v[:, e, h, k], 0.975)
                                if method == "REML"
                                else "",
                                replicates=REPS,
                                bootstrap_seed=VARIANCE_SEED,
                                pooling="equal task and head mean of proportions"
                                if task == "pooled"
                                else "within task; equal head mean for combined",
                            )
                        )
    base.write_csv("variance_decomposition.csv", rows)
    base.write_csv("anova_sanity_check.csv", anova_rows)
    np.savez_compressed(
        OUT / "variance_bootstrap.npz",
        **{task: draws_by_task[task]["shares"] for task in TASK_ORDER},
    )
    return rows


def residual(source, target):
    x = source - source.mean()
    y = target - target.mean()
    if np.ptp(source) <= base.TOL:
        return y
    result = y - x * (x @ y) / (x @ x)
    assert abs(result.mean()) < 1e-10 and abs(x @ result) < 1e-10
    return result


def sb_reliability(r):
    """Equal-halves Spearman--Brown approximation for 2/3 halves of five seeds."""
    r = np.asarray(r, dtype=float)
    result = np.full_like(r, np.nan)
    np.divide(2 * r, 1 + r, out=result, where=(r >= 0) & (r <= 1))
    return result


def reliability(data):
    labels = ("drop", "target_mcc", "source_adjusted_residual")
    per_setting = np.empty((106, 3, 3))
    detail = []
    for s, context in enumerate(data["contexts"]):
        for h, head in enumerate(base.HEAD_NAMES):
            source, target = data["source"][s, h], data["target"][s, h]
            split = []
            for split_id, (left, right) in enumerate(checks.PARTITIONS):
                sl, sr = source[:, left].mean(axis=1), source[:, right].mean(axis=1)
                tl, tr = target[:, left].mean(axis=1), target[:, right].mean(axis=1)
                pairs = ((sl - tl, sr - tr), (tl, tr), (residual(sl, tl), residual(sr, tr)))
                rs = [checks.finite_rho(a, b) for a, b in pairs]
                assert np.isfinite(rs).all()
                split.append(rs)
                for label, value in zip(labels, rs):
                    detail.append(
                        dict(
                            task=context[0],
                            target=context[1],
                            validation=context[2],
                            head=head,
                            endpoint=label,
                            partition=split_id,
                            spearman=value,
                            left_seeds=",".join(map(str, left)),
                            right_seeds=",".join(map(str, right)),
                        )
                    )
            per_setting[s, h] = np.mean(split, axis=0)
    point, draws, task_points = aggregate_array(per_setting, data)
    old = base.read_csv(OUT.parent / "bootstrap/reliability_summary.csv")
    for h, head in enumerate(HEADS):
        for e, label in enumerate(labels[:2]):
            expected = next(
                r
                for r in old
                if r["head"] == head and r["endpoint"] == label and r["statistic"] == "spearman"
            )
            assert abs(point[h, e] - float(expected["estimate"])) < 1e-12
    observed = base.read_csv(OUT.parent / "robustness_summary.csv")
    endpoint_keys = dict(
        drop="negative_drop_rho",
        target_mcc="target_rho",
        source_adjusted_residual="source_adjusted_rho",
    )
    rows = []
    for h, head in enumerate(HEADS):
        for e, label in enumerate(labels):
            best = max(
                [r for r in observed if r["head"] == head],
                key=lambda r: float(r[endpoint_keys[label]]),
            )
            rows.append(
                dict(
                    head=head,
                    endpoint=label,
                    split_half=point[h, e],
                    split_half_ci_low=np.quantile(draws[:, h, e], 0.025),
                    split_half_ci_high=np.quantile(draws[:, h, e], 0.975),
                    five_seed_sb=float(sb_reliability(point[h, e])),
                    five_seed_sb_ci_low=np.quantile(sb_reliability(draws[:, h, e]), 0.025),
                    five_seed_sb_ci_high=np.quantile(sb_reliability(draws[:, h, e]), 0.975),
                    best_observed_score=best["metric"],
                    best_observed_rho=float(best[endpoint_keys[label]]),
                    best_score_rule="descriptive maximum over the existing 100 complete configurations",
                    approximation="2*r/(1+r), treating 2/3 halves as approximately equal halves of five seeds",
                )
            )
    base.write_csv("seed_reliability.csv", rows)
    base.write_csv("seed_reliability_partitions.csv", detail)
    return rows


def selection_stats(scores, target):
    chosen = np.isclose(scores, scores.max(), atol=base.TOL, rtol=0)
    winners = np.isclose(target, target.max(), atol=base.TOL, rtol=0)
    rho = checks.finite_rho(scores, target)
    return np.array(
        [rho, float(winners[chosen].mean()), max(0.0, float(target.max() - target[chosen].mean()))]
    )


def selection(data):
    main = [
        *summaries.MAIN_GEOMETRY,
        *summaries.MAIN_FEATURE,
        *summaries.MAIN_PREDICTION,
        *["always__" + m for m in summaries.MAIN_FIXED],
        "random",
    ]
    assert len(main) == 22
    raw = "validation_confidence__uncalibrated"
    methods = main + [raw]
    names = {r["reference_key"]: r["name"] for r in data["catalogue"]}
    names.update(dict(zip(checks.METRICS, ("SBBM", "RI", "WBM", "Validation MCC", "LEEP (S-cal)"))))
    names.update(
        {k: "Always " + k.removeprefix("always__") for k in main if k.startswith("always__")}
    )
    names.update(
        {
            "always__uni2-h": "Always UNI2-h",
            "always__h-optimus-0": "Always H-optimus-0",
            "always__h0-mini": "Always H0-mini",
        }
    )
    names.update(
        random="Uniform random",
        validation_confidence__uncalibrated="Confidence (raw)",
        validation_confidence__validation_temperature="Confidence (V-cal)",
        negative_validation_entropy__validation_temperature="Entropy (V-cal)",
        literature__validation__nuclear_norm__validation_temperature="Prediction nuclear norm (V-cal)",
        literature__validation__atc_mc__validation_temperature__validation_geometry="ATC confidence (V-cal, V-ref)",
    )
    target = data["target"].mean(axis=-1)
    scores = data["scores"].mean(axis=-1)
    values = np.full((106, 3, len(methods), 3), np.nan)
    for s in range(106):
        for h in range(3):
            for m, method in enumerate(methods):
                if method.startswith("always__"):
                    chosen = data["models"].index(method.removeprefix("always__"))
                    synthetic = np.zeros(10)
                    synthetic[chosen] = 1
                    values[s, h, m] = selection_stats(synthetic, target[s, h])
                    values[s, h, m, 0] = np.nan
                elif method == "random":
                    values[s, h, m] = selection_stats(np.zeros(10), target[s, h])
                else:
                    values[s, h, m] = selection_stats(
                        scores[s, h, data["metrics"].index(method)], target[s, h]
                    )
    point, draws, tasks = aggregate_array(values, data)
    previous = base.read_csv(base.RESULTS / "selector_results.csv")
    previous += base.read_csv(base.RESULTS / "fixed_encoder_results.csv")
    old = {(r["head"], r["metric"]): r for r in previous}
    ci = []
    for h, head in enumerate(HEADS):
        for m, method in enumerate(methods):
            for e, endpoint in enumerate(SELECTION_ENDPOINTS):
                r = old[head, method]
                source_key = ("spearman", "top1", "regret")[e]
                if np.isfinite(point[h, m, e]):
                    assert abs(point[h, m, e] - float(r[source_key])) < 1e-12, (
                        head,
                        method,
                        endpoint,
                    )
                    bounds = checks.interval(draws[:, h, m, e])
                else:
                    assert not r[source_key]
                    bounds = dict(ci_low=np.nan, ci_high=np.nan)
                ci.append(
                    dict(
                        head=head,
                        metric=method,
                        name=names.get(method, method),
                        endpoint=endpoint,
                        estimate=point[h, m, e],
                        **bounds,
                        replicates=REPS,
                        in_main_table=method in main,
                        bootstrap_seed=checks.BOOTSTRAP_SEED,
                    )
                )
    base.write_csv("selection_ci.csv", ci)
    focal = [
        ("biological_boundary_margin", "pathorob_ri"),
        ("within_mean", "pathorob_ri"),
        ("within_mean", "validation_mcc"),
        ("literature__validation__leep__source_temperature", "validation_mcc"),
        ("literature__validation__leep__source_temperature", "always__uni2-h"),
        ("within_mean", "always__uni2-h"),
        ("validation_confidence__validation_temperature", raw),
    ]
    paired = []
    for first, second in focal:
        a, b = methods.index(first), methods.index(second)
        for h, head in enumerate(HEADS):
            for e, endpoint in enumerate(SELECTION_ENDPOINTS):
                if second.startswith("always__") and endpoint != "regret":
                    continue
                delta = point[h, a, e] - point[h, b, e]
                bounds = checks.interval(draws[:, h, a, e] - draws[:, h, b, e])
                better = bounds["ci_high"] < 0 if endpoint == "regret" else bounds["ci_low"] > 0
                worse = bounds["ci_low"] > 0 if endpoint == "regret" else bounds["ci_high"] < 0
                paired.append(
                    dict(
                        head=head,
                        first=first,
                        second=second,
                        endpoint=endpoint,
                        estimate=delta,
                        **bounds,
                        favours_first_ci_excludes_zero=better,
                        favours_second_ci_excludes_zero=worse,
                        better_direction="negative" if endpoint == "regret" else "positive",
                        replicates=REPS,
                        bootstrap_seed=checks.BOOTSTRAP_SEED,
                    )
                )
    base.write_csv("selection_paired_differences.csv", paired)
    win_pairs = set(focal)
    for method in main:
        if method != "pathorob_ri":
            win_pairs.add((method, "pathorob_ri"))
        if method != "always__uni2-h":
            win_pairs.add((method, "always__uni2-h"))
    wins = []
    task_rows = []
    for task, value in tasks.items():
        for h, head in enumerate(HEADS):
            for m, method in enumerate(methods):
                for e, ep in enumerate(SELECTION_ENDPOINTS):
                    task_rows.append(
                        dict(
                            task=task,
                            head=head,
                            metric=method,
                            endpoint=ep,
                            estimate=value[h, m, e],
                        )
                    )
    for first, second in sorted(win_pairs):
        a, b = methods.index(first), methods.index(second)
        for h, head in enumerate(HEADS):
            for e, endpoint in enumerate(SELECTION_ENDPOINTS):
                if (
                    first.startswith("always__")
                    or second.startswith("always__")
                    or first == "random"
                    or second == "random"
                ) and endpoint == "target_rho":
                    continue
                if second == "always__uni2-h" and endpoint != "regret":
                    continue
                delta = np.array(
                    [tasks[task][h, a, e] - tasks[task][h, b, e] for task in TASK_ORDER]
                )
                if endpoint == "regret":
                    delta = -delta
                wins.append(
                    dict(
                        head=head,
                        first=first,
                        second=second,
                        endpoint=endpoint,
                        wins=int((delta > base.TOL).sum()),
                        ties=int((np.abs(delta) <= base.TOL).sum()),
                        losses=int((delta < -base.TOL).sum()),
                        tasks=8,
                    )
                )
    base.write_csv("selection_per_task_wins.csv", wins)
    base.write_csv("selection_by_task.csv", task_rows)
    return ci, paired, wins, methods, names


def partial_spearman(score, outcome, control):
    x, y, z = map(rankdata, (score, outcome, control))
    x -= x.mean()
    y -= y.mean()
    z -= z.mean()
    if np.ptp(z) <= base.TOL:
        return np.nan
    x -= z * (z @ x) / (z @ z)
    y -= z * (z @ y) / (z @ z)
    if np.ptp(x) <= base.TOL or np.ptp(y) <= base.TOL:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def separability(data):
    selected = ("biological_boundary_margin", "within_mean", "pathorob_ri")
    fisher = data["metrics"].index("source_fisher_regularized")
    pairs = (
        (selected[0], selected[1]),
        (selected[0], "source_fisher_regularized"),
        (selected[1], "source_fisher_regularized"),
        (selected[2], "source_fisher_regularized"),
    )
    scores = data["scores"].mean(axis=-1)
    target = data["target"].mean(axis=-1)
    geometry = np.empty((106, 3, len(pairs)))
    partial = np.empty((106, 3, len(selected), 2))
    details = []
    for s, context in enumerate(data["contexts"]):
        for h, head in enumerate(base.HEAD_NAMES):
            for p, (a, b) in enumerate(pairs):
                geometry[s, h, p] = checks.finite_rho(
                    scores[s, h, data["metrics"].index(a)], scores[s, h, data["metrics"].index(b)]
                )
            for m, method in enumerate(selected):
                score = scores[s, h, data["metrics"].index(method)]
                partial[s, h, m] = [
                    checks.finite_rho(score, target[s, h]),
                    partial_spearman(score, target[s, h], scores[s, h, fisher]),
                ]
                details.append(
                    dict(
                        task=context[0],
                        target=context[1],
                        validation=context[2],
                        head=head,
                        metric=method,
                        selection_rho=partial[s, h, m, 0],
                        partial_rho_given_source_fisher=partial[s, h, m, 1],
                    )
                )
    assert np.isfinite(geometry).all() and np.isfinite(partial).all()
    point_g, boot_g, _ = aggregate_array(geometry, data)
    point_p, boot_p, _ = aggregate_array(partial, data)
    rows = []
    for h, head in enumerate(HEADS):
        for p, (a, b) in enumerate(pairs):
            rows.append(
                dict(
                    head=head,
                    analysis="score_correlation",
                    first=a,
                    second=b,
                    estimate=point_g[h, p],
                    **checks.interval(boot_g[:, h, p]),
                )
            )
        for m, method in enumerate(selected):
            for e, endpoint in enumerate(("selection_rho", "partial_rho_given_source_fisher")):
                rows.append(
                    dict(
                        head=head,
                        analysis=endpoint,
                        first=method,
                        second="target_mcc",
                        estimate=point_p[h, m, e],
                        **checks.interval(boot_p[:, h, m, e]),
                    )
                )
        for a in (0, 1):
            delta = point_p[h, a, 1] - point_p[h, 2, 1]
            rows.append(
                dict(
                    head=head,
                    analysis="fisher_adjusted_difference",
                    first=selected[a],
                    second=selected[2],
                    estimate=delta,
                    **checks.interval(boot_p[:, h, a, 1] - boot_p[:, h, 2, 1]),
                )
            )
    base.write_csv("separability_summary.csv", rows)
    base.write_csv("separability_by_setting.csv", details)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base.OUT = OUT
    data = load_data()
    variance_decomposition(data)
    reliability(data)
    selection(data)
    separability(data)
    manifest = dict(
        code_sha256=base.sha(Path(__file__)),
        inputs_sha256=base.INPUTS,
        outputs_sha256={p.name: base.sha(p) for p in OUT.iterdir() if p.name != "manifest.json"},
        bootstrap=dict(
            variance_replicates=REPS,
            variance_seed=VARIANCE_SEED,
            selection_replicates=REPS,
            selection_seed=checks.BOOTSTRAP_SEED,
        ),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Selection and variance results written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
