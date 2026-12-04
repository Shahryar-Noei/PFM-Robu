"""Reveal target labels only after all model-selection scores have been sealed."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import matthews_corrcoef

from experiments.metric_prediction.artifacts import file_hash, read_json, write_csv, write_json
from experiments.metric_prediction.data import Cohort

from .workflow import verify_scores


def selection_statistics(scores, truth, tolerance=1e-12):
    """Numerical score ties are random choices; truth ties count as correct winners."""
    scores, truth = np.asarray(scores, dtype=float), np.asarray(truth, dtype=float)
    if len(scores) < 2 or scores.shape != truth.shape or not np.isfinite([scores, truth]).all():
        raise ValueError("Need matching finite scores/outcomes for >=2 models")
    chosen = np.flatnonzero(np.isclose(scores, scores.max(), atol=tolerance, rtol=0))
    winners = np.isclose(truth, truth.max(), atol=tolerance, rtol=0)
    pairs = [
        (i, j)
        for i in range(len(scores))
        for j in range(i + 1, len(scores))
        if abs(truth[i] - truth[j]) > tolerance
    ]
    agreements = [
        0.5
        if abs(scores[i] - scores[j]) <= tolerance
        else float((scores[i] - scores[j]) * (truth[i] - truth[j]) > 0)
        for i, j in pairs
    ]
    constant = np.ptp(scores) <= tolerance or np.ptp(truth) <= tolerance
    return {
        "spearman": None if constant else float(spearmanr(scores, truth).statistic),
        "top1": float(winners[chosen].mean()),
        "regret": max(0.0, float(truth.max() - truth[chosen].mean())),
        "selected_mcc": float(truth[chosen].mean()),
        "oracle_mcc": float(truth.max()),
        "pairwise_accuracy": float(np.mean(agreements)) if agreements else None,
        "selection_ties": len(chosen),
        "chosen": chosen.tolist(),
    }


def aggregate_settings(rows):
    """Average settings per target centre, then target centres; ignore unavailable values."""
    targets = defaultdict(list)
    for row in rows:
        targets[row["target"]].append(row)
    result = {}
    for key in ("spearman", "top1", "regret", "selected_mcc", "oracle_mcc", "pairwise_accuracy"):
        values = []
        for members in targets.values():
            finite = [r[key] for r in members if r.get(key) is not None]
            if finite:
                values.append(float(np.mean(finite)))
        result[key] = float(np.mean(values)) if values else None
    return result


def paired_regret_interval(rows, baseline_rows, cohorts, repetitions, seed):
    baseline = {
        (r["cohort"], r["target"], r["validation"]): r for r in baseline_rows if r.get("available")
    }
    matched = defaultdict(list)
    for row in rows:
        key = (row["cohort"], row["target"], row["validation"])
        if row.get("available") and key in baseline:
            matched[key[:2]].append(row["regret"] - baseline[key]["regret"])
    by_cohort = defaultdict(list)
    for (cohort, _), differences in matched.items():
        by_cohort[cohort].append(float(np.mean(differences)))
    if set(by_cohort) != set(cohorts):
        return {
            "paired_settings": sum(map(len, matched.values())),
            "paired_regret_difference": None,
            "difference_ci_low": None,
            "difference_ci_high": None,
        }
    rng = np.random.default_rng(seed)
    draws = np.zeros(repetitions)
    for values in by_cohort.values():
        draws += rng.choice(values, size=(repetitions, len(values)), replace=True).mean(1) / len(
            cohorts
        )
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "paired_settings": sum(map(len, matched.values())),
        "paired_regret_difference": float(np.mean([np.mean(v) for v in by_cohort.values()])),
        "difference_ci_low": float(low),
        "difference_ci_high": float(high),
    }


def summarize(model_rows, methods, models, tolerance):
    """Each setting ranks the SAME model panel; incomplete methods are explicit missing cases."""
    settings = defaultdict(dict)
    for row in model_rows:
        settings[(row["cohort"], row["target"], row["validation"])][row["model"]] = row
    comparisons, rankings = [], []
    for (cohort, target, validation), panel in sorted(settings.items()):
        if set(panel) != set(models):
            raise ValueError("A model is missing from the evaluated setting")
        truth = np.array([panel[m]["target_mcc"] for m in models])
        for method in methods:
            context = {
                "cohort": cohort,
                "target": target,
                "validation": validation,
                "metric": method,
            }
            scores = (
                [0.0] * len(models)
                if method == "random"
                else [panel[m]["scores"].get(method) for m in models]
            )
            if any(s is None for s in scores):
                comparisons.append(
                    {
                        **context,
                        "available": False,
                        "missing_models": ",".join(
                            m for m, s in zip(models, scores, strict=True) if s is None
                        ),
                    }
                )
                continue
            statistic = selection_statistics(scores, truth, tolerance)
            chosen = statistic.pop("chosen")
            comparisons.append(
                {
                    **context,
                    "available": True,
                    **statistic,
                    "selected_models": ",".join(models[i] for i in chosen),
                }
            )
            for index, model in enumerate(models):
                rankings.append(
                    {
                        **context,
                        "model": model,
                        "score": scores[index],
                        "target_mcc": float(truth[index]),
                        "score_rank": float(rankdata(-np.asarray(scores))[index]),
                        "true_rank": float(rankdata(-truth)[index]),
                        "selection_probability": 1 / len(chosen) if index in chosen else 0.0,
                    }
                )
    return comparisons, rankings


def evaluate(config, output, identity, binding, manifest, parent_seal):
    seal = read_json(output / "scores_manifest.json")
    verify_scores(output, seal, identity, binding)
    evaluation_inputs = {
        "scores_sha256": file_hash(output / "scores_manifest.json"),
        "settings": config["evaluation"],
        "code_sha256": file_hash(__file__),
    }
    marker = output / "evaluation/evaluation_manifest.json"
    if marker.exists():
        previous = read_json(marker)
        if previous.get("inputs") == evaluation_inputs and all(
            (output / "evaluation" / name).exists()
            and file_hash(output / "evaluation" / name) == checksum
            for name, checksum in previous["files"].items()
        ):
            from .reporting import report as write_report

            write_report(output)
            return read_json(output / "evaluation/summary.json")
    # No target ground truth is decoded above this point.
    source = Path(config["input_run"])
    cohorts = {name: Cohort(source, name, manifest) for name in config["cohorts"]}
    parent_episodes = {(e["cohort"], e["plan"]["key"]): e for e in parent_seal["episodes"]}
    observations, missing = [], []
    for episode in seal["episodes"]:
        name, plan = episode["cohort"], episode["plan"]
        cohort = cohorts[name]
        split = cohort.split(plan)
        truth = cohort.label_values(split["target_test"])[split["target_test"]]
        folder = source / parent_episodes[(name, plan["key"])]["folder"]
        for model in config["models"]:
            scored = read_json(output / f"scores/{name}/{plan['key']}/{model}.json")["result"]
            with np.load(folder / model / "target_predictions.npz", allow_pickle=False) as handle:
                if not np.array_equal(handle["indices"], split["target_test"]):
                    raise ValueError("Saved target rows disagree with this split")
                mcc = float(matthews_corrcoef(truth, handle["prediction"]))
            context = {
                "cohort": name,
                "target": plan["target"],
                "validation": plan["validation"],
                "seed": plan["seed"],
                "model": model,
            }
            observations.append({**context, "target_mcc": mcc, "scores": scored["scores"]})
            missing.extend(
                {**context, "metric": metric, "reason": reason}
                for metric, reason in scored["unavailable"].items()
            )
    grouped = defaultdict(list)
    for row in observations:
        grouped[(row["cohort"], row["target"], row["validation"], row["model"])].append(row)
    averaged = []
    for (cohort, target, validation, model), rows in grouped.items():
        # Do not average away a failed seed to manufacture complete model coverage.
        if len(rows) != len(config["seeds"]):
            raise ValueError("Missing seed in the frozen run")
        scores = {
            method: None
            if any(r["scores"][method] is None for r in rows)
            else float(np.mean([r["scores"][method] for r in rows]))
            for method in seal["metrics"]
        }
        averaged.append(
            {
                "cohort": cohort,
                "target": target,
                "validation": validation,
                "model": model,
                "seeds": len(rows),
                "scores": scores,
                "target_mcc": float(np.mean([r["target_mcc"] for r in rows])),
            }
        )
    methods = [*seal["metrics"], "random"]
    comparisons, rankings = summarize(
        averaged, methods, config["models"], config["evaluation"]["tie_tolerance"]
    )
    per_cohort, macro = [], []
    baseline = [r for r in comparisons if r["metric"] == "validation_mcc"]
    for method in methods:
        available_cohorts = []
        method_rows = [r for r in comparisons if r["metric"] == method]
        for cohort in config["cohorts"]:
            all_rows = [r for r in method_rows if r["cohort"] == cohort]
            valid = [r for r in all_rows if r["available"]]
            values = aggregate_settings(valid)
            per_cohort.append(
                {
                    "cohort": cohort,
                    "metric": method,
                    "settings": len(all_rows),
                    "available_settings": len(valid),
                    "coverage": len(valid) / len(all_rows),
                    **values,
                }
            )
            if valid:
                available_cohorts.append(values)
        complete_cohorts = len(available_cohorts) == len(config["cohorts"])
        values = {
            k: float(np.mean([r[k] for r in available_cohorts]))
            if complete_cohorts and all(r[k] is not None for r in available_cohorts)
            else None
            for k in (
                "spearman",
                "top1",
                "regret",
                "selected_mcc",
                "oracle_mcc",
                "pairwise_accuracy",
            )
        }
        interval = paired_regret_interval(
            method_rows,
            baseline,
            config["cohorts"],
            config["evaluation"]["bootstrap_repetitions"],
            config["evaluation"]["bootstrap_seed"],
        )
        macro.append(
            {
                "metric": method,
                **values,
                **interval,
                "coverage": sum(r["available"] for r in method_rows) / len(method_rows),
            }
        )
    folder = output / "evaluation"
    write_csv(
        folder / "model_outcomes.csv",
        [{k: v for k, v in r.items() if k != "scores"} for r in observations],
    )
    write_csv(folder / "rankings.csv", rankings)
    write_csv(folder / "selection_by_setting.csv", comparisons)
    write_csv(folder / "selection_by_cohort.csv", per_cohort)
    write_csv(folder / "metric_comparison.csv", macro)
    write_csv(folder / "unavailable.csv", missing)
    report = {
        "endpoint": "absolute_target_MCC_model_selection",
        "model_episodes": len(observations),
        "settings": len(averaged) // len(config["models"]),
        "models": config["models"],
        "criteria_including_random": len(methods),
        "target_labels_used_for_selection": False,
        "aggregation": "mean seeds within model/setting; then target centres; then cohorts equally",
        "intervals": (
            "paired target-centre cluster bootstrap, conditional on frozen heads, "
            "scores and patch outcomes"
        ),
        "interpretation": (
            "Exploratory extension after inspecting these targets; new criteria/weights "
            "require new held-out confirmation."
        ),
        "metrics": sorted(macro, key=lambda r: (r["regret"] is None, r["regret"] or 0.0)),
    }
    write_json(folder / "summary.json", report)
    write_json(
        marker,
        {
            "inputs": evaluation_inputs,
            "files": {
                name: file_hash(folder / name)
                for name in (
                    "model_outcomes.csv",
                    "rankings.csv",
                    "selection_by_setting.csv",
                    "selection_by_cohort.csv",
                    "metric_comparison.csv",
                    "unavailable.csv",
                    "summary.json",
                )
            },
        },
    )
    from .reporting import report as write_report

    write_report(output)
    return report
