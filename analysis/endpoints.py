"""Within-setting association of every score with the drop endpoints.

For each classifier and setting, scores and MCC are averaged over the five seeds, and each score is
correlated (Spearman) across the ten encoders with: smaller drop (target minus held-out source MCC),
source-adjusted target MCC (residual of target MCC after regressing it on held-out source MCC),
partial Spearman with target MCC given source MCC, retention (target / source MCC) and target MCC.
Values are averaged over validation centres within targets, targets within tasks, tasks and
classifiers. The same statistics are computed for the five SBBM/WBM margin-combination controls.

Run from the repository root: ``python -m analysis.endpoints`` (after ``analysis.summaries``).
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import matthews_corrcoef

from analysis import paths
from experiments.metric_prediction.data import Cohort

ROOT = paths.ROOT
RESULTS = paths.RESULTS
OUT = paths.STATS
HEADS = paths.HEADS
PARENT = paths.PROBES
AGG = paths.AGGREGATION
HEAD_NAMES = ("linear", "rbf_svm", "mlp")
CONTROL_NAMES = ("source_only", "validation_only", "within_min", "within_mean", "shared_min")
CONTROL_LABELS = dict(
    zip(CONTROL_NAMES, ("Source only", "Validation only", "Within-min", "WBM", "SBBM"))
)
ENDPOINTS = (
    "negative_drop_rho",
    "source_adjusted_rho",
    "partial_spearman",
    "retention_rho",
    "target_rho",
)
TOL = 1e-12
INPUTS = {}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def record(path, expected=None):
    path = Path(path)
    digest = sha(path)
    if expected is not None:
        assert digest == expected, f"Changed input: {path}"
    INPUTS[str(path)] = digest
    return path


def load_json(path, expected=None):
    return json.loads(record(path, expected).read_text())


def read_csv(path, expected=None):
    with record(path, expected).open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    rows = list(rows)
    assert rows, name
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: "" if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                    for k, v in row.items()
                }
            )


def families(catalogue, models):
    """Add the score family to each catalogue row, plus the fixed-encoder and random policies."""
    new = []
    for row in catalogue:
        key = row["reference_key"]
        if row["category"] == "Feature transferability":
            family = "feature transferability"
        elif row["category"] == "Classifier-derived scores":
            family = "prediction-based"
        elif (
            key == "within_mean"
            or "fisher" in key
            or key in {"source_silhouette", "validation_silhouette", "pooled_biology_silhouette"}
        ):
            family = "separability"
        else:
            family = "robustness/shift"
        new.append({**row, "family": family})
    for model in models:
        new.append(
            {
                "category": "Fixed choices and random reference",
                "name": "Always " + model,
                "reference_key": "always__" + model,
                "configuration_keys": "always__" + model,
                "configurations": 1,
                "family": "fixed/random",
            }
        )
    new.append(
        {
            "category": "Fixed choices and random reference",
            "name": "Uniform random",
            "reference_key": "random",
            "configuration_keys": "random",
            "configurations": 1,
            "family": "fixed/random",
        }
    )
    return new


def correlations(a, b):
    """Pearson correlation of each row in a with b; constants stay undefined."""
    a, b = np.atleast_2d(a), np.asarray(b)
    ac, bc = a - a.mean(axis=1, keepdims=True), b - b.mean()
    denominator = np.linalg.norm(ac, axis=1) * np.linalg.norm(bc)
    ok = (np.ptp(a, axis=1) > TOL) & (np.ptp(b) > TOL) & (denominator > 0)
    result = np.full(len(a), np.nan)
    np.divide(ac @ bc, denominator, out=result, where=ok)
    return np.clip(result, -1, 1)


def endpoint_values(scores, source, target):
    """Rows are score configurations, columns are the same ten seed-averaged FMs."""
    assert scores.shape[1] == 10
    assert np.isfinite(scores).all() and np.isfinite([source, target]).all()
    ranked_scores = rankdata(scores, axis=1, method="average")
    # Use the original score range for the same numerical-constant convention as selection.
    constants = np.ptp(scores, axis=1) <= TOL
    xs = source - source.mean()
    ys = target - target.mean()
    beta = float(xs @ ys / (xs @ xs)) if np.ptp(source) > TOL else 0.0
    residual = ys - beta * xs
    assert abs(residual.mean()) < 1e-10
    if np.ptp(source) > TOL:
        assert abs(float(xs @ residual)) < 1e-10
    negdrop = target - source
    retention = np.full(10, np.nan)
    np.divide(target, source, out=retention, where=np.abs(source) > TOL)

    def rho(value):
        if not np.isfinite(value).all() or np.ptp(value) <= TOL:
            return np.full(len(scores), np.nan)
        result = correlations(ranked_scores, rankdata(value))
        result[constants] = np.nan
        return result

    source_ranks = rankdata(source)
    target_ranks = rankdata(target)
    xr = source_ranks - source_ranks.mean()
    yr = target_ranks - target_ranks.mean()
    if np.ptp(source) <= TOL:
        partial = np.full(len(scores), np.nan)
    else:
        score_ranks_centered = ranked_scores - ranked_scores.mean(axis=1, keepdims=True)
        score_residuals = score_ranks_centered - np.outer(score_ranks_centered @ xr / (xr @ xr), xr)
        outcome_residuals = yr - xr * (xr @ yr / (xr @ xr))
        partial = correlations(score_residuals, outcome_residuals)
        partial[constants] = np.nan
    result = dict(
        zip(ENDPOINTS, (rho(negdrop), rho(residual), partial, rho(retention), rho(target)))
    )
    return result, residual, retention


def mean_defined(values):
    values = np.asarray(values, dtype=float)
    return float(values[np.isfinite(values)].mean()) if np.isfinite(values).any() else np.nan


def aggregate(rows):
    """Validation centres within targets, targets within tasks, tasks and heads equally."""
    by_target = defaultdict(list)
    for row in rows:
        by_target[row["head"], row["task"], row["target"], row["metric"]].append(row)
    target_rows = []
    for (head, task, target, metric), members in sorted(by_target.items()):
        target_rows.append(
            {
                "head": head,
                "task": task,
                "target": target,
                "metric": metric,
                "settings": len(members),
                **{ep: mean_defined([r[ep] for r in members]) for ep in ENDPOINTS},
                **{
                    ep + "_defined_settings": sum(np.isfinite(r[ep]) for r in members)
                    for ep in ENDPOINTS
                },
            }
        )
    by_task = defaultdict(list)
    for row in target_rows:
        by_task[row["head"], row["task"], row["metric"]].append(row)
    task_rows = []
    for (head, task, metric), members in sorted(by_task.items()):
        task_rows.append(
            {
                "head": head,
                "task": task,
                "metric": metric,
                "settings": sum(r["settings"] for r in members),
                "targets": len(members),
                **{ep: mean_defined([r[ep] for r in members]) for ep in ENDPOINTS},
                **{
                    ep + "_defined_settings": sum(r[ep + "_defined_settings"] for r in members)
                    for ep in ENDPOINTS
                },
            }
        )
    for task, metric in sorted({(r["task"], r["metric"]) for r in task_rows}):
        members = [r for r in task_rows if r["task"] == task and r["metric"] == metric]
        assert len(members) == 3
        task_rows.append(
            {
                "head": "combined",
                "task": task,
                "metric": metric,
                "settings": members[0]["settings"],
                "targets": members[0]["targets"],
                **{ep: mean_defined([r[ep] for r in members]) for ep in ENDPOINTS},
                **{
                    ep + "_defined_settings": sum(r[ep + "_defined_settings"] for r in members)
                    for ep in ENDPOINTS
                },
            }
        )
    summary = []
    for head, metric in sorted({(r["head"], r["metric"]) for r in task_rows}):
        members = [r for r in task_rows if r["head"] == head and r["metric"] == metric]
        assert len(members) == 8
        summary.append(
            {
                "head": head,
                "task": "all",
                "metric": metric,
                "tasks": len(members),
                "settings": sum(r["settings"] for r in members),
                **{ep: mean_defined([r[ep] for r in members]) for ep in ENDPOINTS},
                **{
                    ep + "_defined_settings": sum(r[ep + "_defined_settings"] for r in members)
                    for ep in ENDPOINTS
                },
            }
        )
    return task_rows, summary


def source_predictions(outcomes, config, prepared, parent_seal):
    """Held-out source MCC of the logistic probes, computed from their saved predictions."""
    cohorts, lookup = {}, {}
    for ep in config["episodes"]:
        task, plan = ep["cohort"], ep["plan"]
        if task not in cohorts:
            record(
                PARENT / f"prepared/{task}/rows.csv", prepared["files"][f"prepared/{task}/rows.csv"]
            )
            cohorts[task] = Cohort(PARENT, task, prepared)
        cohort = cohorts[task]
        relative = f"prepared/{task}/splits/{plan['key']}.npz"
        record(PARENT / relative, prepared["files"][relative])
        indices = cohort.split(plan)["id_test"]
        assert plan["target"] not in set(cohort.centres[indices])
        assert plan["validation"] not in set(cohort.centres[indices])
        for centre in np.unique(cohort.centres[indices]):
            relative = f"prepared/{task}/" + prepared["cohorts"][task]["labels"][centre]
            record(PARENT / relative, prepared["files"][relative])
        truth = cohort.label_values(
            indices, forbidden_centres=(plan["target"], plan["validation"])
        )[indices]
        for model in config["models"]:
            relative = f"predictions/{task}/{plan['key']}/{model}/id_predictions.npz"
            with np.load(
                record(PARENT / relative, parent_seal["files"][relative]), allow_pickle=False
            ) as data:
                assert np.array_equal(data["indices"], indices)
                key = (task, model, str(plan["seed"]), plan["target"], plan["validation"])
                assert key not in lookup
                lookup[key] = float(matthews_corrcoef(truth, data["prediction"]))
    assert len(lookup) == 5300
    for row in outcomes:
        if not row["source_mcc"]:
            assert row["head"] == "linear"
            key = tuple(row[k] for k in ("cohort", "model", "seed", "target", "validation"))
            row["source_mcc"] = lookup[key]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    head_manifest = load_json(HEADS / "evaluation/manifest.json")
    outcomes = read_csv(
        HEADS / "evaluation/model_outcomes.csv",
        head_manifest["files"]["evaluation/model_outcomes.csv"],
    )
    assert len(outcomes) == 15900
    config = load_json(HEADS / "run.json")["config"]
    prepared = load_json(PARENT / "prepared.json", config["prepared_sha256"])
    parent_seal = load_json(
        PARENT / "predictions_manifest.json", config["parent_predictions_sha256"]
    )
    catalogue = read_csv(RESULTS / "selector_catalogue.csv")
    assert len(catalogue) == 39
    metrics = sorted({k for row in catalogue for k in row["configuration_keys"].split("|")})
    assert len(metrics) == 100
    metadata = {key: row for row in catalogue for key in row["configuration_keys"].split("|")}
    revised = families(catalogue, config["models"])
    family_map = {
        key: row["family"] for row in revised for key in row["configuration_keys"].split("|")
    }
    write_csv("selector_catalogue.csv", revised)
    agg_manifest = load_json(AGG / "scores_manifest.json")
    assert agg_manifest["target_inputs_used_for_scores"] is False
    agg_rows = read_csv(AGG / "scores.csv", agg_manifest["files"]["scores.csv"])
    agg_lookup = {
        tuple(r[k] for k in ("cohort", "model", "seed", "target", "validation")): r
        for r in agg_rows
    }
    assert len(agg_lookup) == len(agg_rows) == 5300
    for row in outcomes:
        key = tuple(row[k] for k in ("cohort", "model", "seed", "target", "validation"))
        control = agg_lookup[key]
        assert abs(float(row["biological_boundary_margin"]) - float(control["shared_min"])) < 1e-11
        assert abs(float(row["within_mean"]) - float(control["within_mean"])) < 1e-11
        assert all(row[k] != "" for k in metrics), (key, row["head"])
    source_predictions(outcomes, config, prepared, parent_seal)
    groups = defaultdict(list)
    for row in outcomes:
        key = tuple(row[k] for k in ("head", "cohort", "target", "validation", "model"))
        groups[key].append(row)
    panels = defaultdict(dict)
    source_values = []
    for key, members in sorted(groups.items()):
        assert {str(r["seed"]) for r in members} == {"0", "1", "2", "3", "4"} and len(members) == 5
        values = {
            k: float(np.mean([float(r[k]) for r in members]))
            for k in [*metrics, "source_mcc", "target_mcc"]
        }
        control = {
            k: float(
                np.mean(
                    [
                        float(
                            agg_lookup[
                                tuple(
                                    r[f]
                                    for f in ("cohort", "model", "seed", "target", "validation")
                                )
                            ][k]
                        )
                        for r in members
                    ]
                )
            )
            for k in CONTROL_NAMES
        }
        panels[key[:-1]][key[-1]] = (values, control)
    assert len(panels) == 318
    settings, controls = [], []
    models = sorted(config["models"])
    for (head, task, target_centre, validation), panel in sorted(panels.items()):
        assert set(panel) == set(models)
        source = np.array([panel[m][0]["source_mcc"] for m in models])
        target = np.array([panel[m][0]["target_mcc"] for m in models])
        matrix = np.array([[panel[m][0][metric] for m in models] for metric in metrics])
        values, residual, retention = endpoint_values(matrix, source, target)
        context = dict(head=head, task=task, target=target_centre, validation=validation)
        for i, model in enumerate(models):
            source_values.append(
                {
                    **context,
                    "model": model,
                    "source_mcc": source[i],
                    "target_mcc": target[i],
                    "drop": source[i] - target[i],
                    "target_residual": residual[i],
                    "retention_ratio": retention[i],
                    "nonpositive_source_mcc": bool(source[i] <= 0),
                    "seeds": 5,
                }
            )
        for i, metric in enumerate(metrics):
            settings.append(
                {
                    **context,
                    "metric": metric,
                    "family": family_map[metric],
                    **{ep: values[ep][i] for ep in ENDPOINTS},
                }
            )
        control_matrix = np.array(
            [[panel[m][1][metric] for m in models] for metric in CONTROL_NAMES]
        )
        control_stats, _, _ = endpoint_values(control_matrix, source, target)
        for i, metric in enumerate(CONTROL_NAMES):
            controls.append(
                {**context, "metric": metric, **{ep: control_stats[ep][i] for ep in ENDPOINTS}}
            )
    write_csv("setting_statistics.csv", settings)
    write_csv("aggregation_setting_statistics.csv", controls)
    write_csv("seed_averaged_outcomes.csv", source_values)
    tasks, summaries = aggregate(settings)
    for row in tasks + summaries:
        row.update(
            family=family_map[row["metric"]],
            reference_score=metadata[row["metric"]]["name"],
            is_reference=row["metric"] == metadata[row["metric"]]["reference_key"],
        )
    write_csv("robustness_summary.csv", summaries)
    write_csv(
        "robustness_drop.csv",
        [
            {
                k: v
                for k, v in r.items()
                if k
                not in {
                    "source_adjusted_rho",
                    "partial_spearman",
                    "retention_rho",
                    "target_rho",
                    "source_adjusted_rho_defined_settings",
                    "partial_spearman_defined_settings",
                    "retention_rho_defined_settings",
                    "target_rho_defined_settings",
                }
            }
            for r in tasks
        ],
    )
    write_csv(
        "robustness_residual.csv",
        [
            {
                k: v
                for k, v in r.items()
                if k not in {"negative_drop_rho", "negative_drop_rho_defined_settings"}
            }
            for r in tasks
        ],
    )
    control_tasks, control_summary = aggregate(controls)
    write_csv("aggregation_robustness.csv", control_tasks + control_summary)
    # The target-MCC correlations must equal the selection rho of the stored evaluation.
    previous = read_csv(RESULTS / "selector_results.csv")
    previous_index = {(r["head"], r["metric"]): r for r in previous}
    for row in summaries:
        baseline = previous_index[row["head"], row["metric"]]
        assert abs(row["target_rho"] - float(baseline["spearman"])) < 1e-12, row
    # Per-encoder source and target means must equal the summary table.
    means = []
    for model in models:
        by_head = []
        for head in HEAD_NAMES:
            by_task = []
            for task in sorted({r["task"] for r in source_values}):
                targets = []
                members = [
                    r
                    for r in source_values
                    if r["model"] == model and r["head"] == head and r["task"] == task
                ]
                for centre in sorted({r["target"] for r in members}):
                    targets.append(
                        np.mean(
                            [
                                [r["source_mcc"], r["target_mcc"]]
                                for r in members
                                if r["target"] == centre
                            ],
                            axis=0,
                        )
                    )
                by_task.append(np.mean(targets, axis=0))
            by_head.append(np.mean(by_task, axis=0))
        means.append((model, np.mean(by_head, axis=0)))
    current_fm = {r["model"]: r for r in read_csv(RESULTS / "fm_summary.csv")}
    for model, values in means:
        assert np.allclose(
            values,
            [float(current_fm[model]["source_mcc"]), float(current_fm[model]["target_mcc"])],
            atol=1e-12,
            rtol=0,
        )
    # The shared-min and within-mean controls are SBBM and WBM.
    index = {(r["head"], r["metric"]): r for r in summaries}
    for row in control_summary:
        equivalent = {"shared_min": "biological_boundary_margin", "within_mean": "within_mean"}.get(
            row["metric"]
        )
        if equivalent:
            assert all(
                np.isclose(row[ep], index[row["head"], equivalent][ep], equal_nan=True, atol=1e-12)
                for ep in ENDPOINTS
            )
    output_hashes = {p.name: sha(p) for p in sorted(OUT.glob("*.csv"))}
    manifest = {
        "script_sha256": sha(Path(__file__)),
        "input_sha256": INPUTS,
        "outputs_sha256": output_hashes,
        "counts": {
            "outcomes": 15900,
            "seeded_settings": 530,
            "head_settings": 318,
            "distinct_scores": 39,
            "score_configurations": 100,
        },
        "undefined_handling": "Undefined correlations stay missing; each level of the hierarchy averages the defined values.",
        "retention": "Ratio of seed-averaged target and source MCC; undefined when |source MCC| <= 1e-12.",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Endpoint statistics written to {OUT}", flush=True)


if __name__ == "__main__":
    main()
