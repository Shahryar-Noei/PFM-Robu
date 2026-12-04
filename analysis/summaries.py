"""Summary tables of the encoder-selection results, read from the probe and head-comparison runs.

Writes to the analysis output directory (``paths.RESULTS``):

- ``selector_results.csv``, ``results_by_task.csv``: selection rho, best rate and regret of every
  score, per classifier and combined (equal weight per classifier), overall and per task;
- ``fixed_encoder_results.csv``, ``fixed_encoder_by_task.csv``: always choosing the same encoder;
- ``selector_catalogue.csv``: the 39 scores, each with its reference and alternative configurations;
- ``fm_summary.csv``: average SBBM, WBM, RI, source, validation and target MCC and drop per encoder;
- ``split_counts.csv``: patches per partition and setting;
- ``stats/final/seed_level_outcomes.csv``: held-out source and target MCC per classifier, setting,
  encoder and seed.

No model is fitted. Held-out source MCC of the logistic probes is recomputed from their saved
predictions.

Run from the repository root: ``python -m analysis.summaries``.
"""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from sklearn.metrics import matthews_corrcoef

from analysis import paths
from experiments.metric_prediction.artifacts import file_hash, read_json
from experiments.metric_prediction.data import Cohort
from experiments.model_selection.evaluation import aggregate_settings

TASKS = (
    "camelyon",
    "tcga",
    "ccrcc",
    "histopantum_ovarian",
    "tcgaut_lung",
    "tcgaut_breast",
    "tcgaut_brain",
    "tcgaut_endometrial",
)
MODELS = (
    "uni2-h",
    "h-optimus-0",
    "h0-mini",
    "genbio-pathfm",
    "kaiko-vitb8",
    "virchow2",
    "conch-v1.5",
    "phikon-v2",
    "musk",
    "ctranspath",
)
HEADS = ("linear", "rbf_svm", "mlp")
# Scores shown in the main selection table and the fixed encoders compared with them.
MAIN_GEOMETRY = [
    "biological_boundary_margin",
    "within_mean",
    "pathorob_ri",
    "source_fisher_regularized",
    "validation_fisher_regularized",
    "pooled_biology_silhouette",
    "class_direction_alignment",
    "negative_mmd_sv",
    "negative_frechet_sv",
]
MAIN_FEATURE = [
    "advanced__validation__logme",
    "advanced__validation__hscore_shrinkage",
    "advanced__validation__gbc_diagonal",
]
MAIN_PREDICTION = [
    "validation_mcc",
    "literature__validation__leep__source_temperature",
    "validation_confidence__validation_temperature",
    "negative_validation_entropy__validation_temperature",
    "literature__validation__nuclear_norm__validation_temperature",
    "literature__validation__atc_mc__validation_temperature__validation_geometry",
]
MAIN_FIXED = ["uni2-h", "h-optimus-0", "h0-mini"]


def read(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def verified(run, relative, manifest):
    path = run / relative
    if file_hash(path) != manifest[relative]:
        raise ValueError(f"Changed result file: {path}")
    return path


def fixed_encoder_results(outcomes):
    """Selection statistics of always choosing one encoder, on five-seed-averaged panels."""
    seeds = defaultdict(dict)
    for row in outcomes:
        key = tuple(row[k] for k in ("head", "cohort", "target", "validation", "model"))
        seeds[key][row["seed"]] = float(row["target_mcc"])
    panels = defaultdict(dict)
    for key, values in seeds.items():
        assert set(values) == {"0", "1", "2", "3", "4"}
        panels[key[:-1]][key[-1]] = float(np.mean(list(values.values())))
    grouped = defaultdict(list)
    for (head, task, target, validation), models in panels.items():
        assert set(models) == set(MODELS)
        oracle = max(models.values())
        for model, value in models.items():
            grouped[head, task, model].append(
                {
                    "target": target,
                    "validation": validation,
                    "spearman": None,
                    "top1": float(np.isclose(value, oracle, atol=1e-12, rtol=0)),
                    "regret": max(0.0, oracle - value),
                    "selected_mcc": value,
                    "oracle_mcc": oracle,
                    "pairwise_accuracy": None,
                }
            )
    by_task = [
        {
            "head": head,
            "cohort": task,
            "model": model,
            "metric": f"always__{model}",
            "settings": len(rows),
            "available_settings": len(rows),
            "coverage": 1.0,
            **aggregate_settings(rows),
        }
        for (head, task, model), rows in grouped.items()
    ]
    numeric = ("top1", "regret", "selected_mcc", "oracle_mcc")

    def average(rows, **identity):
        count = sum(int(r["settings"]) for r in rows)
        return {
            **identity,
            "settings": count,
            "available_settings": count,
            "coverage": 1.0,
            "spearman": None,
            **{k: float(np.mean([r[k] for r in rows])) for k in numeric},
        }

    for task in TASKS:
        for model in MODELS:
            rows = [r for r in by_task if r["cohort"] == task and r["model"] == model]
            by_task.append(
                average(rows, head="combined", cohort=task, model=model, metric=f"always__{model}")
            )
    summary = []
    for head in HEADS:
        for model in MODELS:
            rows = [r for r in by_task if r["head"] == head and r["model"] == model]
            assert len(rows) == len(TASKS)
            summary.append(average(rows, head=head, model=model, metric=f"always__{model}"))
    for model in MODELS:
        rows = [r for r in summary if r["model"] == model]
        summary.append(average(rows, head="combined", model=model, metric=f"always__{model}"))
    return summary, by_task


def catalogue(summaries):
    """The 39 distinct scores: one reference configuration each, plus its alternatives."""
    complete = {
        r["metric"] for r in summaries if r["head"] == "combined" and r["coverage"] == "1.0"
    }

    def variants(prefix):
        return sorted(k for k in complete if k.startswith(prefix))

    families = [
        (
            "Geometry and robustness",
            [
                ("biological_boundary_margin", "SBBM", ["biological_boundary_margin"]),
                ("within_mean", "WBM", ["within_mean"]),
                ("pathorob_ri", "Robustness Index", ["pathorob_ri"]),
                (
                    "source_fisher_regularized",
                    "Source Fisher (regularized)",
                    ["source_fisher", "source_fisher_regularized"],
                ),
                (
                    "validation_fisher_regularized",
                    "Validation Fisher (regularized)",
                    ["validation_fisher", "validation_fisher_regularized"],
                ),
                ("minimum_domain_fisher", "Minimum-domain Fisher", ["minimum_domain_fisher"]),
                ("source_silhouette", "Source biological silhouette", ["source_silhouette"]),
                (
                    "validation_silhouette",
                    "Validation biological silhouette",
                    ["validation_silhouette"],
                ),
                (
                    "pooled_biology_silhouette",
                    "Pooled biological silhouette",
                    ["pooled_biology_silhouette"],
                ),
                (
                    "negative_domain_silhouette",
                    "Negative domain silhouette",
                    ["negative_domain_silhouette"],
                ),
                (
                    "class_direction_alignment",
                    "Class-direction alignment",
                    ["class_direction_alignment"],
                ),
                (
                    "negative_class_centroid_shift",
                    "Negative class-centroid shift",
                    ["negative_class_centroid_shift"],
                ),
                (
                    "draft_centroid_sdr_mean",
                    "Separation / centroid shift (mean)",
                    ["draft_centroid_sdr_mean", "draft_centroid_sdr_worst"],
                ),
                ("draft_mmd_sdr", "Separation / MMD shift", ["draft_mmd_sdr"]),
                (
                    "negative_class_mmd_mean",
                    "Negative class MMD (mean)",
                    ["negative_class_mmd_mean", "negative_class_mmd_worst"],
                ),
                (
                    "negative_class_frechet_mean",
                    "Negative class Frechet (mean)",
                    ["negative_class_frechet_mean", "negative_class_frechet_worst"],
                ),
                (
                    "negative_mmd_sv",
                    "Negative MMD (PCA64, multiscale)",
                    variants("negative_mmd_sv"),
                ),
                (
                    "negative_frechet_sv",
                    "Negative Frechet (PCA64)",
                    variants("negative_frechet_sv"),
                ),
                (
                    "negative_sliced_wasserstein_sv",
                    "Negative sliced Wasserstein (PCA64)",
                    variants("negative_sliced_wasserstein_sv"),
                ),
            ],
        ),
        (
            "Feature transferability",
            [
                ("advanced__validation__logme", "LogME", ["advanced__validation__logme"]),
                (
                    "advanced__validation__hscore_shrinkage",
                    "Shrinkage H-score",
                    ["advanced__validation__hscore_shrinkage"],
                ),
                (
                    "advanced__validation__gbc_diagonal",
                    "Gaussian class overlap (diagonal)",
                    ["advanced__validation__gbc_diagonal", "advanced__validation__gbc_spherical"],
                ),
            ],
        ),
        (
            "Classifier-derived scores",
            [
                ("validation_mcc", "Validation MCC", ["validation_mcc"]),
                ("source_reference_mcc", "Source-reference MCC", ["source_reference_mcc"]),
                ("validation_knn_mcc", "Validation kNN MCC", ["validation_knn_mcc"]),
                (
                    "validation_nearest_centroid_mcc",
                    "Validation nearest-centroid MCC",
                    ["validation_nearest_centroid_mcc"],
                ),
            ],
        ),
    ]
    for key, name in (
        ("validation_confidence", "Confidence"),
        ("negative_validation_entropy", "Negative entropy"),
        ("validation_margin_mean", "Mean probability margin"),
        ("validation_margin_q10", "Lower-decile probability margin"),
        ("validation_prediction_mutual_information", "Prediction mutual information"),
        ("validation_snd", "Soft neighbourhood density"),
    ):
        families[-1][1].append(
            (
                key,
                name + " (S-cal)",
                sorted(k for k in complete if k == key or k.startswith(key + "__")),
            )
        )
    for suffix, name in (
        ("leep", "LEEP"),
        ("nuclear_norm", "Prediction nuclear norm"),
        ("mano", "MaNo"),
        ("atc_mc", "ATC confidence"),
        ("atc_ne", "ATC entropy"),
        ("cot", "Confidence optimal transport"),
        ("cott", "Thresholded transport"),
    ):
        prefix = "literature__validation__" + suffix + "__"
        key = prefix + ("uncalibrated" if suffix == "mano" else "source_temperature")
        if suffix in ("atc_mc", "atc_ne", "cot", "cott"):
            key += "__source_reference"
        families[-1][1].append(
            (key, name + (" (raw)" if suffix == "mano" else " (S-cal)"), variants(prefix))
        )
    rows, covered = [], set()
    for group, entries in families:
        for key, name, keys in entries:
            assert key in complete, key
            covered.update(keys)
            rows.append(
                {
                    "category": group,
                    "name": name,
                    "reference_key": key,
                    "configuration_keys": "|".join(keys),
                    "configurations": len(keys),
                }
            )
    # Two stored aliases equal validation MCC exactly and are not counted as separate scores.
    aliases = {"validation_mcc_minus_extra_mmd_w0", "validation_mcc_minus_target_mmd_w0"}
    assert complete - covered - aliases - {"random"} == set(), complete - covered - aliases
    assert len(rows) == 39
    return rows


def source_mcc(config, prepared, seal):
    """Held-out source MCC of the logistic probes, from their saved predictions."""
    values, cohorts = {}, {}
    for episode in config["episodes"]:
        task, plan = episode["cohort"], episode["plan"]
        cohort = cohorts.setdefault(task, Cohort(paths.PROBES, task, prepared))
        split = cohort.split(plan)
        truth = cohort.label_values(split["id_test"])[split["id_test"]]
        for model in config["models"]:
            relative = f"predictions/{task}/{plan['key']}/{model}/id_predictions.npz"
            with np.load(
                verified(paths.PROBES, relative, seal["files"]), allow_pickle=False
            ) as data:
                assert np.array_equal(data["indices"], split["id_test"])
                values[task, model, str(plan["seed"]), plan["target"], plan["validation"]] = float(
                    matthews_corrcoef(truth, data["prediction"])
                )
    return values


def main():
    evaluation = read_json(paths.HEADS / "evaluation/manifest.json")
    for relative in evaluation["files"]:
        verified(paths.HEADS, relative, evaluation["files"])
    config = read_json(paths.HEADS / "run.json")["config"]
    prepared = read_json(paths.PROBES / "prepared.json")
    seal = read_json(paths.PROBES / "predictions_manifest.json")
    assert file_hash(paths.PROBES / "prepared.json") == seal["prepared_sha256"]
    labels = config["report_scores"]
    # SBBM is the only biological-boundary variant reported; WBM is listed last.
    included = [
        k
        for k in labels
        if not k.startswith("biological_boundary_") or k == "biological_boundary_margin"
    ]
    included = [k for k in included if k != "within_mean"] + ["within_mean"]
    report = read(paths.HEADS / "evaluation/report.csv")
    selector_results = [r for r in report if r["metric"] in included]
    write(paths.RESULTS / "selector_results.csv", selector_results)
    write(
        paths.RESULTS / "results_by_task.csv",
        [
            r
            for r in read(paths.HEADS / "evaluation/report_by_dataset.csv")
            if r["metric"] in included
        ],
    )
    write(paths.RESULTS / "selector_catalogue.csv", catalogue(selector_results))
    outcomes = read(paths.HEADS / "evaluation/model_outcomes.csv")
    summary, by_task = fixed_encoder_results(outcomes)
    write(paths.RESULTS / "fixed_encoder_results.csv", summary)
    write(paths.RESULTS / "fixed_encoder_by_task.csv", by_task)

    partitions = []
    for task in TASKS:
        path = paths.PROBES / "prepared" / task / "partition_summary.csv"
        assert file_hash(path) == prepared["files"][str(path.relative_to(paths.PROBES))]
        partitions.extend({"task": task, **r} for r in read(path))
    write(paths.RESULTS / "split_counts.csv", partitions)

    recovered = source_mcc(config, prepared, seal)
    seed_level, grouped = [], defaultdict(list)
    for r in outcomes:
        source = (
            float(r["source_mcc"])
            if r["source_mcc"]
            else recovered[r["cohort"], r["model"], r["seed"], r["target"], r["validation"]]
        )
        target = float(r["target_mcc"])
        seed_level.append(
            {k: r[k] for k in ("head", "cohort", "target", "validation", "model", "seed")}
            | {"source_mcc": source, "target_mcc": target}
        )
        grouped[r["model"], r["head"], r["cohort"], r["target"], r["validation"]].append(
            [
                float(r["biological_boundary_margin"]),
                float(r["within_mean"]),
                float(r["pathorob_ri"]),
                source,
                float(r["validation_mcc"]),
                target,
                source - target,
            ]
        )
    write(paths.FINAL / "seed_level_outcomes.csv", seed_level)
    # Seeds within setting, settings within target, targets within task, tasks, then classifiers.
    for _ in range(4):
        next_group = defaultdict(list)
        for key, values in grouped.items():
            next_group[key[:-1]].append(np.mean(values, axis=0))
        grouped = next_group
    fm = [
        {
            "model": key[0],
            **dict(
                zip(
                    (
                        "sbbm_min",
                        "within_mean",
                        "ri",
                        "source_mcc",
                        "validation_mcc",
                        "target_mcc",
                        "mcc_drop",
                    ),
                    np.mean(v, axis=0),
                    strict=True,
                )
            ),
        }
        for key, v in grouped.items()
    ]
    fm.sort(key=lambda r: r["target_mcc"], reverse=True)
    write(paths.RESULTS / "fm_summary.csv", fm)
    print(f"Summaries written to {paths.RESULTS}")


if __name__ == "__main__":
    main()
