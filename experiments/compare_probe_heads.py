"""Compare frozen robustness scores against linear, RBF-SVM and MLP outcomes.

Reuses sealed embeddings, patient splits, source CV folds and metric scores.
Only new nonlinear heads are fitted. Target labels are opened in evaluate(),
after every prediction has been sealed. No metric definitions live here.
"""

import argparse
import inspect
import logging
import shutil
import time
import warnings
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import matthews_corrcoef
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from experiments.metric_prediction.artifacts import (
    digest,
    environment_versions,
    file_hash,
    read_json,
    stage_lock,
    write_csv,
    write_json,
    write_npz,
)
from experiments.metric_prediction.data import Cohort
from experiments.metric_prediction.protocol import checked_checkpoint
from experiments.model_selection import metrics as metric_library
from experiments.model_selection.evaluation import aggregate_settings, selection_statistics

LOG = logging.getLogger(__name__)
HEADS = ("linear", "rbf_svm", "mlp")
SCORES = {
    "biological_boundary_margin": "Original SBBM",
    "biological_boundary_radial_mcc": "SBBM robust shared MCC",
    "pathorob_ri": "PathoROB RI",
    "source_fisher_regularized": "Source regularized Fisher",
    "validation_mcc": "Validation MCC (head-specific)",
}
GEOMETRY_SCORES = {
    "source_fisher": "Source Fisher",
    "validation_fisher": "Validation Fisher",
    "validation_fisher_regularized": "Validation regularized Fisher",
    "minimum_domain_fisher": "Minimum-domain Fisher",
    "source_silhouette": "Source class silhouette",
    "validation_silhouette": "Validation class silhouette",
    "pooled_biology_silhouette": "Pooled class silhouette",
    "negative_domain_silhouette": "Negative centre silhouette",
    "class_direction_alignment": "Class-direction alignment",
    "negative_class_centroid_shift": "Negative class-centroid shift",
    "negative_class_mmd_mean": "Negative class MMD, mean",
    "negative_class_mmd_worst": "Negative class MMD, worst",
    "negative_class_frechet_mean": "Negative class Frechet, mean",
    "negative_class_frechet_worst": "Negative class Frechet, worst",
    "draft_centroid_sdr_mean": "Centroid separation/shift, mean",
    "draft_centroid_sdr_worst": "Centroid separation/shift, worst",
    "draft_mmd_sdr": "MMD separation/shift",
    "advanced__validation__hscore_shrinkage": "H-score, shrinkage",
    "advanced__validation__logme": "LogME",
    "advanced__validation__gbc_diagonal": "GBC, diagonal",
    "advanced__validation__gbc_spherical": "GBC, spherical",
    "negative_mmd_sv": "Negative source-validation MMD",
    "negative_frechet_sv": "Negative source-validation Frechet",
    "negative_sliced_wasserstein_sv": "Negative source-validation sliced Wasserstein",
}
DEFAULT_COHORTS = (
    "camelyon",
    "tcga",
    "ccrcc",
    "histopantum_ovarian",
    "tcgaut_lung",
    "tcgaut_breast",
    "tcgaut_brain",
    "tcgaut_endometrial",
)
SETTINGS = {
    "rbf_svm": {"c_values": [0.1, 1.0, 10.0], "gamma": "scale", "cache_size": 256},
    "mlp": {
        "alphas": [0.001, 0.1],
        "hidden_layer_sizes": [64],
        "max_iter": 200,
        "batch_size": 256,
        "learning_rate_init": 0.001,
    },
}
PARTITIONS = ("target_test", "validation_outcome", "id_test", "reference")


def choose_plans(spec, seed, limit):
    """Outcome-blind cycle: each centre is target, the next is validation.

    A pilot takes evenly spaced targets in alphabetical order. Zero means all
    saved centre pairs, not just the cycle. Never inspect MCC or metric scores.
    """
    plans = [p for p in spec["plans"] if p["seed"] == seed]
    if not plans:
        raise ValueError(f"No saved plans for seed {seed}")
    if limit == 0:
        return plans
    if limit < 0:
        raise ValueError("panels-per-cohort must be nonnegative")
    centres = sorted({p["target"] for p in plans})
    cycle = []
    for i, target in enumerate(centres):
        validation = centres[(i + 1) % len(centres)]
        cycle.append(
            next(p for p in plans if (p["target"], p["validation"]) == (target, validation))
        )
    indices = np.linspace(0, len(cycle) - 1, min(limit, len(cycle)), dtype=int)
    return [cycle[i] for i in indices]


def source_folds(cohort, plan, split, labels, prepared):
    """Read the curator's exact absolute folds and map them to source rows."""
    path = cohort.folder / "source_cv" / f"{plan['key']}.npz"
    relative = str(path.relative_to(cohort.folder.parent.parent))
    if file_hash(path) != prepared["files"][relative]:
        raise ValueError("Saved source CV folds changed")
    train = split["train"]
    if len(np.unique(train)) != len(train):
        raise ValueError("Repeated training rows")
    lookup = {int(row): i for i, row in enumerate(train)}
    result = []
    held_out = []
    with np.load(path, allow_pickle=False) as saved:
        expected = {
            f"{kind}_{i}"
            for i in range(plan["source_cv_folds"])
            for kind in ("train", "validation")
        }
        if set(saved.files) != expected:
            raise ValueError("Unexpected source CV archive")
        for i in range(plan["source_cv_folds"]):
            a, b = saved[f"train_{i}"], saved[f"validation_{i}"]
            if not np.array_equal(np.sort(np.concatenate([a, b])), np.sort(train)):
                raise ValueError("CV rows differ from source training")
            if set(cohort.groups[a]) & set(cohort.groups[b]):
                raise ValueError("Patient leakage in source CV")
            if set(labels[a]) != set(range(cohort.classes)) or set(labels[b]) != set(
                range(cohort.classes)
            ):
                raise ValueError("Source CV lacks classes")
            result.append(
                (np.array([lookup[int(v)] for v in a]), np.array([lookup[int(v)] for v in b]))
            )
            held_out.extend(b.tolist())
    if sorted(held_out) != sorted(train.tolist()):
        raise ValueError("CV must hold out each source row exactly once")
    return result


def candidates(head, settings):
    if head == "rbf_svm":
        return [{"C": c} for c in settings[head]["c_values"]]
    if head == "mlp":
        return [{"alpha": alpha} for alpha in settings[head]["alphas"]]
    raise ValueError(f"Unknown nonlinear head {head}")


def make_estimator(head, parameters, settings, seed):
    """Accept any fixed feature vector, including a future slide embedding."""
    if head == "rbf_svm":
        model = SVC(
            kernel="rbf",
            class_weight="balanced",
            gamma=settings[head]["gamma"],
            cache_size=settings[head]["cache_size"],
            **parameters,
        )
    elif head == "mlp":
        if "sample_weight" not in inspect.signature(MLPClassifier.fit).parameters:
            raise RuntimeError("Weighted MLP fitting requires scikit-learn >=1.7")
        options = {k: v for k, v in settings[head].items() if k != "alphas"}
        options["hidden_layer_sizes"] = tuple(options["hidden_layer_sizes"])
        model = MLPClassifier(
            activation="relu",
            solver="adam",
            early_stopping=False,
            random_state=seed,
            tol=1e-4,
            n_iter_no_change=20,
            **options,
            **parameters,
        )
    else:
        raise ValueError(f"Unknown nonlinear head {head}")
    return make_pipeline(StandardScaler(), model)


def train_estimator(head, x, y, parameters, settings, seed):
    model = make_estimator(head, parameters, settings, seed)
    fit_args = {}
    if head == "mlp":
        fit_args["mlpclassifier__sample_weight"] = compute_sample_weight("balanced", y)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y, **fit_args)
    notes = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
    return model, notes


def fit_head(head, x, y, folds, settings, seed):
    """Select by source-only grouped CV MCC, then refit on the same source train."""
    trials = []
    for parameters in candidates(head, settings):
        scores, notes = [], []
        for i, (a, b) in enumerate(folds):
            model, messages = train_estimator(head, x[a], y[a], parameters, settings, seed + i)
            scores.append(float(matthews_corrcoef(y[b], model.predict(x[b]))))
            notes.extend(messages)
        trials.append(
            {
                "parameters": parameters,
                "fold_mcc": scores,
                "mean_mcc": float(np.mean(scores)),
                "convergence_warnings": notes,
            }
        )
    # Fixed candidate order resolves ties. It is never selected with target outcomes.
    chosen = max(range(len(trials)), key=lambda i: trials[i]["mean_mcc"])
    model, notes = train_estimator(head, x, y, trials[chosen]["parameters"], settings, seed)
    return model, {
        "trials": trials,
        "selected_parameters": trials[chosen]["parameters"],
        "source_cv_mcc": trials[chosen]["mean_mcc"],
        "final_convergence_warnings": notes,
        "fit_classes": model.classes_.tolist(),
    }


def verified_json(root, relative, files):
    path = root / relative
    if file_hash(path) != files[relative]:
        raise ValueError(f"Sealed input changed: {path}")
    return read_json(path)


def predict_job(
    parent,
    prepared,
    episode,
    model,
    head,
    output,
    identity,
    settings,
    threads,
    store_estimator=False,
):
    name, plan = episode["cohort"], episode["plan"]
    folder = output / "predictions" / name / plan["key"] / model / head
    binding = {"identity": identity, "cohort": name, "plan": plan, "model": model, "head": head}
    if checked_checkpoint(folder / "checkpoint.json", binding):
        return {"reused": True, "seconds": 0}
    started = time.monotonic()
    cohort = Cohort(parent, name, prepared)
    split = cohort.split(plan)
    all_groups = [
        set(cohort.groups[split[k]])
        for k in (
            "train",
            "reference",
            "id_test",
            "validation_geometry",
            "validation_outcome",
            "target_test",
        )
    ]
    if any(a & b for i, a in enumerate(all_groups) for b in all_groups[i + 1 :]):
        raise ValueError("Patient overlap across experiment partitions")
    labels = cohort.label_values(split["train"], (plan["target"], plan["validation"]))
    folds = source_folds(cohort, plan, split, labels, prepared)
    features = cohort.features(model)
    with threadpool_limits(limits=threads):
        fitted, detail = fit_head(
            head,
            np.asarray(features[split["train"]], dtype=np.float32),
            labels[split["train"]],
            folds,
            settings,
            plan["seed"],
        )
        arrays = {}
        for key in PARTITIONS:
            rows = split[key]
            predictions = [
                fitted.predict(np.asarray(features[rows[i : i + 2048]]))
                for i in range(0, len(rows), 2048)
            ]
            arrays[key + "_indices"] = rows
            arrays[key + "_prediction"] = np.concatenate(predictions)
    detail.update(
        {
            "seconds": time.monotonic() - started,
            "training_rows": len(split["train"]),
            "feature_dimension": features.shape[1],
            "target_labels_used_for_fitting": False,
            "validation_labels_used_for_fitting": False,
            "early_stopping_validation": False,
        }
    )
    write_npz(folder / "predictions.npz", **arrays)
    write_json(folder / "fit.json", detail)
    filenames = ["fit.json", "predictions.npz"]
    if store_estimator:
        save_estimator(folder / "estimator.joblib", fitted)
        write_json(
            folder / "estimator_checkpoint.json",
            {
                "binding": binding,
                "files": {"estimator.joblib": file_hash(folder / "estimator.joblib")},
            },
        )
    write_json(
        folder / "checkpoint.json",
        {
            "binding": binding,
            "files": {name: file_hash(folder / name) for name in filenames},
        },
    )
    LOG.info("DONE %s / %s / %s / %s: %.1fs", name, plan["key"], model, head, detail["seconds"])
    return {"reused": False, "seconds": detail["seconds"]}


def save_estimator(path, estimator):
    temporary = path.with_name(path.name + ".partial")
    joblib.dump(estimator, temporary)
    temporary.replace(path)


class HeadProbe:
    """Expose head-specific scores through the shared metric library interface.

    MLP scores are its actual output-layer activations, before sigmoid/softmax.
    SVM uses OvR decision scores (binary: [0, decision]); softmax of these scores
    is an explicitly documented probability proxy, not SVC's hidden random CV.
    Hard predictions always remain those of the actual fitted classifier.
    """

    def __init__(self, fitted, head, parameters, settings, seed, classes):
        self.fitted, self.head, self.parameters = fitted, head, parameters
        self.settings, self.seed, self.classes = settings, seed, classes
        self.estimator, self.temperature = self, 1.0

    def decision_function(self, x):
        if self.head == "mlp":
            values = self.fitted[:-1].transform(x)
            network = self.fitted[-1]
            for i, (weights, bias) in enumerate(
                zip(network.coefs_, network.intercepts_, strict=True)
            ):
                values = values @ weights + bias
                if i < len(network.coefs_) - 1:
                    values = np.maximum(values, 0)
            if values.shape[1] == 1:
                values = values[:, 0]
        else:
            values = self.fitted.decision_function(x)
        return np.column_stack([np.zeros(len(values)), values]) if values.ndim == 1 else values

    def predict(self, x):
        return self.fitted.predict(x), softmax(self.decision_function(x) / self.temperature, axis=1)

    def fit_auxiliary(self, x, y, seed):
        fitted, notes = train_estimator(self.head, x, y, self.parameters, self.settings, seed)
        if notes:
            warnings.warn("; ".join(notes), ConvergenceWarning, stacklevel=2)
        return fitted


def validate_reuse_run(path, config):
    """Check provenance before explicitly importing completed subset fits."""
    path = Path(path).resolve()
    previous = read_json(path / "run.json")
    old = previous["config"]
    for key in (
        "selection_run",
        "source",
        "settings",
        "models",
        "versions",
        "scores_sha256",
        "parent_predictions_sha256",
        "prepared_sha256",
    ):
        if old[key] != config[key]:
            raise ValueError(f"Cannot reuse head fits: {key} differs")
    seal = read_json(path / "predictions_manifest.json")
    if not seal.get("complete") or seal["identity"] != previous["identity"]:
        raise ValueError("Reuse requires a complete matching prediction seal")
    if seal.get("target_labels_used_for_fitting") or seal.get("validation_labels_used_for_fitting"):
        raise ValueError("Cannot reuse label-contaminated fits")
    return {
        "path": str(path),
        "identity": previous["identity"],
        "manifest_sha256": file_hash(path / "predictions_manifest.json"),
        "episodes": old["episodes"],
    }


def import_completed_fit(reuse, episode, model, head, output, identity):
    if episode not in reuse["episodes"]:
        return False
    origin = Path(reuse["path"])
    if file_hash(origin / "predictions_manifest.json") != reuse["manifest_sha256"]:
        raise ValueError("Reused prediction manifest changed")
    relative = Path("predictions") / episode["cohort"] / episode["plan"]["key"] / model / head
    old = origin / relative
    binding = {
        "identity": reuse["identity"],
        "cohort": episode["cohort"],
        "plan": episode["plan"],
        "model": model,
        "head": head,
    }
    seal = read_json(origin / "predictions_manifest.json")
    checkpoint = verified_json(origin, str(relative / "checkpoint.json"), seal["files"])
    if checkpoint["binding"] != binding or not checked_checkpoint(old / "checkpoint.json", binding):
        raise ValueError("Reused head checkpoint disagrees with the selected split")
    new = output / relative
    new.mkdir(parents=True, exist_ok=True)
    for name in checkpoint["files"]:
        if file_hash(old / name) != seal["files"][str(relative / name)]:
            raise ValueError("Reused head file differs from its sealed prediction")
        shutil.copyfile(old / name, new / name)
    write_json(
        new / "checkpoint.json",
        {**checkpoint, "binding": {**binding, "identity": identity}, "imported_from": str(old)},
    )
    return True


def extended_job(
    parent,
    prepared,
    episode,
    model,
    head,
    output,
    identity,
    settings,
    threads,
    metric_settings,
    names,
    reuse=None,
):
    """Resume predictions and selector computation independently of one another."""
    name, plan = episode["cohort"], episode["plan"]
    folder = output / "predictions" / name / plan["key"] / model / head
    binding = {"identity": identity, "cohort": name, "plan": plan, "model": model, "head": head}
    if not checked_checkpoint(folder / "checkpoint.json", binding):
        if reuse is None or not import_completed_fit(reuse, episode, model, head, output, identity):
            predict_job(
                parent,
                prepared,
                episode,
                model,
                head,
                output,
                identity,
                settings,
                threads,
                store_estimator=True,
            )
    score_binding = {**binding, "metric_settings": metric_settings, "names": sorted(names)}
    if checked_checkpoint(folder / "scores_checkpoint.json", score_binding):
        return {"reused": True}
    cohort = Cohort(parent, name, prepared)
    split, features = cohort.split(plan), cohort.features(model)
    # Explicitly request only permitted development labels, never final test labels.
    rows = np.concatenate(
        [split[k] for k in ("train", "reference", "validation_geometry", "validation_outcome")]
    )
    labels = cohort.label_values(rows, (plan["target"],))
    metric_library.check_label_budget(labels, cohort.groups, split)
    detail = read_json(folder / "fit.json")
    with threadpool_limits(limits=threads):
        estimator = folder / "estimator.joblib"
        if estimator.exists():
            marker = read_json(folder / "checkpoint.json")
            if "estimator.joblib" not in marker["files"]:
                marker = read_json(folder / "estimator_checkpoint.json")
                if marker["binding"] != binding:
                    raise ValueError("Estimator binding changed")
            if file_hash(estimator) != marker["files"]["estimator.joblib"]:
                raise ValueError("Saved estimator changed")
            fitted = joblib.load(estimator)
        else:
            # Legacy runs saved hard predictions but no fitted estimator. Reuse
            # chosen parameters, repeat only the final fit, and verify every row.
            LOG.info(
                "Recovering selected %s fit, without CV: %s/%s/%s", head, name, plan["key"], model
            )
            fitted, notes = train_estimator(
                head,
                np.asarray(features[split["train"]], dtype=np.float32),
                labels[split["train"]],
                detail["selected_parameters"],
                settings,
                plan["seed"],
            )
            with np.load(folder / "predictions.npz", allow_pickle=False) as saved:
                for key in PARTITIONS:
                    if not np.array_equal(saved[key + "_indices"], split[key]):
                        raise ValueError("Imported prediction rows changed")
                    predicted = np.concatenate(
                        [
                            fitted.predict(np.asarray(features[split[key][i : i + 2048]]))
                            for i in range(0, len(split[key]), 2048)
                        ]
                    )
                    if not np.array_equal(predicted, saved[key + "_prediction"]):
                        raise ValueError(
                            "Recovered estimator does not reproduce sealed predictions"
                        )
            save_estimator(estimator, fitted)
            write_json(
                folder / "estimator_checkpoint.json",
                {
                    "binding": binding,
                    "files": {"estimator.joblib": file_hash(estimator)},
                    "recovered_without_cv": True,
                    "convergence_warnings": notes,
                },
            )
        probe = HeadProbe(
            fitted, head, detail["selected_parameters"], settings, plan["seed"], cohort.classes
        )
        logits = probe.decision_function(features[split["reference"]])
        probe.temperature, calibration = metric_library.fit_temperature(
            logits, labels[split["reference"]], metric_settings["literature"]["temperature_bounds"]
        )
        result = metric_library.probe_head_prediction_scores(
            features, labels, cohort.groups, split, probe, metric_settings, plan["seed"], names
        )
        result["diagnostics"]["source_temperature"] = calibration
        result["diagnostics"]["score_convention"] = (
            "MLP pre-output activations" if head == "mlp" else "softmax of SVM OvR decision scores"
        )
        arrays = {}
        for key in ("reference", "validation_geometry", "validation_outcome"):
            rows = split[key]
            arrays[key + "_indices"] = rows
            arrays[key + "_logits"] = np.concatenate(
                [
                    probe.decision_function(features[rows[i : i + 2048]])
                    for i in range(0, len(rows), 2048)
                ]
            )
        write_npz(folder / "development_predictions.npz", **arrays)
        write_json(folder / "selectors.json", result)
        write_json(
            folder / "scores_checkpoint.json",
            {
                "binding": score_binding,
                "files": {
                    k: file_hash(folder / k)
                    for k in ("selectors.json", "development_predictions.npz")
                },
            },
        )
        # Retain small prediction/selector artifacts, not thousands of dense SVMs.
        estimator.unlink()
        (folder / "estimator_checkpoint.json").unlink(missing_ok=True)
    LOG.info(
        "SCORED %s/%s/%s/%s (%d unavailable)",
        name,
        plan["key"],
        model,
        head,
        len(result["unavailable"]),
    )
    return {"reused": False}


def average_seed_observations(observations, score_names):
    """Average each FM's score/MCC over matched seeds before ranking, as in the main study."""
    expected = {int(row.get("seed", 0)) for row in observations}
    grouped = defaultdict(list)
    for row in observations:
        key = tuple(row[k] for k in ("head", "cohort", "target", "validation", "model"))
        grouped[key].append(row)
    averaged = []
    for key, members in grouped.items():
        seeds = [int(r.get("seed", 0)) for r in members]
        if len(seeds) != len(set(seeds)) or set(seeds) != expected:
            raise ValueError("Missing or duplicate seed in a matched head/FM panel")
        scores = {}
        for metric in score_names:
            values = [r["scores"].get(metric) for r in members]
            scores[metric] = None if any(v is None for v in values) else float(np.mean(values))
        averaged.append(
            {
                **dict(zip(("head", "cohort", "target", "validation", "model"), key, strict=True)),
                "scores": scores,
                "seeds": len(expected),
                "target_mcc": float(np.mean([r["target_mcc"] for r in members])),
            }
        )
    return averaged


def summarize(observations, models, score_names=None):
    """Matched seeds, then ranking within head; equal target, task and head weights."""
    score_names = SCORES if score_names is None else score_names
    averaged = average_seed_observations(observations, score_names)
    panels = defaultdict(dict)
    for row in averaged:
        panels[(row["head"], row["cohort"], row["target"], row["validation"])][row["model"]] = row
    per_panel = []
    for (head, cohort, target, validation), panel in sorted(panels.items()):
        if set(panel) != set(models):
            raise ValueError("Incomplete FM panel")
        for metric in score_names:
            context = {
                "head": head,
                "cohort": cohort,
                "target": target,
                "validation": validation,
                "metric": metric,
                "seeds": panel[models[0]]["seeds"],
            }
            scores = [panel[m]["scores"][metric] for m in models]
            if any(v is None for v in scores):
                per_panel.append(
                    {
                        **context,
                        "available": False,
                        "missing_models": ",".join(
                            m for m, v in zip(models, scores, strict=True) if v is None
                        ),
                    }
                )
                continue
            stats = selection_statistics(scores, [panel[m]["target_mcc"] for m in models])
            chosen = stats.pop("chosen")
            per_panel.append(
                {
                    **context,
                    "available": True,
                    **stats,
                    "selected_models": ",".join(models[i] for i in chosen),
                }
            )
    by_dataset, overall = [], []
    cohorts = sorted({r["cohort"] for r in averaged})
    keys = ("spearman", "top1", "regret", "selected_mcc", "oracle_mcc")
    for head in HEADS:
        for metric in score_names:
            for cohort in cohorts:
                rows = [
                    r
                    for r in per_panel
                    if r["head"] == head and r["metric"] == metric and r["cohort"] == cohort
                ]
                valid = [r for r in rows if r["available"]]
                by_dataset.append(
                    {
                        "head": head,
                        "cohort": cohort,
                        "metric": metric,
                        "settings": len(rows),
                        "available_settings": len(valid),
                        "coverage": len(valid) / len(rows) if rows else 0,
                        **aggregate_settings(valid),
                    }
                )
            rows = [r for r in by_dataset if r["head"] == head and r["metric"] == metric]
            # Do not present a subset of tasks as the full benchmark.
            values = {
                key: float(np.mean([r[key] for r in rows]))
                if rows and all(r[key] is not None for r in rows)
                else None
                for key in keys
            }
            total, valid = (
                sum(r["settings"] for r in rows),
                sum(r["available_settings"] for r in rows),
            )
            overall.append(
                {
                    "head": head,
                    "metric": metric,
                    **values,
                    "settings": total,
                    "available_settings": valid,
                    "coverage": valid / total if total else 0,
                }
            )
    for metric in score_names:
        rows = [r for r in overall if r["metric"] == metric]
        values = {
            key: float(np.mean([r[key] for r in rows]))
            if all(r[key] is not None for r in rows)
            else None
            for key in keys
        }
        total, valid = sum(r["settings"] for r in rows), sum(r["available_settings"] for r in rows)
        overall.append(
            {
                "head": "combined",
                "metric": metric,
                **values,
                "settings": total,
                "available_settings": valid,
                "coverage": valid / total if total else 0,
            }
        )
        for cohort in cohorts:
            members = [
                r
                for r in by_dataset
                if r["metric"] == metric and r["cohort"] == cohort and r["head"] in HEADS
            ]
            values = {
                key: float(np.mean([r[key] for r in members]))
                if all(r[key] is not None for r in members)
                else None
                for key in keys
            }
            total = sum(r["settings"] for r in members)
            valid = sum(r["available_settings"] for r in members)
            by_dataset.append(
                {
                    "head": "combined",
                    "cohort": cohort,
                    "metric": metric,
                    **values,
                    "settings": total,
                    "available_settings": valid,
                    "coverage": valid / total if total else 0,
                }
            )
    return per_panel, by_dataset, overall


def evaluate(
    parent,
    selection,
    prepared,
    episodes,
    parent_seal,
    score_seal,
    output,
    identity,
    score_names=None,
):
    """Only called after the full nonlinear prediction manifest is written."""
    score_names = SCORES if score_names is None else score_names
    sealed = read_json(output / "predictions_manifest.json")
    if not sealed["complete"] or sealed["identity"] != identity:
        raise ValueError("Cannot reveal labels before all predictions are sealed")
    requires_head_scores = read_json(output / "run.json")["config"].get("all_metrics", False)
    observations = []
    for episode in episodes:
        name, plan = episode["cohort"], episode["plan"]
        cohort = Cohort(parent, name, prepared)
        split = cohort.split(plan)
        truth = {key: cohort.label_values(split[key])[split[key]] for key in PARTITIONS}
        for model in score_seal["models"]:
            scored = verified_json(
                selection, f"scores/{name}/{plan['key']}/{model}.json", score_seal["files"]
            )["result"]["scores"]
            frozen_scores = {
                key: (0.0 if key == "random" else scored[key])
                for key in score_names
                if key != "validation_mcc"
            }
            linear_folder = parent / "predictions" / name / plan["key"] / model
            linear_result = verified_json(
                parent,
                str((linear_folder / "results.json").relative_to(parent)),
                parent_seal["files"],
            )
            for head in HEADS:
                row = {
                    "head": head,
                    "cohort": name,
                    "target": plan["target"],
                    "validation": plan["validation"],
                    "seed": plan["seed"],
                    "model": model,
                }
                if head == "linear":
                    path = linear_folder / "target_predictions.npz"
                    if file_hash(path) != parent_seal["files"][str(path.relative_to(parent))]:
                        raise ValueError("Frozen linear predictions changed")
                    with np.load(path, allow_pickle=False) as saved:
                        if not np.array_equal(saved["indices"], split["target_test"]):
                            raise ValueError("Linear target rows changed")
                        row["target_mcc"] = float(
                            matthews_corrcoef(truth["target_test"], saved["prediction"])
                        )
                    row["validation_mcc"] = linear_result["validation_mcc"]
                else:
                    relative = f"predictions/{name}/{plan['key']}/{model}/{head}"
                    for filename in ("checkpoint.json", "fit.json", "predictions.npz"):
                        path = output / relative / filename
                        if file_hash(path) != sealed["files"][str(path.relative_to(output))]:
                            raise ValueError("Nonlinear prediction changed after sealing")
                    with np.load(
                        output / relative / "predictions.npz", allow_pickle=False
                    ) as saved:
                        for key in PARTITIONS:
                            if not np.array_equal(saved[key + "_indices"], split[key]):
                                raise ValueError("Nonlinear prediction rows changed")
                            endpoint = {
                                "target_test": "target_mcc",
                                "validation_outcome": "validation_mcc",
                                "id_test": "source_mcc",
                                "reference": "source_reference_mcc",
                            }[key]
                            row[endpoint] = float(
                                matthews_corrcoef(truth[key], saved[key + "_prediction"])
                            )
                    fit = read_json(output / relative / "fit.json")
                    row["final_convergence_warning"] = bool(fit["final_convergence_warnings"])
                row["scores"] = {**frozen_scores, "validation_mcc": row["validation_mcc"]}
                selector_path = output / relative / "selectors.json" if head != "linear" else None
                if selector_path is not None and (
                    requires_head_scores
                    or selector_path.exists()
                    or str(selector_path.relative_to(output)) in sealed["files"]
                ):
                    selector_relative = str(selector_path.relative_to(output))
                    if file_hash(selector_path) != sealed["files"][selector_relative]:
                        raise ValueError("Head selectors changed after sealing")
                    selectors = read_json(selector_path)
                    row["scores"].update(selectors["scores"])
                    row["unavailable_selectors"] = "; ".join(
                        f"{k}: {v}" for k, v in sorted(selectors["unavailable"].items())
                    )
                observations.append(row)
    return write_evaluation(output, observations, score_seal["models"], len(episodes), score_names)


def write_evaluation(output, observations, models, episode_count, score_names=None):
    """Write one unified report for the fitted heads and permitted saved selectors."""
    score_names = SCORES if score_names is None else score_names
    panels, by_dataset, overall = summarize(observations, models, score_names)
    write_csv(
        output / "evaluation/model_outcomes.csv",
        [{**{k: v for k, v in r.items() if k != "scores"}, **r["scores"]} for r in observations],
    )
    write_csv(output / "evaluation/selection_by_setting.csv", panels)
    write_csv(output / "evaluation/report_by_dataset.csv", by_dataset)
    write_csv(output / "evaluation/report.csv", overall)
    lines = [
        "# Nonlinear-head comparison",
        "",
        f"{episode_count} centre-pair/seed realizations, {len(models)} models, "
        f"{len({r.get('seed', 0) for r in observations})} split seed(s). "
        "Same source rows and grouped CV folds as the frozen linear probe.",
        "",
        "| Classifier | Selector | Rank correlation | Best selected | MCC regret | Coverage |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in overall:
        rho = "N/A" if row["spearman"] is None else f"{row['spearman']:.3f}"
        top1 = "N/A" if row["top1"] is None else f"{100 * row['top1']:.1f}%"
        regret = "N/A" if row["regret"] is None else f"{row['regret']:.4f}"
        lines.append(
            f"| {row['head']} | {score_names[row['metric']]} | {rho} | "
            f"{top1} | {regret} | {100 * row['coverage']:.1f}% |"
        )
    lines += [
        "",
        "Embedding-based scores are reused unchanged "
        "for every classifier. Prediction-based selectors are measured separately for each head.",
        "",
        "Scores and target MCC are averaged across the matched seeds for each FM before "
        "ranking. Summaries give equal weight to target centres, tasks, then classifier "
        "families (combined rows). Missing estimators are explicit, with complete-FM-panel "
        "coverage; a failed seed is never silently dropped.",
        "",
        "Source-only grouped CV selects RBF C or MLP alpha; no validation/target labels "
        "enter fitting. Standardization is refit inside each source CV fold. RBF uses "
        "gamma=scale. MLP has one 64-unit ReLU layer, class-balanced loss and no random "
        "patch-level validation split. All fitting uses the original full source train.",
        "",
        "Seed and centre-pair coverage are given above. "
        "No inference from patches as independent replicates. "
        "Related TCGA tasks are not independent cohorts. Small validation patient counts "
        "remain a limitation; convergence warnings are retained in fit.json.",
        "",
        "## Slide-level scope",
        "",
        "The head factory accepts fixed vectors, so mean-pooled or frozen slide-FM "
        "embeddings can use the same heads. The present data and scores remain patch-level. "
        "Slide-level experiments require slide labels, patient-disjoint centre splits "
        "and SBBM computed on slide vectors. Mixed patch labels must never be majority-"
        "voted into invented slide diagnoses. A trainable MIL aggregator must be fitted "
        "inside each development fold; these fixed-vector experiments do not test MIL.",
    ]
    if "within_mean" in score_names:
        lines += [
            "",
            "## SBBM-mean evaluation",
            "",
            "SBBM-mean reuses the independently recorded aggregation-ablation scores "
            "for exactly the same model, centre pair and seed. The shared-minimum "
            "score must recover the original pilot SBBM within 1e-11 for every row. "
            "Adding this aggregation requires no extra head fit; "
            "no target data enter score construction, and "
            "the scores are identical across heads.",
        ]
    metadata = read_json(output / "run.json")["config"]
    if metadata.get("all_metrics"):
        lines += [
            "",
            "All selectors use development data only (setting A). Source-temperature "
            "confidence uses source-reference labels; validation-temperature fits V geometry "
            "and measures V outcome. LEEP uses V geometry as in the parent benchmark. "
            "SVM probabilities are softmax-normalized OvR decision scores, with the stated "
            "temperature variants; MLP uses its actual pre-output activations. "
            "These are head-level "
            "adaptations of the estimators, not pretrained-classifier reproductions. "
            "Bootstrap and joint classifiers use the corresponding head family and its "
            "source-selected parameters. Unidentified ALine fits and nonconverged auxiliary "
            "fits are reported unavailable.",
        ]
    selector_config = read_json(Path(metadata["selection_run"]) / "run.json")["config"]
    balanced = selector_config.get("balancing", {}).get("mode") == "class_centre"
    lines += [
        "",
        "Sampling: " + ("class/centre-balanced." if balanced else "original."),
        f"Selection run: `{metadata['selection_run']}`.",
    ]
    (output / "evaluation/report.md").write_text("\n".join(lines) + "\n")
    return overall


def load_mean_scores(config, aggregation_run):
    """Validate original or balanced aggregation scores without fitting or opening outcomes."""
    aggregation_run = Path(aggregation_run).resolve()
    mean_seal = read_json(aggregation_run / "scores_manifest.json")
    inputs = mean_seal["inputs"]
    if (
        mean_seal["target_inputs_used_for_scores"] is not False
        or inputs["scores_manifest_sha256"] != config["scores_sha256"]
        or Path(inputs["run"]).resolve() != Path(config["selection_run"]).resolve()
        or (
            "parent_prepared_sha256" in inputs
            and inputs["parent_prepared_sha256"] != config["prepared_sha256"]
        )
    ):
        raise ValueError("SBBM-mean scores do not match the nonlinear run")
    if set(mean_seal["models"]) != set(config["models"]):
        raise ValueError("SBBM-mean models differ from the nonlinear run")
    score_path = aggregation_run / "scores.csv"
    if file_hash(score_path) != mean_seal["files"]["scores.csv"]:
        raise ValueError("SBBM aggregation scores changed")
    import csv

    keys = ("cohort", "target", "validation", "seed", "model")

    def key(row):
        return tuple(str(row[k]) for k in keys)

    with score_path.open(newline="") as stream:
        derived = list(csv.DictReader(stream))
    lookup = {key(row): row for row in derived}
    if len(lookup) != len(derived):
        raise ValueError("Duplicate SBBM aggregation score")
    expected = {
        (e["cohort"], e["plan"]["target"], e["plan"]["validation"], str(e["plan"]["seed"]), model)
        for e in config["episodes"]
        for model in config["models"]
    }
    if not expected <= lookup.keys():
        raise ValueError("Missing mean scores for requested model/centre pairs")
    for k in expected:
        if not np.isfinite([float(lookup[k][s]) for s in ("within_mean", "shared_min")]).all():
            raise ValueError("Non-finite SBBM aggregation score")
    return lookup


def evaluate_saved_with_mean(output, aggregation_run, refresh_ri_from=None):
    """Join verified development-only mean scores to already evaluated heads."""
    import csv

    output, aggregation_run = Path(output).resolve(), Path(aggregation_run).resolve()
    run = read_json(output / "run.json")
    config = run["config"]
    evaluation = read_json(output / "evaluation/manifest.json")
    if (
        evaluation["identity"] != run["identity"]
        or file_hash(output / "predictions_manifest.json")
        != evaluation["prediction_manifest_sha256"]
    ):
        raise ValueError("Saved nonlinear prediction binding changed")
    for relative, checksum in evaluation["files"].items():
        if file_hash(output / relative) != checksum:
            raise ValueError(f"Saved nonlinear evaluation changed: {relative}")
    lookup = load_mean_scores(config, aggregation_run)
    score_path = aggregation_run / "scores.csv"
    keys = ("cohort", "target", "validation", "seed", "model")

    def key(row):
        return tuple(str(row[k]) for k in keys)

    base_names = config.get("report_scores", SCORES)
    names = {"within_mean": "SBBM-mean", **base_names}
    names["biological_boundary_margin"] = "SBBM-min"
    ri_lookup = {}
    if refresh_ri_from is not None:
        refresh_ri_from = Path(refresh_ri_from).resolve()
        corrected = read_json(refresh_ri_from / "scores_manifest.json")
        original = read_json(Path(config["selection_run"]) / "scores_manifest.json")
        if (
            not corrected["complete"]
            or corrected["target_labels_used_for_selection"]
            or corrected["binding"] != original["binding"]
            or corrected["models"] != original["models"]
            or corrected["episodes"] != original["episodes"]
        ):
            raise ValueError("Corrected RI belongs to different inputs or episodes")
        for episode in corrected["episodes"]:
            plan = episode["plan"]
            for model in corrected["models"]:
                relative = f"scores/{episode['cohort']}/{plan['key']}/{model}.json"
                item = verified_json(refresh_ri_from, relative, corrected["files"])
                context = {
                    "cohort": episode["cohort"],
                    "target": plan["target"],
                    "validation": plan["validation"],
                    "seed": plan["seed"],
                    "model": model,
                }
                ri_lookup[key(context)] = item["result"]["scores"]["pathorob_ri"]
    with (output / "evaluation/model_outcomes.csv").open(newline="") as stream:
        saved_rows = list(csv.DictReader(stream))
    observations = []
    for row in saved_rows:
        if ri_lookup and row["cohort"] != "camelyon":
            previous_ri = float(row["pathorob_ri"]) if row["pathorob_ri"] else None
            if ri_lookup[key(row)] != previous_ri:
                raise ValueError("Camelyon correction changed another cohort's RI")
        margins = lookup[key(row)]
        if not np.isclose(
            float(margins["shared_min"]),
            float(row["biological_boundary_margin"]),
            rtol=0,
            atol=1e-11,
        ):
            raise ValueError("Mean/minimum geometry differs from the saved pilot")
        observations.append(
            {
                **{k: v for k, v in row.items() if k not in names},
                "target_mcc": float(row["target_mcc"]),
                "scores": {
                    **{k: float(row[k]) if row[k] != "" else None for k in base_names},
                    "within_mean": float(margins["within_mean"]),
                    **({"pathorob_ri": ri_lookup[key(row)]} if ri_lookup else {}),
                },
            }
        )
    _, _, summary = summarize(observations, config["models"], names)
    indexed = {(r["head"], r["metric"]): r for r in summary}
    with (output / "evaluation/report.csv").open(newline="") as stream:
        for previous in csv.DictReader(stream):
            if ri_lookup and previous["metric"] == "pathorob_ri":
                continue
            current = indexed[previous["head"], previous["metric"]]
            if any(
                (
                    current[k] is not None
                    if previous[k] == ""
                    else current[k] is None
                    or not np.isclose(float(previous[k]), current[k], rtol=0, atol=1e-12)
                )
                for k in ("spearman", "top1", "regret", "selected_mcc", "oracle_mcc")
            ):
                raise ValueError("Adding the mean changed a previous pilot result")
    write_evaluation(output, observations, config["models"], len(config["episodes"]), names)
    if ri_lookup:
        with (output / "evaluation/report.md").open("a") as stream:
            stream.write(
                f"\nRI corrected using all eligible CAMELYON development-centre pairs: "
                f"`{refresh_ri_from}`. Other scores and classifier outcomes unchanged.\n"
            )
    write_json(
        output / "evaluation/manifest.json",
        {
            **evaluation,
            **(
                {
                    "corrected_ri": {
                        "run": str(refresh_ri_from),
                        "manifest_sha256": file_hash(refresh_ri_from / "scores_manifest.json"),
                        "target_inputs_used_for_scores": False,
                    }
                }
                if ri_lookup
                else {}
            ),
            "derived_scores": {
                "run": str(aggregation_run),
                "manifest_sha256": file_hash(aggregation_run / "scores_manifest.json"),
                "scores_sha256": file_hash(score_path),
                "target_inputs_used_for_scores": False,
            },
            "reporting_code_sha256": file_hash(__file__),
            "files": {
                str(p.relative_to(output)): file_hash(p)
                for p in sorted((output / "evaluation").iterdir())
                if p.is_file() and p.name != "manifest.json"
            },
        },
    )
    LOG.info(
        "Updated saved-head report with SBBM-mean; no classifiers fitted: %s",
        output / "evaluation/report.md",
    )
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection-run", default="outputs/model_selection/patch_model_selection-54856645fc41"
    )
    parser.add_argument("--output", default="outputs/probe_head_comparison")
    parser.add_argument("--cohorts", nargs="+", default=list(DEFAULT_COHORTS))
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="One split seed (default: 0)")
    seeds.add_argument("--seeds", nargs="+", type=int, help="Matched split seeds, e.g. 0 1 2 3 4")
    parser.add_argument(
        "--panels-per-cohort",
        type=int,
        default=2,
        help="Outcome-blind pilot panels per task; 0 = all saved pairs",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument(
        "--all-geometry",
        action="store_true",
        help="Report the other saved development-only geometry selectors",
    )
    parser.add_argument(
        "--all-metrics",
        action="store_true",
        help="All saved setting-A selectors, with head-specific prediction metrics",
    )
    parser.add_argument(
        "--reuse-run",
        type=Path,
        help="Import compatible completed heads; recover probabilities without repeating CV",
    )
    parser.add_argument(
        "--summarize-saved", type=Path, help="Add SBBM-mean to an existing head run without fitting"
    )
    parser.add_argument(
        "--aggregation-run",
        type=Path,
        help="Saved aggregation run; automatically add SBBM-mean after fitting",
    )
    parser.add_argument(
        "--refresh-ri-from",
        type=Path,
        help="With --summarize-saved, refresh only RI from a corrected sealed selection run",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.summarize_saved:
        if args.plan:
            parser.error("--plan cannot be combined with --summarize-saved")
        with stage_lock(args.summarize_saved.resolve(), "saved-head mean evaluation"):
            return evaluate_saved_with_mean(
                args.summarize_saved,
                args.aggregation_run
                or Path("outputs/model_selection_ablation/shared_boundary/original"),
                args.refresh_ri_from,
            )
    if args.refresh_ri_from:
        parser.error("--refresh-ri-from requires --summarize-saved")
    if min(args.workers, args.threads_per_worker) < 1 or args.panels_per_cohort < 0:
        raise ValueError("Invalid CPU/panel limits")
    selected_seeds = (
        args.seeds if args.seeds is not None else [args.seed if args.seed is not None else 0]
    )
    if len(set(selected_seeds)) != len(selected_seeds):
        raise ValueError("Select distinct seeds")
    selected_seeds = sorted(selected_seeds)
    if args.reuse_run and not args.all_metrics:
        parser.error("--reuse-run requires --all-metrics")
    selection = Path(args.selection_run).resolve()
    selection_run = read_json(selection / "run.json")
    score_seal = read_json(selection / "scores_manifest.json")
    parent = Path(selection_run["config"]["input_run"])
    prepared = read_json(parent / "prepared.json")
    parent_seal = read_json(parent / "predictions_manifest.json")
    if not score_seal["complete"] or score_seal["target_labels_used_for_selection"]:
        raise ValueError("Need a complete label-isolated selector run")
    if not parent_seal["complete"] or parent_seal["test_labels_used_for_predictions"]:
        raise ValueError("Need complete label-isolated parent predictions")
    if (
        score_seal["binding"]["parent_identity"] != parent_seal["identity"]
        or prepared["identity"] != parent_seal["identity"]
    ):
        raise ValueError("Parent identities disagree")
    if score_seal["binding"]["parent_predictions_sha256"] != file_hash(
        parent / "predictions_manifest.json"
    ) or parent_seal["prepared_sha256"] != file_hash(parent / "prepared.json"):
        raise ValueError("Parent binding changed")
    if not args.cohorts or len(set(args.cohorts)) != len(args.cohorts):
        raise ValueError("Select distinct cohorts")
    permitted = {(e["cohort"], e["plan"]["key"]) for e in score_seal["episodes"]}
    episodes = []
    for name in args.cohorts:
        for seed in selected_seeds:
            for plan in choose_plans(prepared["cohorts"][name], seed, args.panels_per_cohort):
                if (name, plan["key"]) not in permitted:
                    raise ValueError("Selected plan has no frozen selector scores")
                episodes.append({"cohort": name, "plan": plan})
    report_scores = {**SCORES, **(GEOMETRY_SCORES if args.all_geometry else {})}
    metric_settings = selection_run["config"]["metrics"]
    if args.all_metrics:
        catalog = metric_library.correction_metric_catalog(metric_settings)
        report_scores = {
            name: metric_library.display_metadata(name, entry, metric_settings)[0]
            for name, entry in catalog.items()
        }
        if not set(report_scores) <= set(score_seal["metrics"]):
            raise ValueError("The parent run lacks requested saved selectors")
        report_scores["random"] = "Random FM selection"
    config = {
        "selection_run": str(selection),
        "source": str(parent),
        "settings": SETTINGS,
        "episodes": episodes,
        "models": score_seal["models"],
        "unit": "patch",
        "versions": environment_versions(),
        "code_sha256": file_hash(__file__),
        "scores_sha256": file_hash(selection / "scores_manifest.json"),
        "parent_predictions_sha256": file_hash(parent / "predictions_manifest.json"),
        "prepared_sha256": file_hash(parent / "prepared.json"),
        "report_scores": report_scores,
    }
    reuse = None
    if args.all_metrics:
        config.update(
            {
                "all_metrics": True,
                "metric_settings": metric_settings,
                "metric_code_sha256": file_hash(metric_library.__file__),
            }
        )
    if args.reuse_run:
        reuse = validate_reuse_run(args.reuse_run, config)
        config["reuse"] = reuse
    if args.aggregation_run:
        load_mean_scores(config, args.aggregation_run)
    identity = digest(config)
    output = Path(args.output).resolve() / f"heads-{identity[:12]}"
    LOG.info(
        "%d centre-pair/seed realizations, %d FMs, %d nonlinear heads; output %s",
        len(episodes),
        len(score_seal["models"]),
        len(episodes) * len(score_seal["models"]) * 2,
        output,
    )
    if args.all_metrics:
        old_episodes = sum(e in reuse["episodes"] for e in episodes) if reuse else 0
        LOG.info(
            "%d seeds; %d selectors (+ mean if requested); %d new CV searches, "
            "%d imported heads may need selected-fit recovery; %d CPU workers x %d threads",
            len(selected_seeds),
            len(report_scores),
            (len(episodes) - old_episodes) * len(score_seal["models"]) * 2,
            old_episodes * len(score_seal["models"]) * 2,
            args.workers,
            args.threads_per_worker,
        )
    if args.plan:
        return output
    with stage_lock(output, "nonlinear-head comparison"):
        write_json(output / "run.json", {"identity": identity, "config": config})
        # Verify feature bytes and every selected split before fitting any classifier.
        for name in args.cohorts:
            relatives = [f"prepared/{name}/rows.csv"]
            relatives.extend(f"prepared/{name}/{model}.npy" for model in score_seal["models"])
            relatives.extend(
                relative
                for relative in prepared["files"]
                if relative.startswith(f"prepared/{name}/labels/")
            )
            relatives.extend(
                f"prepared/{name}/splits/{e['plan']['key']}.npz"
                for e in episodes
                if e["cohort"] == name
            )
            for relative in relatives:
                if file_hash(parent / relative) != prepared["files"][relative]:
                    raise ValueError(f"Prepared input changed: {relative}")
        jobs = [(e, m, h) for e in episodes for m in score_seal["models"] for h in HEADS[1:]]
        if args.all_metrics:
            fixed = metric_library.correction_geometry_metrics(metric_settings)
            names = sorted(set(report_scores) - fixed - {"random"})
            Parallel(n_jobs=args.workers, backend="loky", verbose=10)(
                delayed(extended_job)(
                    parent,
                    prepared,
                    e,
                    m,
                    h,
                    output,
                    identity,
                    SETTINGS,
                    args.threads_per_worker,
                    metric_settings,
                    names,
                    reuse,
                )
                for e, m, h in jobs
            )
        else:
            Parallel(n_jobs=args.workers, backend="loky", verbose=10)(
                delayed(predict_job)(
                    parent, prepared, e, m, h, output, identity, SETTINGS, args.threads_per_worker
                )
                for e, m, h in jobs
            )
        files = {
            str(p.relative_to(output)): file_hash(p)
            for p in sorted((output / "predictions").rglob("*"))
            if p.is_file() and ".partial" not in p.name
        }
        write_json(
            output / "predictions_manifest.json",
            {
                "identity": identity,
                "complete": True,
                "files": files,
                "target_labels_used_for_fitting": False,
                "validation_labels_used_for_fitting": False,
            },
        )
        evaluate(
            parent,
            selection,
            prepared,
            episodes,
            parent_seal,
            score_seal,
            output,
            identity,
            config["report_scores"],
        )
        write_json(
            output / "evaluation/manifest.json",
            {
                "identity": identity,
                "prediction_manifest_sha256": file_hash(output / "predictions_manifest.json"),
                "files": {
                    str(p.relative_to(output)): file_hash(p)
                    for p in sorted((output / "evaluation").iterdir())
                    if p.is_file() and p.name != "manifest.json"
                },
            },
        )
        if args.aggregation_run:
            evaluate_saved_with_mean(output, args.aggregation_run)
    LOG.info("Finished: %s", output / "evaluation/report.md")
    return output


if __name__ == "__main__":
    main()
