"""All metric formulas, variants, calibration, and information budgets.

Higher selection scores prefer an encoder; target truth is never a score input.
The drop-study formulas used by experiments.benchmark_metrics (legacy_score_metrics) live here too.
"""

import logging
import re
import time
import warnings
from itertools import combinations

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import linprog, minimize, minimize_scalar
from scipy.sparse import coo_matrix
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, ndtr, ndtri, softmax
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, silhouette_samples
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.metric_prediction.artifacts import digest
from experiments.metric_prediction.probes import mcc, pipeline
from experiments.metric_prediction.splits import sample_groups


def mcc_from_confusion(matrix):
    matrix = np.asarray(matrix, dtype=float)
    count = matrix.sum()
    if count <= 0:
        return None
    truth = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    denominator = (count**2 - predicted @ predicted) * (count**2 - truth @ truth)
    if denominator <= 0:
        return 0.0
    return float((np.trace(matrix) * count - predicted @ truth) / np.sqrt(denominator))


# Shared distances and historical drop-study formulas

METRIC_NAMES = (
    "mmd",
    "frechet",
    "sliced_wasserstein",
    "proxy_a_distance",
    "confidence_decrease",
    "entropy_increase",
    "probability_shift",
    "source_fisher_risk",
    "sdr_risk",
    "pathorob_ri_risk",
    "croma_median_risk",
    "croma_tail_risk",
    "source_mcc_risk",
)


def unit(features):
    values = np.asarray(features, dtype=np.float32)
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norm <= 0) or not np.isfinite(values).all():
        raise ValueError("Distances require finite, nonzero feature vectors")
    return values / norm


def source_pca(features, train, reference, target, settings, seed):
    rng = np.random.default_rng(seed)
    fit_rows = rng.choice(train, size=min(8192, len(train)), replace=False)
    fit_values = unit(features[fit_rows])
    components = min(settings["pca_components"], fit_values.shape[1], len(fit_values) - 1)
    if components < 1:
        raise ValueError("Not enough source training samples for PCA")
    pca = PCA(n_components=components, svd_solver="randomized", random_state=seed).fit(fit_values)
    return (pca.transform(unit(features[reference])), pca.transform(unit(features[target])), pca)


def mmd(x, y, epsilon):
    xx, yy, xy = (
        cdist(x, x, "sqeuclidean"),
        cdist(y, y, "sqeuclidean"),
        cdist(x, y, "sqeuclidean"),
    )
    positive = xx[np.triu_indices(len(x), 1)]
    positive = positive[positive > epsilon]
    bandwidth_squared = float(np.median(positive)) if len(positive) else epsilon
    scores = []
    for multiplier in (0.5, 1.0, 2.0):
        denominator = 2 * max(bandwidth_squared * multiplier**2, epsilon)
        scores.append(
            np.exp(-xx / denominator).mean()
            + np.exp(-yy / denominator).mean()
            - 2 * np.exp(-xy / denominator).mean()
        )
    return (max(0.0, float(np.mean(scores))), bandwidth_squared)


def psd_sqrt(matrix):
    values, vectors = eigh((matrix + matrix.T) / 2)
    return vectors * np.sqrt(np.maximum(values, 0)) @ vectors.T


def frechet(x, y):
    a = LedoitWolf().fit(x).covariance_
    b = LedoitWolf().fit(y).covariance_
    root = psd_sqrt(a)
    value = np.square(x.mean(axis=0) - y.mean(axis=0)).sum()
    value += np.trace(a) + np.trace(b) - 2 * np.trace(psd_sqrt(root @ b @ root))
    return max(0.0, float(value))


def sliced_wasserstein(x, y, projections, seed):
    if len(x) != len(y):
        raise ValueError("Use matched sample counts for sliced Wasserstein")
    directions = np.random.default_rng(seed).normal(size=(x.shape[1], projections))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    xp = np.sort(x @ directions, axis=0)
    yp = np.sort(y @ directions, axis=0)
    return float(np.abs(xp - yp).mean())


def domain_distance(x, y, gx, gy, seed):
    values = np.concatenate([x, y])
    labels = np.concatenate([np.zeros(len(x), dtype=int), np.ones(len(y), dtype=int)])
    groups = np.concatenate([gx, gy])
    predicted = np.full(len(labels), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    for train, test in splitter.split(values, labels, groups):
        if len(np.unique(labels[train])) != 2 or len(np.unique(labels[test])) != 2:
            return None
        classifier = make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        ).fit(values[train], labels[train])
        predicted[test] = classifier.predict(values[test])
    bacc = balanced_accuracy_score(labels, predicted)
    return max(0.0, float(4 * bacc - 2))


def fisher(values, labels, classes, epsilon):
    if np.any(labels < 0) or set(labels) != set(range(classes)):
        raise ValueError("Source Fisher reference must contain every labeled class")
    means = np.asarray([values[labels == c].mean(axis=0) for c in range(classes)])
    centre = means.mean(axis=0)
    between = np.square(means - centre).sum(axis=1).mean()
    within = np.mean(
        [np.square(values[labels == c] - means[c]).sum(axis=1).mean() for c in range(classes)]
    )
    return float(between / (within + epsilon))


def robustness(features, labels, centres, groups, anchors, k, m, epsilon):
    """Exact typed-neighbour distances on a fixed, sampled labeled reference.

    L2/cosine geometry, same-physical-group exclusion, pooled RI, and per-anchor
    CRoMa. Fixed k and sampled anchors are explicit estimator choices. Never
    silently report full-cohort CRoMa if a sampled anchor lacks typed neighbours.
    """
    values = unit(features)
    so_total = os_total = informative = 0
    croma_values = []
    ri_valid = True
    for start in range(0, len(anchors), 64):
        selected = anchors[start : start + 64]
        distances = np.maximum(0, 1 - values[selected] @ values.T)
        for row, index in enumerate(selected):
            distance = distances[row]
            eligible = groups != groups[index]
            same_biology = labels == labels[index]
            same_centre = centres == centres[index]
            so = eligible & same_biology & ~same_centre
            os = eligible & ~same_biology & same_centre
            valid = np.flatnonzero(eligible)
            if len(valid) < k:
                ri_valid = False
            elif len(valid):
                nearest = valid[np.argsort(distance[valid], kind="stable")[:k]]
                n_so, n_os = (int(so[nearest].sum()), int(os[nearest].sum()))
                so_total += n_so
                os_total += n_os
                informative += int(n_so + n_os > 0)
            if so.sum() >= m and os.sum() >= m:
                so_mean = np.partition(distance[so], m - 1)[:m].mean()
                os_mean = np.partition(distance[os], m - 1)[:m].mean()
                if so_mean + os_mean > epsilon:
                    croma_values.append(float((os_mean - so_mean) / (os_mean + so_mean)))
    ri = so_total / (so_total + os_total) if ri_valid and so_total + os_total else None
    complete_croma = len(croma_values) == len(anchors) and len(anchors) > 0
    croma_values = np.sort(croma_values)
    median = float(np.median(croma_values)) if complete_croma else None
    tail = (
        float(croma_values[: max(1, int(np.ceil(0.1 * len(anchors))))].mean())
        if complete_croma
        else None
    )
    return (
        {
            "pathorob_ri_risk": None if ri is None else 1 - ri,
            "croma_median_risk": None if median is None else -median,
            "croma_tail_risk": None if tail is None else -tail,
        },
        {
            "ri": ri,
            "ri_k": k,
            "ri_support": informative / len(anchors),
            "croma_m": m,
            "croma_support": len(croma_values) / len(anchors),
            "croma_median": median,
            "croma_worst_decile_mean": tail,
            "anchors": len(anchors),
            "reference_rows": len(features),
        },
    )


def legacy_score_metrics(
    features,
    labels,
    centres,
    groups,
    train,
    reference,
    geometry,
    target,
    probe,
    classes,
    settings,
    seed,
):
    """The target argument is indices only; target label values must be -1.

    Development validation labels are kept separate from the target labels mask
    by the caller, even when target indices refer to labeled validation outcomes.
    """
    if np.any(labels[target] >= 0):
        raise PermissionError("Target biological labels must be masked before metric calculation")
    start = time.monotonic()
    count = min(settings["max_samples"], len(reference), len(target))
    if count < 4:
        raise ValueError("Too few reference/target patches for distribution metrics")
    r = sample_groups(reference, groups, count, seed)
    t = sample_groups(target, groups, count, seed + 1)
    x, y, pca = source_pca(features, train, r, t, settings, seed)
    scores = {}
    scores["mmd"], bandwidth = mmd(x, y, settings["epsilon"])
    scores["frechet"] = frechet(x, y)
    scores["sliced_wasserstein"] = sliced_wasserstein(x, y, settings["projections"], seed)
    scores["proxy_a_distance"] = domain_distance(x, y, groups[r], groups[t], seed)
    full_reference = pca.transform(unit(features[reference]))
    j = fisher(full_reference, labels[reference], classes, settings["epsilon"])
    scores["source_fisher_risk"] = -j
    scores["sdr_risk"] = scores["mmd"] / (j + settings["epsilon"])
    reference_prediction, reference_prob = probe.predict(features[reference])
    target_prediction, target_prob = probe.predict(features[target])
    scores["confidence_decrease"] = float(
        reference_prob.max(axis=1).mean() - target_prob.max(axis=1).mean()
    )
    entropy_r = -(reference_prob * np.log(np.maximum(reference_prob, 1e-15))).sum(axis=1)
    entropy_t = -(target_prob * np.log(np.maximum(target_prob, 1e-15))).sum(axis=1)
    scores["entropy_increase"] = float(entropy_t.mean() - entropy_r.mean())
    r_positions = np.searchsorted(reference, r)
    t_positions = np.searchsorted(target, t)
    scores["probability_shift"] = sliced_wasserstein(
        reference_prob[r_positions], target_prob[t_positions], settings["projections"], seed
    )
    reference_mcc = mcc(labels[reference], reference_prediction)
    scores["source_mcc_risk"] = 1 - reference_mcc
    a = sample_groups(reference, groups, settings["robustness_samples_per_domain"], seed + 2)
    b = sample_groups(geometry, groups, settings["robustness_samples_per_domain"], seed + 3)
    joined = np.concatenate([a, b])
    if np.any(labels[joined] < 0):
        raise PermissionError("RI/CRoMa require labeled source/other-centre reference data")
    anchors = sample_groups(
        np.arange(len(joined)), groups[joined], settings["robustness_max_anchors"], seed + 4
    )
    robust, diagnostics = robustness(
        features[joined],
        labels[joined],
        centres[joined],
        groups[joined],
        anchors,
        settings["ri_k"],
        settings["croma_m"],
        settings["epsilon"],
    )
    scores.update(robust)
    accuracy_r = float(np.mean(reference_prediction == labels[reference]))
    threshold = float(np.quantile(reference_prob.max(axis=1), 1 - accuracy_r))
    atc_target_accuracy = float(np.mean(target_prob.max(axis=1) >= threshold))
    for name, value in scores.items():
        if value is not None and (not np.isfinite(value)):
            raise ValueError(f"Non-finite metric: {name}")
    diagnostics.update(
        {
            "source_fisher": j,
            "source_reference_mcc": reference_mcc,
            "source_reference_accuracy": accuracy_r,
            "atc_accuracy_drop": accuracy_r - atc_target_accuracy,
            "distance_samples_per_domain": count,
            "source_kernel_bandwidth_squared": bandwidth,
            "pca_components": pca.n_components_,
            "seconds": time.monotonic() - start,
        }
    )
    return (scores, diagnostics, target_prediction, target_prob)


# Calibration and distance variants

PROBABILITY_SUMMARIES = (
    "confidence",
    "negative_entropy",
    "margin_mean",
    "margin_q10",
    "prediction_mutual_information",
    "snd",
)


def tag(value):
    return format(float(value), ".12g").replace(".", "p")


def probability_name(domain, summary):
    return f"negative_{domain}_entropy" if summary == "negative_entropy" else f"{domain}_{summary}"


def validate_sensitivity(settings):
    options = settings.get("sensitivity", {})
    if not isinstance(options, dict):
        raise ValueError("metrics.sensitivity must be a mapping")
    allowed = {
        "calibrations",
        "temperature_bounds",
        "pca_components",
        "rbf_scales",
        "linear_mmd",
        "l2_linear_mmd",
    }
    if set(options) - allowed:
        raise ValueError(f"Unknown sensitivity settings: {sorted(set(options) - allowed)}")
    calibrations = options.get("calibrations", [])
    if (
        not isinstance(calibrations, list)
        or not all(isinstance(c, str) for c in calibrations)
        or len(set(calibrations)) != len(calibrations)
        or (not set(calibrations) <= {"uncalibrated", "validation_temperature"})
    ):
        raise ValueError("Use distinct uncalibrated / validation_temperature calibrations")
    bounds = options.get("temperature_bounds", [0.1, 10.0])
    if (
        not isinstance(bounds, list)
        or len(bounds) != 2
        or (not all(isinstance(b, (int, float)) and np.isfinite(b) for b in bounds))
        or (not 0 < bounds[0] < bounds[1])
        or (not bounds[0] <= 1 <= bounds[1])
    ):
        raise ValueError("Temperature bounds must be finite, positive and contain 1")
    components = options.get("pca_components", [])
    if (
        not isinstance(components, list)
        or any(type(c) is not int or c < 1 for c in components)
        or len(set(components)) != len(components)
    ):
        raise ValueError("Sensitivity PCA sizes must be distinct positive integers")
    scales = options.get("rbf_scales", [])
    if (
        not isinstance(scales, list)
        or any(not isinstance(s, (int, float)) or not np.isfinite(s) or s <= 0 for s in scales)
        or len({tag(s) for s in scales}) != len(scales)
    ):
        raise ValueError("RBF bandwidth multipliers must be distinct, finite and positive")
    for key in ("linear_mmd", "l2_linear_mmd"):
        if key in options and type(options[key]) is not bool:
            raise ValueError(f"sensitivity.{key} must be true or false")


def variant_specs(settings):
    """Names encode every changed estimator choice; existing defaults keep their names."""
    options = settings.get("sensitivity", {})
    specs = {}
    for calibration in options.get("calibrations", []):
        for domain in ("validation", "target"):
            for summary in PROBABILITY_SUMMARIES:
                name = f"{probability_name(domain, summary)}__{calibration}"
                specs[name] = {
                    "kind": "probability",
                    "domain": domain,
                    "calibration": calibration,
                    "summary": summary,
                }
    for components in options.get("pca_components", []):
        for domain in ("sv", "st"):
            prefix = f"negative_mmd_{domain}__pca{components}"
            for scale in options.get("rbf_scales", []):
                specs[f"{prefix}__rbf_{tag(scale)}"] = {
                    "kind": "mmd",
                    "domain": domain,
                    "pca": components,
                    "kernel": scale,
                }
            if options.get("linear_mmd", False):
                specs[f"{prefix}__linear"] = {
                    "kind": "mmd",
                    "domain": domain,
                    "pca": components,
                    "kernel": "linear",
                }
            if components != settings["pca_components"]:
                specs[f"{prefix}__rbf_multi"] = {
                    "kind": "mmd",
                    "domain": domain,
                    "pca": components,
                    "kernel": "multi",
                }
                for kind in ("frechet", "sliced_wasserstein"):
                    specs[f"negative_{kind}_{domain}__pca{components}"] = {
                        "kind": kind,
                        "domain": domain,
                        "pca": components,
                    }
    if options.get("l2_linear_mmd", False):
        for domain in ("sv", "st"):
            specs[f"negative_mmd_{domain}__l2__linear"] = {
                "kind": "mmd",
                "domain": domain,
                "pca": None,
                "kernel": "linear",
            }
    return specs


def sensitivity_requirements(spec):
    if spec["kind"] == "probability":
        result = {spec["domain"]}
        if spec["calibration"] == "validation_temperature":
            result.add("validation")
        return frozenset(result)
    return frozenset({"source", "validation" if spec["domain"] == "sv" else "target"})


def variant_catalog(settings):
    catalog = {}
    for name, spec in variant_specs(settings).items():
        if spec["kind"] == "probability":
            calibration = (
                "raw logits (T=1)"
                if spec["calibration"] == "uncalibrated"
                else "temperature fitted by NLL on V geometry labels only"
            )
            definition = (
                f"{spec['summary']} on {spec['domain']} predictions with {calibration}; "
                "V scoring uses disjoint V outcome rows. Source classifier is frozen."
            )
            labels = "V geometry" if spec["calibration"] == "validation_temperature" else "none"
        else:
            geometry = (
                "L2 embeddings without PCA"
                if spec["pca"] is None
                else f"L2 embeddings, source-train-only PCA up to {spec['pca']} components"
            )
            definition = f"Negative {spec['kind']} for {spec['domain']}; {geometry}."
            if "kernel" in spec:
                kernel = spec["kernel"]
                description = (
                    "linear kernel: squared distance between means"
                    if kernel == "linear"
                    else "mean of RBF bandwidth multipliers 0.5/1/2"
                    if kernel == "multi"
                    else f"single RBF bandwidth multiplier {kernel:g}"
                )
                definition += f" {description}; bandwidth from source reference only."
            definition += " Same matched domain rows across geometry variants; no whitening."
            labels = "none"
        catalog[name] = {
            "family": "calibration sensitivity"
            if spec["kind"] == "probability"
            else "embedding distance sensitivity",
            "labels": labels,
            "definition": definition,
            "direction": "higher_is_better",
            "variant": spec,
            "score_inputs": sorted(sensitivity_requirements(spec)),
        }
    return catalog


def logits_for_rows(features, rows, probe):
    chunks = []
    for start in range(0, len(rows), 2048):
        logits = np.asarray(probe.estimator.decision_function(features[rows[start : start + 2048]]))
        if logits.ndim == 1:
            logits = np.column_stack([np.zeros(len(logits)), logits])
        chunks.append(logits)
    if not chunks:
        raise ValueError("Cannot predict an empty partition")
    result = np.concatenate(chunks).astype(float)
    if result.shape != (len(rows), probe.classes) or not np.isfinite(result).all():
        raise ValueError("Invalid frozen classifier logits")
    return result


def fit_temperature(logits, labels, bounds):
    labels = np.asarray(labels)
    if logits.ndim != 2 or len(logits) != len(labels) or (not np.isfinite(logits).all()):
        raise ValueError("Invalid calibration logits/labels")
    if set(labels) != set(range(logits.shape[1])):
        raise ValueError("Calibration subset must contain every permitted biological class")

    def loss(log_temperature):
        scaled = logits / np.exp(log_temperature)
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]))

    fit = minimize_scalar(loss, method="bounded", bounds=np.log(bounds))
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("Validation temperature fit failed")
    candidates = [float(fit.x), float(np.log(bounds[0])), 0.0, float(np.log(bounds[1]))]
    best = min(candidates, key=loss)
    temperature = float(np.clip(np.exp(best), bounds[0], bounds[1]))
    return (
        temperature,
        {"temperature": temperature, "nll_raw": loss(0), "nll_fitted": loss(np.log(temperature))},
    )


def probability_summaries(probability, positions, snd_temperature):
    entropy = -(probability * np.log(np.maximum(probability, 1e-300))).sum(1)
    marginal = probability.mean(0)
    ordered = np.sort(probability, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    return {
        "confidence": float(probability.max(1).mean()),
        "negative_entropy": -float(entropy.mean()),
        "margin_mean": float(margin.mean()),
        "margin_q10": float(np.quantile(margin, 0.1)),
        "prediction_mutual_information": float(
            -(marginal * np.log(np.maximum(marginal, 1e-300))).sum() - entropy.mean()
        ),
        "snd": snd(probability[positions], snd_temperature),
    }


def kernel_mmd_scores(x, y, scales, epsilon):
    """Reuse the same squared-distance matrices for all RBF kernels."""
    xx, yy, xy = (
        cdist(x, x, "sqeuclidean"),
        cdist(y, y, "sqeuclidean"),
        cdist(x, y, "sqeuclidean"),
    )
    positive = xx[np.triu_indices(len(x), 1)]
    positive = positive[positive > epsilon]
    bandwidth = float(np.median(positive)) if len(positive) else epsilon
    values = {}
    for scale in sorted(set(scales) | {0.5, 1.0, 2.0}):
        denominator = 2 * max(bandwidth * scale**2, epsilon)
        values[scale] = max(
            0.0,
            float(
                np.exp(-xx / denominator).mean()
                + np.exp(-yy / denominator).mean()
                - 2 * np.exp(-xy / denominator).mean()
            ),
        )
    values["multi"] = float(np.mean([values[s] for s in (0.5, 1.0, 2.0)]))
    return (values, bandwidth)


def sensitivity_scores(features, labels, groups, split, probe, settings, seed, names=None):
    check_label_budget(labels, groups, split)
    specs = variant_specs(settings)
    if names is not None:
        if not set(names) <= set(specs):
            raise ValueError("Unknown requested sensitivity scores")
        specs = {n: s for n, s in specs.items() if n in names}
    scores, unavailable, diagnostics = (dict.fromkeys(specs), {}, {})
    if not specs:
        return {"scores": scores, "unavailable": unavailable, "diagnostics": diagnostics}
    options = settings["sensitivity"]
    diagnostics["source_reference_temperature"] = float(probe.temperature)
    logits_cache = {}

    def logits(key):
        if key not in logits_cache:
            logits_cache[key] = logits_for_rows(features, split[key], probe)
        return logits_cache[key]

    def attempt(names, function):
        try:
            function()
        except (ValueError, np.linalg.LinAlgError) as exc:
            unavailable.update(dict.fromkeys(names, f"{type(exc).__name__}: {exc}"))

    probability_specs = {n: s for n, s in specs.items() if s["kind"] == "probability"}
    for calibration in options.get("calibrations", []):
        names = [n for n, s in probability_specs.items() if s["calibration"] == calibration]
        if not names:
            continue

        def calculate_calibration(calibration=calibration, names=names):
            temperature = 1.0
            detail = {"temperature": 1.0, "fit_rows": [], "labels_used": False}
            if calibration == "validation_temperature":
                rows = split["validation_geometry"]
                temperature, detail = fit_temperature(
                    logits("validation_geometry"),
                    labels[rows],
                    options.get("temperature_bounds", [0.1, 10.0]),
                )
                detail.update({"fit_rows": rows.tolist(), "labels_used": "validation_geometry"})
            diagnostics[calibration] = {**detail, "target_labels_used": False}
            for domain, key in (("validation", "validation_outcome"), ("target", "target_test")):
                domain_names = [n for n in names if probability_specs[n]["domain"] == domain]
                if not domain_names:
                    continue

                def calculate_domain(
                    domain=domain, key=key, domain_names=domain_names, calibration=calibration
                ):
                    rows = split[key]
                    probability = softmax(logits(key) / temperature, axis=1)
                    positions = sample_groups(
                        np.arange(len(rows)),
                        groups[rows],
                        min(len(rows), settings["snd_samples"]),
                        seed + 401,
                    )
                    values = probability_summaries(
                        probability, positions, settings["snd_temperature"]
                    )
                    scores.update(
                        {n: values[probability_specs[n]["summary"]] for n in domain_names}
                    )
                    diagnostics[f"{domain}__{calibration}"] = {
                        "outcome_rows": len(rows),
                        "snd_rows": rows[positions].tolist(),
                        "target_inputs_used": domain == "target",
                    }

                attempt(domain_names, calculate_domain)

        attempt(names, calculate_calibration)
    distance_specs = {n: s for n, s in specs.items() if s["kind"] != "probability"}
    if distance_specs:
        fit_rows = np.random.default_rng(seed).choice(
            split["train"], size=min(8192, len(split["train"])), replace=False
        )
        transformations = {}
        fit_values = unit(features[fit_rows])
        for components in options.get("pca_components", []):
            names = [n for n, s in distance_specs.items() if s["pca"] == components]
            if not names:
                continue

            def fit_projection(components=components):
                actual = min(components, fit_values.shape[1], len(fit_values) - 1)
                if actual < 1:
                    raise ValueError("Not enough source training rows for PCA")
                transformations[components] = PCA(
                    n_components=actual, svd_solver="randomized", random_state=seed
                ).fit(fit_values)
                diagnostics[f"pca{components}"] = {
                    "requested_components": components,
                    "actual_components": actual,
                    "fit_rows": fit_rows.tolist(),
                    "whiten": False,
                }

            attempt(names, fit_projection)
        whole_v = split.get(
            "validation_selection",
            np.sort(np.r_[split["validation_geometry"], split["validation_outcome"]]),
        )
        for domain, destination in (("sv", whole_v), ("st", split["target_test"])):
            if not any(s["domain"] == domain for s in distance_specs.values()):
                continue
            n = min(settings["max_samples"], len(split["reference"]), len(destination))
            source_rows = sample_groups(split["reference"], groups, n, seed)
            destination_rows = sample_groups(destination, groups, n, seed + 1)
            diagnostics[f"rows_{domain}"] = {
                "source": source_rows.tolist(),
                "destination": destination_rows.tolist(),
            }
            x_l2, y_l2 = (unit(features[source_rows]), unit(features[destination_rows]))
            for components in list(options.get("pca_components", [])) + [None]:
                selected = {
                    name: spec
                    for name, spec in distance_specs.items()
                    if spec["domain"] == domain and spec["pca"] == components
                }
                if not selected or (components is not None and components not in transformations):
                    continue

                def calculate_distances(
                    n=n,
                    components=components,
                    x_l2=x_l2,
                    y_l2=y_l2,
                    selected=selected,
                    domain=domain,
                ):
                    if n < 4:
                        raise ValueError("Too few patches for embedding distances")
                    if components is None:
                        x, y = (x_l2.astype(float), y_l2.astype(float))
                    else:
                        pca = transformations[components]
                        x, y = (
                            pca.transform(x_l2).astype(float),
                            pca.transform(y_l2).astype(float),
                        )
                    kernels = [s["kernel"] for s in selected.values() if "kernel" in s]
                    rbf_values = {}
                    if any(k != "linear" for k in kernels):
                        rbf_values, bandwidth = kernel_mmd_scores(
                            x, y, options.get("rbf_scales", []), settings["epsilon"]
                        )
                        diagnostics[f"bandwidth_{domain}_pca{components}"] = bandwidth
                    for name, spec in selected.items():

                        def calculate_one(name=name, spec=spec):
                            if spec["kind"] == "mmd":
                                value = (
                                    np.square(x.mean(0) - y.mean(0)).sum()
                                    if spec["kernel"] == "linear"
                                    else rbf_values[spec["kernel"]]
                                )
                            elif spec["kind"] == "frechet":
                                value = frechet(x, y)
                            else:
                                value = sliced_wasserstein(x, y, settings["projections"], seed)
                            scores[name] = -float(value)

                        attempt([name], calculate_one)

                attempt(list(selected), calculate_distances)
    for name, value in scores.items():
        if value is None:
            unavailable.setdefault(name, "Required sensitivity estimator unavailable")
        elif not np.isfinite(value):
            raise ValueError(f"Non-finite sensitivity score: {name}")
    return {"scores": scores, "unavailable": unavailable, "diagnostics": diagnostics}


# Prediction and transferability estimators

LITERATURE_METHODS = {"nuclear_norm", "atc_mc", "atc_ne", "cot", "cott", "mano", "leep"}

CALIBRATIONS = {"uncalibrated", "source_temperature", "validation_temperature"}

REFERENCES = {"source_reference": "reference", "validation_geometry": "validation_geometry"}

REFERENCE_METHODS = {"atc_mc", "atc_ne", "cot", "cott"}

LITERATURE_SOURCES = {
    "nuclear_norm": "https://proceedings.mlr.press/v202/deng23e.html",
    "atc_mc": "https://arxiv.org/abs/2201.04234",
    "atc_ne": "https://arxiv.org/abs/2201.04234",
    "cot": "https://arxiv.org/abs/2305.15640",
    "cott": "https://arxiv.org/abs/2305.15640",
    "mano": "https://arxiv.org/abs/2405.18979",
    "leep": "https://proceedings.mlr.press/v119/nguyen20b.html",
}


def validate_literature(settings):
    options = settings.get("literature", {})
    if not isinstance(options, dict):
        raise ValueError("metrics.literature must be a mapping")
    allowed = {
        "methods",
        "calibrations",
        "references",
        "transport_samples",
        "temperature_bounds",
        "mano_p",
        "mano_eta",
    }
    if set(options) - allowed:
        raise ValueError(f"Unknown literature settings: {sorted(set(options) - allowed)}")
    for key, choices in (
        ("methods", LITERATURE_METHODS),
        ("calibrations", CALIBRATIONS),
        ("references", set(REFERENCES)),
    ):
        values = options.get(key, [])
        if (
            not isinstance(values, list)
            or not all(isinstance(x, str) for x in values)
            or len(set(values)) != len(values)
            or (not set(values) <= choices)
        ):
            raise ValueError(f"Invalid or repeated literature.{key}")
    methods = set(options.get("methods", []))
    if methods - {"mano"} and (not options.get("calibrations")):
        raise ValueError("Literature methods require explicit calibrations")
    if methods & REFERENCE_METHODS and (not options.get("references")):
        raise ValueError("ATC/COT/COTT require explicit labeled reference subsets")
    count = options.get("transport_samples", 1024)
    if type(count) is not int or count < 4:
        raise ValueError("literature.transport_samples must be an integer >=4")
    bounds = options.get("temperature_bounds", [0.1, 10.0])
    if (
        not isinstance(bounds, list)
        or len(bounds) != 2
        or any(not isinstance(b, (int, float)) or not np.isfinite(b) for b in bounds)
        or (not 0 < bounds[0] < bounds[1])
        or (not bounds[0] <= 1 <= bounds[1])
    ):
        raise ValueError("Literature temperature bounds must be positive, finite and contain 1")
    for key, minimum in (("mano_p", 1), ("mano_eta", 0)):
        value = options.get(key, 4 if key == "mano_p" else 5)
        if not isinstance(value, (int, float)) or not np.isfinite(value) or value <= minimum:
            raise ValueError(f"Invalid literature.{key}")


def literature_name(spec):
    parts = ["literature", spec["domain"], spec["method"], spec["calibration"]]
    if spec.get("reference"):
        parts.append(spec["reference"])
    return "__".join(parts)


def parse_literature_name(name):
    parts = name.split("__")
    if len(parts) not in (4, 5) or parts[0] != "literature":
        raise ValueError(f"Unknown literature metric: {name}")
    _, domain, method, calibration, *reference = parts
    if (
        domain not in {"validation", "target"}
        or method not in LITERATURE_METHODS
        or calibration not in CALIBRATIONS
    ):
        raise ValueError(f"Unknown literature metric: {name}")
    if (
        bool(reference) != (method in REFERENCE_METHODS)
        or (reference and reference[0] not in REFERENCES)
        or (method == "leep" and domain != "validation")
        or (method == "mano" and calibration != "uncalibrated")
    ):
        raise ValueError(f"Invalid literature metric budget: {name}")
    return {
        "domain": domain,
        "method": method,
        "calibration": calibration,
        **({"reference": reference[0]} if reference else {}),
    }


def literature_specs(settings):
    options = settings.get("literature", {})
    specs = {}
    for method in options.get("methods", []):
        domains = ["validation"] if method == "leep" else ["validation", "target"]
        calibrations = ["uncalibrated"] if method == "mano" else options["calibrations"]
        references = options["references"] if method in REFERENCE_METHODS else [None]
        for domain in domains:
            for calibration in calibrations:
                for reference in references:
                    spec = {"domain": domain, "method": method, "calibration": calibration}
                    if reference:
                        spec["reference"] = reference
                    specs[literature_name(spec)] = spec
    return specs


def literature_requirements(spec):
    data = {spec["domain"]}
    if spec["calibration"] == "validation_temperature" or spec["method"] == "leep":
        data.add("validation")
    if spec.get("reference"):
        data.add("source" if spec["reference"] == "source_reference" else "validation")
    return frozenset(data)


def literature_catalog(settings):
    definitions = {
        "nuclear_norm": "Sum of probability-matrix singular values / sqrt(N*min(N,K)).",
        "atc_mc": "Fraction above a maximum-confidence threshold fitted to reference accuracy.",
        "atc_ne": "Fraction above a negative-entropy threshold fitted to reference accuracy.",
        "cot": "1 minus optimal mean transport cost to the reference one-hot class prior.",
        "cott": "Fraction of transport costs below a threshold fitted to reference accuracy.",
        "mano": "SoftTrun normalization of raw logits; power mean with default p=4, eta=5.",
        "leep": "Log expected empirical prediction on labeled V geometry, using the source probe.",
    }
    result = {}
    for name, spec in literature_specs(settings).items():
        labels = []
        if spec["calibration"] == "validation_temperature" or spec["method"] == "leep":
            labels.append("validation geometry")
        if spec.get("reference"):
            labels.append(spec["reference"])
        result[name] = {
            "family": "literature performance / transferability",
            "direction": "higher_is_better",
            "labels": ", ".join(sorted(set(labels))) or "none; frozen source classifier",
            "definition": definitions[spec["method"]]
            + (
                " V-geometry transfer proxy; no target labels."
                if spec["method"] == "leep"
                else f" Scored on {spec['domain']} outcome predictions; no target labels."
            ),
            "variant": spec,
            "score_inputs": sorted(literature_requirements(spec)),
            "reference_url": LITERATURE_SOURCES[spec["method"]],
            "interpretation": (
                "Accuracy/transferability proxy ranked against actual target MCC; "
                "not an MCC estimate."
            ),
        }
    return result


def check_probability(probability):
    p = np.asarray(probability, dtype=float)
    if (
        p.ndim != 2
        or len(p) == 0
        or p.shape[1] < 2
        or (not np.isfinite(p).all())
        or np.any(p < 0)
        or (not np.allclose(p.sum(1), 1))
    ):
        raise ValueError("Expected finite, normalized class probabilities")
    return p


def nuclear_norm(probability):
    p = check_probability(probability)
    return float(np.linalg.svd(p, compute_uv=False).sum() / np.sqrt(len(p) * min(p.shape)))


def mano(logits, p=4, eta=5):
    q = np.asarray(logits, dtype=float)
    if q.ndim != 2 or not len(q) or q.shape[1] < 2 or (not np.isfinite(q).all()):
        raise ValueError("MaNo requires finite multiclass logits")
    phi = float(np.mean(logsumexp(q, axis=1) - q.mean(1)))
    if phi <= eta:
        scale = np.maximum(1, np.abs(q).max(1, keepdims=True))
        scaled, inverse = (q / scale, 1 / scale)
        values = inverse**2 + scaled * inverse + scaled**2 / 2
        normalized = values / values.sum(1, keepdims=True)
        mode = "quadratic_taylor"
    else:
        normalized, mode = (softmax(q, axis=1), "softmax")
    return (
        float(np.mean(normalized**p) ** (1 / p)),
        {"phi": phi, "normalization": mode, "p": p, "eta": eta},
    )


def leep(probability, labels):
    p = check_probability(probability)
    y = np.asarray(labels)
    if y.shape != (len(p),) or set(y) != set(range(p.shape[1])):
        raise ValueError("LEEP requires every permitted V-geometry class")
    joint = np.eye(p.shape[1])[y].T @ p / len(p)
    marginal = joint.sum(0)
    conditional = np.divide(joint, marginal, out=np.zeros_like(joint), where=marginal > 0)
    expected = p @ conditional.T
    return float(np.log(np.maximum(expected[np.arange(len(y)), y], 1e-300)).mean())


def fit_acceptance_rule(values, accuracy):
    """Higher is better; fractional boundary ties match calibration accuracy exactly.

    This is a deterministic tie convention for ATC/COTT, not stochastic sampling.
    It avoids row-order dependence and handles zero/perfect reference accuracy.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or (not np.isfinite(x).all()) or (not 0 <= accuracy <= 1):
        raise ValueError("Invalid threshold reference scores/accuracy")
    unique, counts = np.unique(x, return_counts=True)
    unique, counts = (unique[::-1], counts[::-1])
    desired = float(accuracy * len(x))
    index = min(int(np.searchsorted(np.cumsum(counts), desired, side="left")), len(unique) - 1)
    above = int(counts[:index].sum())
    return {
        "threshold": float(unique[index]),
        "tie_acceptance": float(np.clip((desired - above) / counts[index], 0, 1)),
        "reference_accuracy": float(accuracy),
    }


def accepted_fraction(values, rule):
    x = np.asarray(values, dtype=float)
    return float(
        np.mean((x > rule["threshold"]) + (x == rule["threshold"]) * rule["tie_acceptance"])
    )


def confidence_values(probability, method):
    if method == "atc_mc":
        return probability.max(1)
    return np.sum(probability * np.log(np.maximum(probability, 1e-300)), axis=1)


def class_quotas(prior, count):
    prior = np.asarray(prior, dtype=float)
    if (
        prior.ndim != 1
        or len(prior) < 2
        or (not np.isfinite(prior).all())
        or np.any(prior < 0)
        or (not np.isclose(prior.sum(), 1))
    ):
        raise ValueError("Invalid development class prior")
    exact = prior * count
    quotas = np.floor(exact).astype(int)
    remaining = count - int(quotas.sum())
    order = np.argsort(-(exact - quotas), kind="stable")
    quotas[order[:remaining]] += 1
    return quotas


def optimal_transport_costs(probability, prior):
    """Exact assignment to integer one-hot class quotas, using N*K LP variables.

    ||p-e_k||_infinity = ||p-e_k||_1/2 = 1-p_k. Duplicate one-hot
    reference columns are collapsed into class capacities. The transportation
    constraint matrix is totally unimodular, so an LP vertex is integral.
    """
    p = check_probability(probability)
    count, classes = p.shape
    quotas = class_quotas(prior, count)
    if len(quotas) != classes:
        raise ValueError("Class prior and classifier class count disagree")
    columns = np.arange(count * classes)
    row_indices = np.r_[
        np.repeat(np.arange(count), classes), count + np.tile(np.arange(classes), count)
    ]
    matrix = coo_matrix(
        (np.ones(2 * len(columns)), (row_indices, np.tile(columns, 2))),
        shape=(count + classes, count * classes),
    ).tocsr()
    cost = 1 - p
    fit = linprog(
        cost.ravel(),
        A_eq=matrix,
        b_eq=np.r_[np.ones(count), quotas],
        bounds=(0, None),
        method="highs",
    )
    if not fit.success:
        raise ValueError(f"COT transport failed: {fit.message}")
    allocation = fit.x.reshape(count, classes)
    chosen = allocation.argmax(1)
    if not np.allclose(allocation[np.arange(count), chosen], 1, atol=1e-06):
        raise ValueError("Transport solver returned a non-integral assignment")
    if not np.array_equal(np.bincount(chosen, minlength=classes), quotas):
        raise ValueError("Transport assignment violates class quotas")
    return (
        cost[np.arange(count), chosen],
        {
            "quotas": quotas.tolist(),
            "prior": np.asarray(prior).tolist(),
            "prior_rounding_l1": float(np.abs(quotas / count - prior).sum()),
            "samples": count,
            "solver": "scipy_highs_exact_integer_quota_transport",
        },
    )


def literature_scores(features, labels, groups, split, probe, settings, seed, names=None):
    check_label_budget(labels, groups, split)
    specs = literature_specs(settings)
    if names is not None:
        if not set(names) <= set(specs):
            raise ValueError("Unknown requested literature scores")
        specs = {n: s for n, s in specs.items() if n in names}
    scores, unavailable, diagnostics = (dict.fromkeys(specs), {}, {})
    if not specs:
        return {"scores": scores, "unavailable": unavailable, "diagnostics": diagnostics}
    options = settings["literature"]
    raw_logits, probabilities, transport_cache = ({}, {}, {})

    def logits(key):
        if key not in raw_logits:
            raw_logits[key] = logits_for_rows(features, split[key], probe)
        return raw_logits[key]

    temperatures = {"uncalibrated": 1.0, "source_temperature": float(probe.temperature)}
    if "validation_temperature" in {s["calibration"] for s in specs.values()}:
        try:
            temperature, detail = fit_temperature(
                logits("validation_geometry"),
                labels[split["validation_geometry"]],
                options.get("temperature_bounds", [0.1, 10.0]),
            )
            temperatures["validation_temperature"] = temperature
            diagnostics["validation_temperature"] = {
                **detail,
                "fit_rows": split["validation_geometry"].tolist(),
                "target_labels_used": False,
            }
        except ValueError as exc:
            for name, spec in specs.items():
                if spec["calibration"] == "validation_temperature":
                    unavailable[name] = str(exc)

    def probability(key, calibration):
        cache_key = (key, calibration)
        if cache_key not in probabilities:
            temperature = temperatures[calibration]
            if not np.isfinite(temperature) or temperature <= 0:
                raise ValueError("Invalid frozen source temperature")
            probabilities[cache_key] = softmax(logits(key) / temperature, axis=1)
        return probabilities[cache_key]

    def transport(key, calibration, reference_key):
        cache_key = (key, calibration, reference_key)
        if cache_key not in transport_cache:
            ref_rows = split[reference_key]
            ref_positions = sample_groups(
                np.arange(len(ref_rows)),
                groups[ref_rows],
                min(len(ref_rows), options.get("transport_samples", 1024)),
                seed + 701,
            )
            prior = np.bincount(labels[ref_rows[ref_positions]], minlength=probe.classes) / len(
                ref_positions
            )
            rows = split[key]
            positions = sample_groups(
                np.arange(len(rows)),
                groups[rows],
                min(len(rows), options.get("transport_samples", 1024)),
                seed + 701 if key == reference_key else seed + 702,
            )
            values, detail = optimal_transport_costs(
                probability(key, calibration)[positions], prior
            )
            detail.update(
                {"rows": rows[positions].tolist(), "prior_rows": ref_rows[ref_positions].tolist()}
            )
            transport_cache[cache_key] = (values, detail, positions)
        return transport_cache[cache_key]

    for name, spec in specs.items():
        if name in unavailable:
            continue
        method, calibration = (spec["method"], spec["calibration"])
        key = "validation_outcome" if spec["domain"] == "validation" else "target_test"
        try:
            if method == "mano":
                scores[name], detail = mano(
                    logits(key), options.get("mano_p", 4), options.get("mano_eta", 5)
                )
            elif method == "leep":
                leep_rows = split.get("validation_selection", split["validation_geometry"])
                leep_logits = logits_for_rows(features, leep_rows, probe)
                scores[name] = leep(
                    softmax(leep_logits / temperatures[calibration], axis=1),
                    labels[leep_rows],
                )
                detail = {"rows": leep_rows.tolist()}
            elif method == "nuclear_norm":
                scores[name] = nuclear_norm(probability(key, calibration))
                detail = {"rows": len(split[key])}
            else:
                reference_key = REFERENCES[spec["reference"]]
                reference_p = probability(reference_key, calibration)
                correct = reference_p.argmax(1) == labels[split[reference_key]]
                if method.startswith("atc_"):
                    rule = fit_acceptance_rule(
                        confidence_values(reference_p, method), float(correct.mean())
                    )
                    scores[name] = accepted_fraction(
                        confidence_values(probability(key, calibration), method), rule
                    )
                    detail = {
                        **rule,
                        "fit_rows": split[reference_key].tolist(),
                        "outcome_rows": len(split[key]),
                    }
                else:
                    costs, detail, _ = transport(key, calibration, reference_key)
                    if method == "cot":
                        scores[name] = 1 - float(costs.mean())
                    else:
                        ref_costs, ref_detail, positions = transport(
                            reference_key, calibration, reference_key
                        )
                        rule = fit_acceptance_rule(-ref_costs, float(correct[positions].mean()))
                        scores[name] = accepted_fraction(-costs, rule)
                        detail = {
                            **detail,
                            "threshold_rule": rule,
                            "threshold_reference": ref_detail,
                        }
            diagnostics[name] = {**detail, "target_labels_used": False}
        except (ValueError, np.linalg.LinAlgError) as exc:
            unavailable[name] = f"{type(exc).__name__}: {exc}"
    for name, value in scores.items():
        if value is None:
            unavailable.setdefault(name, "Required literature estimator unavailable")
        elif not np.isfinite(value):
            raise ValueError(f"Non-finite literature score: {name}")
    diagnostics["temperatures"] = temperatures
    return {"scores": scores, "unavailable": unavailable, "diagnostics": diagnostics}


# Supervised transferability, agreement, and normalized shift

GEOMETRY = {"logme", "hscore_shrinkage", "gbc_spherical", "gbc_diagonal"}

ENSEMBLE = {"probe_agreement", "gde_agreement", "aline_s", "aline_d"}

DRIFT = {"frechet_ratio", "frechet_log_ratio"}

ADVANCED_METHODS = GEOMETRY | ENSEMBLE | DRIFT

LOG = logging.getLogger(__name__)

ADVANCED_SOURCES = {
    "logme": "https://proceedings.mlr.press/v139/you21b.html",
    "hscore_shrinkage": "https://arxiv.org/abs/2110.06893",
    "gbc_spherical": "https://arxiv.org/abs/2111.12780",
    "gbc_diagonal": "https://arxiv.org/abs/2111.12780",
    "probe_agreement": "https://arxiv.org/abs/2106.13799",
    "gde_agreement": "https://arxiv.org/abs/2106.13799",
    "aline_s": "https://arxiv.org/abs/2206.13089",
    "aline_d": "https://arxiv.org/abs/2206.13089",
    "frechet_ratio": "https://arxiv.org/abs/2607.20584",
    "frechet_log_ratio": "https://arxiv.org/abs/2607.20584",
}


def validate_advanced(settings):
    options = settings.get("advanced", {})
    if not isinstance(options, dict):
        raise ValueError("metrics.advanced must be a mapping")
    integer_minima = {
        "pca_components": 1,
        "samples_per_class": 2,
        "floor_samples": 4,
        "floor_repetitions": 1,
        "ensemble_size": 2,
        "ensemble_train_samples": 4,
        "ensemble_eval_samples": 4,
    }
    if set(options) - (set(integer_minima) | {"methods"}):
        raise ValueError("Unknown advanced metric setting")
    methods = options.get("methods", [])
    if (
        not isinstance(methods, list)
        or not all(isinstance(m, str) for m in methods)
        or len(set(methods)) != len(methods)
        or (not set(methods) <= ADVANCED_METHODS)
    ):
        raise ValueError("Invalid or repeated advanced.methods")
    for key, minimum in integer_minima.items():
        if key in options and (type(options[key]) is not int or options[key] < minimum):
            raise ValueError(f"Invalid advanced.{key}")


def advanced_specs(settings):
    return {
        f"advanced__{domain}__{method}": {"domain": domain, "method": method}
        for method in settings.get("advanced", {}).get("methods", [])
        for domain in (["validation"] if method in GEOMETRY else ["validation", "target"])
    }


def parse_advanced_name(name):
    parts = name.split("__")
    if (
        len(parts) != 3
        or parts[0] != "advanced"
        or parts[1] not in {"validation", "target"}
        or (parts[2] not in ADVANCED_METHODS)
        or (parts[2] in GEOMETRY and parts[1] != "validation")
    ):
        raise ValueError(f"Unknown advanced metric: {name}")
    return {"domain": parts[1], "method": parts[2]}


def advanced_requirements(spec):
    return frozenset({"source", spec["domain"]})


def advanced_catalog(settings):
    definitions = {
        "logme": "Mean Gaussian log evidence of one-hot V labels given source-PCA features.",
        "hscore_shrinkage": "tr(Sigma_LW^-1 * (1-alpha_LW) * Cov(E[X|Y])) on labeled V geometry.",
        "gbc_spherical": "Negative Gaussian class-overlap sum, using spherical covariance.",
        "gbc_diagonal": "Negative Gaussian class-overlap sum, using diagonal covariance.",
        "probe_agreement": "Frozen probe agreement with source-group-bootstrap auxiliary probes.",
        "gde_agreement": "Mean pairwise agreement of bootstrap probes and the frozen probe.",
        "aline_s": "Probit agreement-line accuracy; source-bootstrap-probe adaptation.",
        "aline_d": "Probit pairwise-system accuracy; source-bootstrap-probe adaptation.",
        "frechet_ratio": "Negative matched-count Frechet drift / source-group-disjoint floor.",
        "frechet_log_ratio": "Negative log of the matched-count source-normalized Frechet ratio.",
    }
    return {
        name: {
            "family": "additional literature selectors",
            "direction": "higher_is_better",
            "labels": "validation geometry"
            if spec["method"] in GEOMETRY
            else "source training/reference"
            if spec["method"] in ENSEMBLE
            else "none",
            "definition": definitions[spec["method"]],
            "variant": spec,
            "score_inputs": sorted(advanced_requirements(spec)),
            "reference_url": ADVANCED_SOURCES[spec["method"]],
            "interpretation": "Target-MCC selector; see README for adaptations.",
        }
        for name, spec in advanced_specs(settings).items()
    }


def log_evidence_spectral(squared_singular, projected_y2, residual_y2, count, log_precision):
    """Gaussian evidence in sample space, including all null-space eigenvalues."""
    alpha, beta = np.exp(log_precision)
    signal = squared_singular / alpha
    noise = 1 / beta
    eigenvalues = signal + noise
    nullity = count - len(squared_singular)
    quadratic = np.sum(projected_y2 / eigenvalues) + residual_y2 * beta
    logdet = np.log(eigenvalues).sum() + nullity * np.log(noise)
    evidence = -0.5 * (count * np.log(2 * np.pi) + logdet + quadratic)
    gradient = 0.5 * np.array(
        [
            np.sum(signal / eigenvalues - projected_y2 * signal / eigenvalues**2),
            np.sum(noise / eigenvalues - projected_y2 * noise / eigenvalues**2)
            + nullity
            - residual_y2 * beta,
        ]
    )
    return (float(evidence / count), gradient / count)


def logme(features, labels):
    """Maximize Gaussian evidence per one-hot class, then average over classes."""
    x, y = (np.asarray(features, dtype=float), np.asarray(labels))
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    keep = singular > max(float(singular.max(initial=0)), 1.0) * 1e-12
    u, eigenvalues = (u[:, keep], singular[keep] ** 2)
    scores, fits = ([], [])
    for c in np.unique(y):
        truth = (y == c).astype(float)
        coordinates2 = np.square(u.T @ truth)
        residual = max(float(truth @ truth - coordinates2.sum()), 0.0)

        def objective(parameters, coordinates2=coordinates2, residual=residual):
            value, gradient = log_evidence_spectral(
                eigenvalues, coordinates2, residual, len(x), parameters
            )
            return (-value, -gradient)

        candidates = [
            minimize(objective, start, jac=True, method="L-BFGS-B", bounds=[(-20, 20), (-20, 20)])
            for start in (np.zeros(2), np.array([0.0, 2.0]))
        ]
        valid = [fit for fit in candidates if fit.success and np.isfinite(fit.fun)]
        if not valid:
            raise ValueError("LogME evidence optimization did not converge")
        best = min(valid, key=lambda fit: fit.fun)
        scores.append(-float(best.fun))
        fits.append(
            {
                "class": int(c),
                "alpha": float(np.exp(best.x[0])),
                "beta": float(np.exp(best.x[1])),
                "evidence": scores[-1],
            }
        )
    return (
        float(np.mean(scores)),
        {"class_evidence": fits, "rank": int(keep.sum()), "precision_log_bounds": [-20, 20]},
    )


def shrinkage_hscore(features, labels):
    x, y = (np.asarray(features, dtype=float), np.asarray(labels))
    fitted = LedoitWolf().fit(x)
    conditional = np.empty_like(x)
    for c in np.unique(y):
        conditional[y == c] = x[y == c].mean(0)
    conditional -= conditional.mean(0)
    between = conditional.T @ conditional / len(x)
    value = np.trace(
        np.linalg.pinv(fitted.covariance_, rcond=1e-12) @ ((1 - fitted.shrinkage_) * between)
    )
    return (max(0.0, float(value)), {"shrinkage": float(fitted.shrinkage_)})


def gaussian_bhattacharyya(features, labels, spherical, epsilon):
    x, y = (np.asarray(features, dtype=float), np.asarray(labels))
    scale = max(float(np.var(x, axis=0).mean()), epsilon)
    means, variances = ([], [])
    for c in np.unique(y):
        values = x[y == c]
        if len(values) < 2:
            raise ValueError("GBC requires two observations per class")
        variance = values.var(axis=0, ddof=1)
        if spherical:
            variance = np.full(x.shape[1], variance.mean())
        means.append(values.mean(0))
        variances.append(np.maximum(variance, epsilon * scale))
    overlaps = []
    for i, j in combinations(range(len(means)), 2):
        average = (variances[i] + variances[j]) / 2
        distance = np.square(means[i] - means[j]).dot(1 / average) / 8
        distance += 0.5 * np.sum(
            np.log(average) - 0.5 * (np.log(variances[i]) + np.log(variances[j]))
        )
        overlaps.append(float(np.exp(-max(0.0, distance))))
    return (
        -2 * float(np.sum(overlaps)),
        {"unordered_pair_overlaps": overlaps, "variance_floor": epsilon * scale},
    )


def agreement_predictions(source_predictions, outcome_predictions, source_labels):
    """ALine-S and ALine-D, equations 4 and 6; endpoint clipping is count-dependent."""
    source, outcome = (np.asarray(source_predictions), np.asarray(outcome_predictions))
    if source.ndim != 2 or outcome.ndim != 2 or source.shape[0] != outcome.shape[0]:
        raise ValueError("Agreement requires aligned model-by-observation predictions")
    models = len(source)
    if models < 3 or source.shape[1] < 4 or outcome.shape[1] < 4:
        raise ValueError("ALine requires at least three models and four observations")
    pairs = list(combinations(range(models), 2))
    source_agreement = np.array([np.mean(source[i] == source[j]) for i, j in pairs])
    outcome_agreement = np.array([np.mean(outcome[i] == outcome[j]) for i, j in pairs])
    values = {
        "probe_agreement": float(np.mean(outcome[1:] == outcome[0])),
        "gde_agreement": float(outcome_agreement.mean()),
    }
    detail = {
        "source_pairs": source_agreement.tolist(),
        "outcome_pairs": outcome_agreement.tolist(),
    }

    def probit(values, count):
        epsilon = 0.5 / (count + 1)
        return ndtri(np.clip(values, epsilon, 1 - epsilon))

    sx = probit(source_agreement, source.shape[1])
    ty = probit(outcome_agreement, outcome.shape[1])
    design = np.c_[sx, np.ones(len(sx))]
    if np.linalg.matrix_rank(design) < 2:
        detail["aline_unavailable"] = "Source pair agreements are constant; slope is unidentified"
        return (values, detail)
    slope, intercept = np.linalg.lstsq(design, ty, rcond=None)[0]
    source_accuracy = np.mean(source == source_labels, axis=1)
    accuracy_probit = probit(source_accuracy, source.shape[1])
    values["aline_s"] = float(ndtr(slope * accuracy_probit[0] + intercept))
    pair_design = np.zeros((len(pairs), models))
    rhs = np.empty(len(pairs))
    for row, (i, j) in enumerate(pairs):
        pair_design[row, [i, j]] = 0.5
        rhs[row] = ty[row] + slope * ((accuracy_probit[i] + accuracy_probit[j]) / 2 - sx[row])
    predicted = np.linalg.lstsq(pair_design, rhs, rcond=None)[0]
    values["aline_d"] = float(ndtr(predicted[0]))
    residual = ty - design @ np.array([slope, intercept])
    variance = np.square(ty - ty.mean()).sum()
    detail.update(
        {
            "slope": float(slope),
            "intercept": float(intercept),
            "agreement_r2": float(1 - np.square(residual).sum() / variance)
            if variance > 0
            else None,
            "source_accuracy": source_accuracy.tolist(),
            "predicted_accuracy_s": ndtr(slope * accuracy_probit + intercept).tolist(),
            "predicted_accuracy_d": ndtr(predicted).tolist(),
        }
    )
    return (values, detail)


def source_bootstrap_predictions(features, labels, groups, split, probe, settings, seed, domains):
    options = settings["advanced"]
    train = sample_groups(
        split["train"],
        groups,
        min(len(split["train"]), options.get("ensemble_train_samples", 4096)),
        seed + 801,
    )
    unique_groups = np.unique(groups[train])
    if len(unique_groups) < 2:
        raise ValueError("Bootstrap probes require multiple physical source groups")
    x = np.asarray(features[train], dtype=np.float32)
    rows = {
        "reference": sample_groups(
            split["reference"],
            groups,
            min(len(split["reference"]), options.get("ensemble_eval_samples", 2048)),
            seed + 802,
        )
    }
    for domain in domains:
        key = "validation_outcome" if domain == "validation" else "target_test"
        rows[key] = sample_groups(
            split[key],
            groups,
            min(len(split[key]), options.get("ensemble_eval_samples", 2048)),
            seed + 803,
        )
    evaluation = {key: np.asarray(features[index], dtype=np.float32) for key, index in rows.items()}
    predictions = {key: [probe.predict(values)[0]] for key, values in evaluation.items()}
    bootstrap_details = []
    for member in range(options.get("ensemble_size", 5)):
        rng = np.random.default_rng(seed + 810 + member)
        for _attempt_number in range(100):
            sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            positions = np.concatenate(
                [np.flatnonzero(groups[train] == group) for group in sampled]
            )
            if set(labels[train[positions]]) == set(range(probe.classes)):
                break
        else:
            raise ValueError("Source group bootstrap lacks biological class coverage")
        # A head-comparison adapter can supply the same classifier family and
        # source-selected parameters; the historical logistic path is unchanged.
        auxiliary_fit = getattr(probe, "fit_auxiliary", None)
        LOG.info(
            "Fitting auxiliary source bootstrap %d/%d on %d patches",
            member + 1,
            options.get("ensemble_size", 5),
            len(positions),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            if auxiliary_fit is None:
                model = pipeline(probe.c, {"max_iter": settings["max_iter"]})
                model.fit(x[positions], labels[train[positions]])
            else:
                model = auxiliary_fit(x[positions], labels[train[positions]], seed + 810 + member)
        for key, values in evaluation.items():
            predictions[key].append(model.predict(values))
        bootstrap_details.append(
            {
                "seed": seed + 810 + member,
                "attempts": _attempt_number + 1,
                "group_draw_sha256": digest(sampled.tolist()),
                "training_rows": len(positions),
            }
        )
    return (
        {key: np.asarray(value) for key, value in predictions.items()},
        rows,
        {
            "source_training_rows": train.tolist(),
            "evaluation_rows": {k: v.tolist() for k, v in rows.items()},
            "bootstrap_members": bootstrap_details,
            "source_c": float(probe.c) if auxiliary_fit is None else None,
            "classifier_family": getattr(probe, "head", "linear"),
            "adaptation": "Source-group-bootstrap probes; evaluated original probe is member zero.",
        },
    )


def normalized_frechet(features, groups, reference, destination, project, settings, seed):
    options = settings["advanced"]
    partitions = []
    unique = np.unique(groups[reference])
    if len(unique) < 2:
        raise ValueError("Fréchet floor requires two disjoint source groups")
    for repeat in range(options.get("floor_repetitions", 5)):
        shuffled = np.random.default_rng(seed + 901 + repeat).permutation(unique)
        first = reference[np.isin(groups[reference], shuffled[: len(unique) // 2])]
        second = reference[~np.isin(groups[reference], shuffled[: len(unique) // 2])]
        partitions.append((first, second))
    count = min(
        options.get("floor_samples", 1024),
        len(destination),
        min((min(len(a), len(b)) for a, b in partitions)),
    )
    if count < 4:
        raise ValueError("Too few group-disjoint source patches for matched Fréchet floor")
    floors, records = ([], [])
    for repeat, (first, second) in enumerate(partitions):
        a = sample_groups(first, groups, count, seed + 920 + repeat)
        b = sample_groups(second, groups, count, seed + 930 + repeat)
        floors.append(frechet(project(a), project(b)))
        records.append({"first": a.tolist(), "second": b.tolist()})
    source_rows = sample_groups(reference, groups, count, seed + 940)
    target_rows = sample_groups(destination, groups, count, seed + 941)
    numerator = frechet(project(source_rows), project(target_rows))
    floor = float(np.mean(floors))
    if floor <= settings["epsilon"]:
        raise ValueError("Source Fréchet floor is too small for a stable ratio")
    ratio = numerator / floor
    values = {"frechet_ratio": -float(ratio)}
    if ratio > 0:
        values["frechet_log_ratio"] = -float(np.log(ratio))
    return (
        values,
        {
            "floor": floor,
            "individual_floors": floors,
            "drift": numerator,
            "matched_count": count,
            "floor_rows": records,
            "source_rows": source_rows.tolist(),
            "destination_rows": target_rows.tolist(),
        },
    )


def advanced_scores(features, labels, groups, split, probe, settings, seed, names=None):
    check_label_budget(labels, groups, split)
    specs = advanced_specs(settings)
    if names is not None:
        if not set(names) <= set(specs):
            raise ValueError("Unknown requested advanced score")
        specs = {n: s for n, s in specs.items() if n in names}
    scores, unavailable, diagnostics = (dict.fromkeys(specs), {}, {})
    if not specs:
        return {"scores": scores, "unavailable": unavailable, "diagnostics": diagnostics}
    options = settings["advanced"]

    def attempt(selected, function):
        try:
            function()
        except (ValueError, np.linalg.LinAlgError, ConvergenceWarning) as exc:
            unavailable.update(dict.fromkeys(selected, f"{type(exc).__name__}: {exc}"))

    geometry_names = [n for n, s in specs.items() if s["method"] in GEOMETRY]
    drift_names = [n for n, s in specs.items() if s["method"] in DRIFT]
    pca = None
    if geometry_names or drift_names:

        def fit_projection():
            nonlocal pca
            configured = {**settings, "pca_components": options.get("pca_components", 64)}
            _, _, pca = source_pca(
                features,
                split["train"],
                split["reference"][:4],
                split["reference"][:4],
                configured,
                seed,
            )
            diagnostics["projection"] = {
                "actual_components": int(pca.n_components_),
                "fit_partition": "source_train",
                "whiten": False,
            }

        attempt(geometry_names + drift_names, fit_projection)

    def project(rows):
        return pca.transform(unit(features[rows])).astype(float)

    if geometry_names and pca is not None:

        def geometry():
            rows = class_sample(
                split["validation_geometry"],
                labels,
                groups,
                probe.classes,
                options.get("samples_per_class", 128),
                seed + 1001,
            )
            x, y = (project(rows), labels[rows])
            diagnostics["geometry_rows"] = rows.tolist()
            for name in geometry_names:
                method = specs[name]["method"]

                def calculate(name=name, method=method):
                    if method == "logme":
                        value, detail = logme(x, y)
                    elif method == "hscore_shrinkage":
                        value, detail = shrinkage_hscore(x, y)
                    else:
                        value, detail = gaussian_bhattacharyya(
                            x, y, method == "gbc_spherical", settings["epsilon"]
                        )
                    scores[name], diagnostics[name] = (value, detail)

                attempt([name], calculate)

        attempt(geometry_names, geometry)
    if drift_names and pca is not None:
        for domain in {specs[n]["domain"] for n in drift_names}:
            selected = [n for n in drift_names if specs[n]["domain"] == domain]

            def drift(domain=domain, selected=selected):
                destination = (
                    split.get(
                        "validation_selection",
                        np.sort(np.r_[split["validation_geometry"], split["validation_outcome"]]),
                    )
                    if domain == "validation"
                    else split["target_test"]
                )
                values, detail = normalized_frechet(
                    features, groups, split["reference"], destination, project, settings, seed
                )
                for name in selected:
                    scores[name] = values.get(specs[name]["method"])
                diagnostics[f"floor_{domain}"] = detail

            attempt(selected, drift)
    ensemble_names = [n for n, s in specs.items() if s["method"] in ENSEMBLE]
    if ensemble_names:

        def ensemble():
            domains = {specs[n]["domain"] for n in ensemble_names}
            predictions, rows, detail = source_bootstrap_predictions(
                features, labels, groups, split, probe, settings, seed, domains
            )
            diagnostics["bootstrap"] = detail
            for domain in domains:
                selected = [n for n in ensemble_names if specs[n]["domain"] == domain]

                def calculate(domain=domain, selected=selected):
                    key = "validation_outcome" if domain == "validation" else "target_test"
                    values, detail = agreement_predictions(
                        predictions["reference"], predictions[key], labels[rows["reference"]]
                    )
                    for name in selected:
                        scores[name] = values.get(specs[name]["method"])
                        if scores[name] is None:
                            unavailable[name] = detail.get(
                                "aline_unavailable", "Agreement estimator unavailable"
                            )
                    diagnostics[f"agreement_{domain}"] = detail

                attempt(selected, calculate)

        attempt(ensemble_names, ensemble)
    for name, value in scores.items():
        if value is None:
            unavailable.setdefault(name, "Required advanced estimator unavailable")
        elif not np.isfinite(value):
            raise ValueError(f"Non-finite advanced score: {name}")
    return {"scores": scores, "unavailable": unavailable, "diagnostics": diagnostics}


# Base model-selection panel

VALIDATION_PREDICTION_METRICS = (
    "validation_confidence",
    "negative_validation_entropy",
    "validation_margin_mean",
    "validation_margin_q10",
    "validation_prediction_mutual_information",
    "validation_snd",
)


def weight_tag(value):
    return format(float(value), ".12g").replace(".", "p").replace("-", "m")


def biological_boundary_catalog(settings):
    enabled = settings.get("biological_boundary", False)
    if not isinstance(enabled, bool):
        raise ValueError("biological_boundary must be true or false")
    if not enabled:
        return {}
    return {
        "biological_boundary_margin": {
            "family": "biological boundary robustness",
            "labels": "source train + source reference + validation geometry",
            "direction": "higher_is_better",
            "definition": (
                "Case-balanced class-pair separation along source noise-normalized axes; "
                "worst within/cross-domain standardized gap, averaged over class pairs. "
                "Full features, no PCA/kernel, target inputs or classifier fitting."
            ),
        }
    }


def biological_case_weights(groups):
    """Equal mass per physical group within one biological class/domain cell."""
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[inverse])


def biological_noise_directions(sampled, weights, means, classes, epsilon):
    """Source-only weighted OAS-style noise normalization via a small Gram solve.

    The effective sample count is the inverse sum of squared case-balanced patch
    weights. This is a plug-in shrinkage rule, not an independent-patient
    covariance estimator. No dimensionality reduction or fitted probe is used.
    """
    cell_weights = [weights["train", c] / len(classes) for c in classes]
    residual = np.concatenate(
        [
            (sampled["train", c] - means[c]) * np.sqrt(w[:, None])
            for c, w in zip(classes, cell_weights, strict=True)
        ]
    )
    gram = residual @ residual.T
    dimension = residual.shape[1]
    mu = float(np.trace(gram) / dimension)
    alpha = float(np.square(gram).sum() / dimension**2)
    effective_n = 1.0 / sum(float(np.square(w).sum()) for w in cell_weights)
    denominator = (effective_n + 1) * (alpha - mu**2 / dimension)
    shrinkage = 1.0 if denominator <= 0 else min((alpha + mu**2) / denominator, 1.0)
    contrast = np.column_stack([means[a] - means[b] for a, b in combinations(classes, 2)])
    if mu > 0 and shrinkage < 1:
        ridge = max(shrinkage / (1 - shrinkage), epsilon) * mu
        contrast -= residual.T @ np.linalg.solve(
            gram + ridge * np.eye(len(gram)), residual @ contrast
        )
    lengths = np.linalg.norm(contrast, axis=0)
    return contrast / np.where(lengths > 0, lengths, 1), {
        "noise_shrinkage": float(shrinkage),
        "effective_training_patch_count": effective_n,
        "zero_axes": (lengths == 0).tolist(),
    }


def biological_boundary_scores(
    features, labels, groups, split, probe, settings, seed, names=None, *, weighting="group"
):
    """Shared Biological Boundary Margin (SBBM), using no target or V-outcome data.

    Source-train centroid contrasts, normalized by source within-class noise,
    define biological axes. Independent S-reference and V-geometry cells provide projected means
    and standard deviations. The minimum of the four signed gaps divided by
    summed standard deviations measures whether ONE boundary can separate both
    domains. Return gamma / hypot(1, gamma), then average class pairs equally.

    This is an empirical margin, not a bound on target MCC. Its relation to
    fixed-axis moment/minimax classification does not establish novelty of the
    underlying mathematics or robustness to unobserved centres.
    """
    catalog = biological_boundary_catalog(settings)
    selected = set(catalog) if names is None else set(names)
    if not selected <= set(catalog):
        raise ValueError("Unknown biological-boundary metric")
    if weighting not in {"group", "patch"}:
        raise ValueError("Biological-boundary weighting must be group or patch")
    result = {"scores": dict.fromkeys(selected), "unavailable": {}, "diagnostics": {}}
    if not selected:
        return result
    try:
        used = {
            key: np.asarray(split[key]) for key in ("train", "reference", "validation_geometry")
        }
        physical = {key: set(groups[rows]) for key, rows in used.items()}
        if any(a & b for a, b in combinations(physical.values(), 2)):
            raise ValueError("Biological-axis fitting and evaluation need disjoint physical groups")
        if any(np.any(labels[rows] < 0) for rows in used.values()):
            raise ValueError("Biological boundary requires permitted development labels")
        classes = np.unique(labels[used["train"]])
        if len(classes) < 2 or any(
            not np.array_equal(np.unique(labels[r]), classes) for r in used.values()
        ):
            raise ValueError("Every development partition must contain the same biological classes")
        sampled, weights, detail = {}, {}, {}
        for j, (key, rows) in enumerate(used.items()):
            for c in classes:
                candidates = rows[labels[rows] == c]
                if len(candidates) < 2:
                    raise ValueError(f"Insufficient patches in {key}/class {c}")
                chosen = sample_groups(
                    candidates,
                    groups,
                    min(settings["class_samples_per_class"], len(candidates)),
                    seed + 7901 + 101 * j + int(c),
                )
                x = np.asarray(features[chosen], dtype=np.float64)
                if not np.isfinite(x).all():
                    raise ValueError("Non-finite biological development features")
                sampled[key, c] = x
                weights[key, c] = (
                    biological_case_weights(groups[chosen])
                    if weighting == "group"
                    else np.full(len(chosen), 1.0 / len(chosen))
                )
                detail[f"{key}/class_{c}"] = {
                    "patches": len(chosen),
                    "groups": len(np.unique(groups[chosen])),
                    "sampled_rows_sha256": digest(chosen.tolist()),
                    "weight_tv_from_uniform": float(
                        0.5 * np.abs(weights[key, c] - 1.0 / len(chosen)).sum()
                    ),
                }
        means = {c: weights["train", c] @ sampled["train", c] for c in classes}
        origin = np.mean(list(means.values()), axis=0)
        axes, noise = biological_noise_directions(
            sampled, weights, means, classes, settings["epsilon"]
        )
        pairs = []
        for pair, (a, b) in enumerate(combinations(classes, 2)):
            contrast = means[a] - means[b]
            length = float(np.linalg.norm(contrast))
            if noise["zero_axes"][pair]:
                pairs.append({"classes": [int(a), int(b)], "margin": 0.0, "collapsed_axis": True})
                continue
            axis = axes[:, pair]
            moments = {}
            for key in ("reference", "validation_geometry"):
                for c in (a, b):
                    values = (sampled[key, c] - origin) @ axis
                    w = weights[key, c]
                    mu = float(w @ values)
                    sd = float(np.sqrt(w @ np.square(values - mu)))
                    moments[key, c] = (mu, sd)
            comparisons = []
            for da in ("reference", "validation_geometry"):
                for db in ("reference", "validation_geometry"):
                    ma, sa = moments[da, a]
                    mb, sb = moments[db, b]
                    gap = ma - mb
                    spread = max(sa + sb, settings["epsilon"] * length)
                    gamma = gap / spread
                    comparisons.append(
                        {
                            "class_a_domain": da,
                            "class_b_domain": db,
                            "gap": gap,
                            "spread": spread,
                            "standardized_gap": gamma,
                            "margin": float(gap / np.hypot(gap, spread)),
                        }
                    )
            worst = min(comparisons, key=lambda row: row["standardized_gap"])
            pairs.append(
                {
                    "classes": [int(a), int(b)],
                    "margin": worst["margin"],
                    "comparisons": comparisons,
                    "limiting_domains": [worst["class_a_domain"], worst["class_b_domain"]],
                }
            )
        result["scores"]["biological_boundary_margin"] = float(
            np.mean([p["margin"] for p in pairs])
        )
        result["diagnostics"] = {
            "estimator": "shared_biological_boundary_v1",
            "cells": detail,
            "class_pairs": pairs,
            "source_noise": noise,
            "equal_case_weights": weighting == "group",
            "target_inputs_used": False,
            "validation_outcome_used": False,
            "pca_or_kernel_used": False,
        }
    except ValueError as exc:
        result["unavailable"] = {name: str(exc) for name in selected}
    return result


def biological_boundary_aggregation_ablation(diagnostics):
    """Change ONLY aggregation of the four saved SBBM comparisons per class pair.

    S means source reference; V means validation geometry. All five controls
    retain the original source axis, covariance, samples, case weights, spread
    floor, bounded transform and equal class-pair averaging. In particular,
    validation_only does not fit a validation direction. within_min versus
    shared_min is the primary contrast: same minimum, cross-domain gaps absent
    versus present. within_mean averages bounded within-domain margins.

    This function accepts diagnostics only, so it cannot refit geometry or use
    target outcomes. Missing comparisons are an error, never approximated.
    """
    if diagnostics.get("estimator") != "shared_biological_boundary_v1":
        raise ValueError("Need original SBBM diagnostics")
    pairs = diagnostics.get("class_pairs", [])
    if not pairs:
        raise ValueError("Missing SBBM class pairs")
    names = ("source_only", "validation_only", "within_mean", "within_min", "shared_min")
    values = {name: [] for name in names}
    domains = ("reference", "validation_geometry")
    expected = {(a, b) for a in domains for b in domains}
    cross_limited = []
    for pair in pairs:
        if pair.get("collapsed_axis"):
            if pair["margin"] != 0:
                raise ValueError("Collapsed SBBM axis has a nonzero margin")
            for name in names:
                values[name].append(0.0)
            cross_limited.append(False)
            continue
        comparisons = pair.get("comparisons", [])
        cells = {(r["class_a_domain"], r["class_b_domain"]): r for r in comparisons}
        if len(comparisons) != 4 or set(cells) != expected:
            raise ValueError("Need exactly the four original SBBM comparisons")
        for row in comparisons:
            gap, spread, gamma, margin = [
                row[key] for key in ("gap", "spread", "standardized_gap", "margin")
            ]
            if not np.isfinite([gap, spread, gamma, margin]).all() or spread <= 0:
                raise ValueError("Invalid SBBM comparison")
            if not np.isclose(gamma, gap / spread, rtol=1e-12, atol=1e-12) or not np.isclose(
                margin, gap / np.hypot(gap, spread), rtol=1e-12, atol=1e-12
            ):
                raise ValueError("Inconsistent saved SBBM comparison")
        source, validation = (cells[d, d] for d in domains)
        within = min((source, validation), key=lambda r: r["standardized_gap"])
        shared = min(comparisons, key=lambda r: r["standardized_gap"])
        if not np.isclose(shared["margin"], pair["margin"], rtol=0, atol=1e-12):
            raise ValueError("Saved original SBBM margin is inconsistent")
        for name, value in zip(
            names,
            (
                source["margin"],
                validation["margin"],
                (source["margin"] + validation["margin"]) / 2,
                within["margin"],
                shared["margin"],
            ),
            strict=True,
        ):
            values[name].append(value)
        # Strict worsening; ties with a within-domain comparison are not counted.
        cross_limited.append(shared["standardized_gap"] < within["standardized_gap"])
    scores = {name: float(np.mean(margins)) for name, margins in values.items()}
    return {
        "scores": scores,
        "cross_limited_pair_fraction": float(np.mean(cross_limited)),
        "cross_domain_penalty": scores["within_min"] - scores["shared_min"],
    }


def biological_boundary_versions(settings):
    allowed = {
        "rank",
        "consensus_margin",
        "consensus_rank",
        "standardized",
        "overlap",
        "mcc",
        "crossfit_mcc",
        "radial_margin",
        "radial_mcc",
    }
    configured = settings.get("biological_boundary_versions", sorted(allowed))
    if (
        not isinstance(configured, list)
        or any(not isinstance(name, str) for name in configured)
        or len(set(configured)) != len(configured)
        or set(configured) - allowed
    ):
        raise ValueError("Use distinct supported biological_boundary_versions")
    return set(configured)


def biological_boundary_variant_catalog(settings):
    if not biological_boundary_catalog(settings):
        return {}
    versions = biological_boundary_versions(settings)
    descriptions = {
        "biological_boundary_rank": (
            "Worst within/cross-domain class-order concordance on source-defined biological "
            "axes; case-balanced, with each class scored against its closest competitor."
        ),
        "biological_boundary_consensus_margin": (
            "Shared biological boundary margin on source/validation consensus axes; "
            "independent source-reference/validation-outcome evaluation and class bottlenecks."
        ),
        "biological_boundary_consensus_rank": (
            "Worst class-order concordance on source/validation consensus biological axes; "
            "independent source-reference/validation-outcome cases and class bottlenecks."
        ),
    }
    return {
        name: {
            "family": "biological boundary robustness",
            "labels": "source train/reference + validation geometry/outcome"
            if "consensus" in name
            else "source train/reference + validation geometry",
            "direction": "higher_is_better",
            "definition": definition,
        }
        for name, definition in descriptions.items()
        if name.removeprefix("biological_boundary_") in versions
    }


def biological_order_concordance(positive, negative, positive_weights, negative_weights):
    """Case-weighted P(positive > negative), with half credit for exact ties."""
    order = np.argsort(negative, kind="stable")
    values = negative[order]
    cumulative = np.r_[0.0, np.cumsum(negative_weights[order])]
    left = np.searchsorted(values, positive, side="left")
    right = np.searchsorted(values, positive, side="right")
    return float(positive_weights @ (0.5 * (cumulative[left] + cumulative[right])))


def biological_class_bottleneck(pair_scores, classes):
    """Each biological class must remain distinct from every competing class."""
    return float(
        np.mean(
            [min(value for (a, b), value in pair_scores.items() if c in (a, b)) for c in classes]
        )
    )


def biological_boundary_variant_scores(
    features, labels, groups, split, probe, settings, seed, names=None
):
    """Prespecified SBBM extensions; original v1 remains independently cacheable.

    Consensus fitting pools equal source/V class means and within-cell noise,
    removing class-conditional centre offsets from covariance estimation. Its
    measurement cases (Sref, V-outcome) are disjoint from fitting (S-train,
    V-geometry). Rank versions replace moment approximations by exact weighted
    class-order probabilities. All extensions use per-class worst competitors.
    """
    catalog = biological_boundary_variant_catalog(settings)
    selected = set(catalog) if names is None else set(names)
    if not selected <= set(catalog):
        raise ValueError("Unknown biological-boundary variant")
    result = {"scores": dict.fromkeys(selected), "unavailable": {}, "diagnostics": {}}
    if not selected:
        return result
    need_consensus = any("consensus" in name for name in selected)
    keys = ["train", "reference", "validation_geometry"]
    if need_consensus:
        keys.append("validation_outcome")
    try:
        partitions = {key: np.asarray(split[key]) for key in keys}
        if any(set(groups[a]) & set(groups[b]) for a, b in combinations(partitions.values(), 2)):
            raise ValueError("Biological fitting and evaluation require disjoint physical groups")
        if any(np.any(labels[rows] < 0) for rows in partitions.values()):
            raise ValueError("Biological variants require permitted development labels")
        classes = np.unique(labels[partitions["train"]])
        if len(classes) < 2 or any(
            not np.array_equal(np.unique(labels[rows]), classes) for rows in partitions.values()
        ):
            raise ValueError("All used development partitions must contain every biological class")
        sampled, weights, means, counts = {}, {}, {}, {}
        for j, (key, rows) in enumerate(partitions.items()):
            for c in classes:
                candidates = rows[labels[rows] == c]
                if len(candidates) < 2:
                    raise ValueError(f"Insufficient patches in {key}/class {c}")
                chosen = sample_groups(
                    candidates,
                    groups,
                    min(settings["class_samples_per_class"], len(candidates)),
                    seed + 7901 + 101 * j + int(c),
                )
                x = np.asarray(features[chosen], dtype=np.float64)
                if not np.isfinite(x).all():
                    raise ValueError("Non-finite biological development features")
                sampled[key, c] = x
                weights[key, c] = biological_case_weights(groups[chosen])
                means[key, c] = weights[key, c] @ x
                counts[f"{key}/class_{c}"] = {
                    "patches": len(chosen),
                    "groups": len(np.unique(groups[chosen])),
                }
        for consensus in (False, True):
            chosen_names = {name for name in selected if ("consensus" in name) == consensus}
            if not chosen_names:
                continue
            fitting = ["train", "validation_geometry"] if consensus else ["train"]
            validation = "validation_outcome" if consensus else "validation_geometry"
            pooled_means = {c: np.mean([means[key, c] for key in fitting], axis=0) for c in classes}
            fit_samples, fit_weights = {}, {}
            for c in classes:
                fit_samples["train", c] = np.concatenate(
                    [sampled[key, c] - means[key, c] + pooled_means[c] for key in fitting]
                )
                fit_weights["train", c] = np.concatenate(
                    [weights[key, c] / len(fitting) for key in fitting]
                )
            axes, noise = biological_noise_directions(
                fit_samples, fit_weights, pooled_means, classes, settings["epsilon"]
            )
            origin = np.mean(list(pooled_means.values()), axis=0)
            moment_scores, rank_scores, pair_details = {}, {}, []
            for pair, (a, b) in enumerate(combinations(classes, 2)):
                if noise["zero_axes"][pair]:
                    moment_scores[a, b] = rank_scores[a, b] = 0.0
                    pair_details.append({"classes": [int(a), int(b)], "collapsed_axis": True})
                    continue
                projected = {
                    (key, c): (sampled[key, c] - origin) @ axes[:, pair]
                    for key in ("reference", validation)
                    for c in (a, b)
                }
                length = float(np.linalg.norm(pooled_means[a] - pooled_means[b]))
                moments = {}
                for cell, values in projected.items():
                    mu = float(weights[cell] @ values)
                    moments[cell] = mu, float(np.sqrt(weights[cell] @ np.square(values - mu)))
                comparisons = []
                for da in ("reference", validation):
                    for db in ("reference", validation):
                        ma, sa = moments[da, a]
                        mb, sb = moments[db, b]
                        gap = ma - mb
                        spread = max(sa + sb, settings["epsilon"] * length)
                        rank = (
                            2
                            * biological_order_concordance(
                                projected[da, a], projected[db, b], weights[da, a], weights[db, b]
                            )
                            - 1
                        )
                        comparisons.append(
                            {
                                "class_a_domain": da,
                                "class_b_domain": db,
                                "margin": float(gap / np.hypot(gap, spread)),
                                "rank_margin": float(np.clip(rank, -1, 1)),
                            }
                        )
                moment_scores[a, b] = min(row["margin"] for row in comparisons)
                rank_scores[a, b] = min(row["rank_margin"] for row in comparisons)
                pair_details.append(
                    {
                        "classes": [int(a), int(b)],
                        "comparisons": comparisons,
                        "margin": moment_scores[a, b],
                        "rank_margin": rank_scores[a, b],
                    }
                )
            for name in chosen_names:
                values = rank_scores if name.endswith("rank") else moment_scores
                result["scores"][name] = biological_class_bottleneck(values, classes)
            result["diagnostics"]["consensus" if consensus else "source_axes"] = {
                "fitting_partitions": fitting,
                "evaluation_partitions": ["reference", validation],
                "source_noise": noise,
                "class_pairs": pair_details,
            }
        result["diagnostics"].update(
            estimator="shared_biological_boundary_extensions_v1",
            cells=counts,
            equal_case_weights=True,
            target_inputs_used=False,
            pca_or_kernel_used=False,
        )
    except ValueError as exc:
        result["scores"] = dict.fromkeys(selected)
        result["unavailable"] = {name: str(exc) for name in selected}
    return result


def biological_standardized_boundary_catalog(settings):
    if not biological_boundary_catalog(settings):
        return {}
    if "standardized" not in biological_boundary_versions(settings):
        return {}
    return {
        "biological_boundary_standardized": {
            "family": "biological boundary robustness",
            "labels": "source train/reference + validation geometry",
            "direction": "higher_is_better",
            "definition": (
                "Original SBBM after case/class-balanced source-only feature standardization; "
                "source correlation-noise normalization and independent "
                "shared-boundary measurement."
            ),
        }
    }


def biological_standardized_boundary_scores(
    features, labels, groups, split, probe, settings, seed, names=None
):
    """Change only v1's source noise geometry; preserve its measurement and pooling.

    Standard deviations use exactly v1's sampled source-train cases, with equal
    class/case mass. Standardization is lazy, so target, source-ID and V-outcome
    features are never read. This removes feature-unit sensitivity of isotropic
    shrinkage; unlike v1, it is not invariant to arbitrary feature rotations.
    """
    catalog = biological_standardized_boundary_catalog(settings)
    selected = set(catalog) if names is None else set(names)
    if not selected <= set(catalog):
        raise ValueError("Unknown source-standardized biological-boundary metric")
    if not selected:
        return {"scores": {}, "unavailable": {}, "diagnostics": {}}
    name = "biological_boundary_standardized"
    try:
        train = np.asarray(split["train"])
        if np.any(labels[train] < 0):
            raise ValueError("Source feature units require permitted source labels")
        classes = np.unique(labels[train])
        values, weights = [], []
        for c in classes:
            rows = train[labels[train] == c]
            chosen = sample_groups(
                rows,
                groups,
                min(settings["class_samples_per_class"], len(rows)),
                seed + 7901 + int(c),
            )
            values.append(np.asarray(features[chosen], dtype=np.float64))
            weights.append(biological_case_weights(groups[chosen]) / len(classes))
        x, w = np.concatenate(values), np.concatenate(weights)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite source features cannot define feature units")
        centre = w @ x
        scale = np.sqrt(w @ np.square(x - centre))
        constant = scale == 0
        scale[constant] = 1.0

        class SourceFeatureUnits:
            def __getitem__(self, rows):
                return np.asarray(features[rows], dtype=np.float64) / scale

        measured = biological_boundary_scores(
            SourceFeatureUnits(),
            labels,
            groups,
            split,
            probe,
            settings,
            seed,
            names={"biological_boundary_margin"},
        )
        old_name = "biological_boundary_margin"
        reason = measured["unavailable"].get(old_name)
        return {
            "scores": {name: measured["scores"][old_name]},
            "unavailable": {name: reason} if reason else {},
            "diagnostics": {
                **measured["diagnostics"],
                "estimator": "source_standardized_sbbm_v1",
                "source_feature_standardization": True,
                "constant_source_features": int(constant.sum()),
                "source_scale_range": [float(scale.min()), float(scale.max())],
            },
        }
    except ValueError as exc:
        return {"scores": {name: None}, "unavailable": {name: str(exc)}, "diagnostics": {}}


def biological_boundary_overlap_catalog(settings):
    if not biological_boundary_catalog(settings):
        return {}
    descriptions = {
        "overlap": "Maximum shared-threshold worst cross-domain Youden separation.",
        "mcc": "Maximum shared-threshold worst cross-domain balanced binary MCC.",
        "crossfit_mcc": (
            "Two-fold physical-case cross-fitted shared-threshold worst cross-domain "
            "balanced binary MCC. Threshold fitting and assessment use disjoint cases."
        ),
    }
    return {
        "biological_boundary_" + version: {
            "family": "biological boundary robustness",
            "labels": "source train/reference + validation geometry",
            "direction": "higher_is_better",
            "definition": description
            + (" Source-only noise-normalized axes; equal case/class mass."),
        }
        for version, description in descriptions.items()
        if version in biological_boundary_versions(settings)
    }


def biological_threshold_curve(cells, cell_weights, thresholds, criterion):
    """All four class/domain combinations evaluated at the SAME threshold.

    Class a lies above the threshold. Binary MCC assumes equal class priors;
    it is a pairwise geometry score, not predicted multiclass/target MCC.
    Ordinary minimax discrimination/ROC tools underlie this construction.
    """
    survival = {}
    for key, values in cells.items():
        order = np.argsort(values, kind="stable")
        cumulative = np.r_[0.0, np.cumsum(cell_weights[key][order])]
        survival[key] = np.clip(
            1 - cumulative[np.searchsorted(values[order], thresholds, side="left")], 0, 1
        )
    curves = []
    for da in ("reference", "validation_geometry"):
        for db in ("reference", "validation_geometry"):
            tpr, fpr = survival[da, 0], survival[db, 1]
            difference = tpr - fpr
            if criterion == "mcc":
                denominator = np.sqrt((tpr + fpr) * (2 - tpr - fpr))
                difference = np.divide(
                    difference,
                    denominator,
                    out=np.zeros_like(difference),
                    where=denominator > 1e-12,
                )
            curves.append(difference)
    return np.min(curves, axis=0)


def biological_boundary_overlap_scores(
    features, labels, groups, split, probe, settings, seed, names=None
):
    """Distributional shared-boundary refinements; no target or V-outcome inputs.

    The non-cross-fitted versions describe empirical geometric separability and
    can be optimistic. Cross-fitting assesses independently selected thresholds.
    It does not refit the downstream probe, and offers no unseen-centre guarantee.
    """
    catalog = biological_boundary_overlap_catalog(settings)
    selected = set(catalog) if names is None else set(names)
    if not selected <= set(catalog):
        raise ValueError("Unknown shared-boundary overlap metric")
    result = {"scores": dict.fromkeys(selected), "unavailable": {}, "diagnostics": {}}
    if not selected:
        return result
    try:
        used = {
            key: np.asarray(split[key]) for key in ("train", "reference", "validation_geometry")
        }
        if any(set(groups[a]) & set(groups[b]) for a, b in combinations(used.values(), 2)):
            raise ValueError("Biological fitting and evaluation require disjoint physical groups")
        classes = np.unique(labels[used["train"]])
        if (
            len(classes) < 2
            or classes.min() < 0
            or any(not np.array_equal(np.unique(labels[r]), classes) for r in used.values())
        ):
            raise ValueError("Every permitted partition must contain the same biological classes")
        sampled, weights, cases = {}, {}, {}
        for j, (key, rows) in enumerate(used.items()):
            for c in classes:
                candidates = rows[labels[rows] == c]
                chosen = sample_groups(
                    candidates,
                    groups,
                    min(settings["class_samples_per_class"], len(candidates)),
                    seed + 7901 + 101 * j + int(c),
                )
                sampled[key, c] = np.asarray(features[chosen], dtype=np.float64)
                if len(chosen) < 2 or not np.isfinite(sampled[key, c]).all():
                    raise ValueError("Insufficient or non-finite biological features")
                cases[key, c] = groups[chosen]
                weights[key, c] = biological_case_weights(groups[chosen])
        means = {c: weights["train", c] @ sampled["train", c] for c in classes}
        axes, noise = biological_noise_directions(
            sampled, weights, means, classes, settings["epsilon"]
        )
        # Assign folds by physical case across ALL classes, not separately per cell.
        fold_map = {}
        need_folds = "biological_boundary_crossfit_mcc" in selected
        for j, key in enumerate(("reference", "validation_geometry") if need_folds else ()):
            all_cases = np.concatenate([cases[key, c] for c in classes])
            all_labels = np.concatenate([np.full(len(cases[key, c]), c) for c in classes])
            if len(np.unique(all_cases)) < 2:
                result["unavailable"]["biological_boundary_crossfit_mcc"] = (
                    "Cross-fitting needs at least two physical cases per development domain"
                )
                continue
            splitter = StratifiedGroupKFold(2, shuffle=True, random_state=seed + 9103 + j)
            for fold, (_, held) in enumerate(splitter.split(all_labels, all_labels, all_cases)):
                fold_map.update({g: fold for g in all_cases[held]})
        pair_scores = {name: [] for name in selected}
        details = []
        for p, (a, b) in enumerate(combinations(classes, 2)):
            projected = {
                (key, index): sampled[key, c] @ axes[:, p]
                for key in ("reference", "validation_geometry")
                for index, c in enumerate((a, b))
            }
            cell_weights = {
                (key, index): weights[key, c]
                for key in ("reference", "validation_geometry")
                for index, c in enumerate((a, b))
            }
            thresholds = np.r_[np.unique(np.concatenate(list(projected.values()))), np.inf]
            detail = {"classes": [int(a), int(b)]}
            for name in selected:
                if name in result["unavailable"]:
                    continue
                criterion = "overlap" if name.endswith("_overlap") else "mcc"
                if not name.endswith("crossfit_mcc"):
                    curve = biological_threshold_curve(
                        projected, cell_weights, thresholds, criterion
                    )
                    value = float(curve.max())
                else:
                    halves = []
                    valid = True
                    for fold in (0, 1):
                        fit, test, fw, tw = {}, {}, {}, {}
                        for key, index in projected:
                            c = (a, b)[index]
                            mask = np.array([fold_map[g] == fold for g in cases[key, c]])
                            if not mask.any() or mask.all():
                                valid = False
                                break
                            fit[key, index], test[key, index] = (
                                projected[key, index][mask],
                                projected[key, index][~mask],
                            )
                            fw[key, index] = biological_case_weights(cases[key, c][mask])
                            tw[key, index] = biological_case_weights(cases[key, c][~mask])
                        if not valid:
                            break
                        values = np.unique(np.concatenate(list(fit.values())))
                        # Midpoints avoid systematically favoring one class at exact sample ties.
                        candidates = np.r_[-np.inf, values[:-1] / 2 + values[1:] / 2, np.inf]
                        curve = biological_threshold_curve(fit, fw, candidates, "mcc")
                        optima = np.flatnonzero(np.isclose(curve, curve.max(), atol=1e-12, rtol=0))
                        threshold = candidates[optima[len(optima) // 2]]
                        halves.append(
                            float(
                                biological_threshold_curve(test, tw, np.array([threshold]), "mcc")[
                                    0
                                ]
                            )
                        )
                    if not valid:
                        result["unavailable"][name] = (
                            "Both case folds required in each class/domain"
                        )
                        continue
                    value = float(np.mean(halves))
                pair_scores[name].append(value)
                detail[name] = value
            details.append(detail)
        result["scores"] = {
            name: float(np.mean(v)) if name not in result["unavailable"] else None
            for name, v in pair_scores.items()
        }
        result["diagnostics"] = {
            "estimator": "shared_biological_boundary_overlap_v1",
            "class_pairs": details,
            "source_noise": noise,
            "target_inputs_used": False,
            "validation_outcome_used": False,
            "equal_case_weights": True,
            "balanced_pair_priors": True,
        }
    except ValueError as exc:
        result["unavailable"] = dict.fromkeys(selected, str(exc))
    return result


def biological_radial_boundary_catalog(settings):
    if not biological_boundary_catalog(settings):
        return {}
    return {
        "biological_boundary_" + version: {
            "family": "biological boundary robustness",
            "labels": "source train/reference + validation geometry",
            "direction": "higher_is_better",
            "definition": (
                "Source-only radial winsorization around case-weighted geometric class medians "
                "before biological-axis fitting; source-reference/validation distributions "
                "remain unchanged. "
                + (
                    "Shared balanced pairwise MCC envelope."
                    if version == "radial_mcc"
                    else "Original moment envelope."
                )
            ),
        }
        for version in ("radial_margin", "radial_mcc")
        if version in biological_boundary_versions(settings)
    }


def biological_radial_cap(values, weights, epsilon):
    """Rotation-equivariant robust source fit; median radius + 3 scaled MAD.

    Geometric medians and radial winsorization are established robust statistics,
    not mathematical novelties of the proposed robustness score. Cases retain
    equal total mass. Measurement distributions are never winsorized.
    """

    def weighted_median(x):
        order = np.argsort(x, kind="stable")
        return float(x[order[np.searchsorted(np.cumsum(weights[order]), 0.5)]])

    center = weights @ values
    scale = float(np.sqrt(weights @ np.square(np.linalg.norm(values - center, axis=1))))
    if scale == 0:
        return values.copy(), {
            "source_winsorized_case_weight": 0.0,
            "source_radius_cutoff": 0.0,
        }
    floor = max(epsilon * scale, np.finfo(float).tiny)
    for _ in range(200):
        distance = np.maximum(np.linalg.norm(values - center, axis=1), floor)
        influence = weights / distance
        influence /= influence.sum()
        updated = influence @ values
        if np.linalg.norm(updated - center) <= floor:
            center = updated
            break
        center = updated
    radius = np.linalg.norm(values - center, axis=1)
    median = weighted_median(radius)
    cutoff = median + 3 * 1.4826 * weighted_median(np.abs(radius - median))
    factors = np.minimum(1.0, cutoff / np.maximum(radius, floor))
    return center + (values - center) * factors[:, None], {
        "source_winsorized_case_weight": float(weights @ (radius > cutoff)),
        "source_radius_cutoff": cutoff,
    }


def biological_radial_boundary_scores(
    features, labels, groups, split, probe, settings, seed, names=None
):
    catalog = biological_radial_boundary_catalog(settings)
    selected = set(catalog) if names is None else set(names)
    if not selected <= set(catalog):
        raise ValueError("Unknown radial biological-boundary metric")
    result = {"scores": dict.fromkeys(selected), "unavailable": {}, "diagnostics": {}}
    if not selected:
        return result
    try:
        rows = np.asarray(split["train"])
        if np.any(labels[rows] < 0):
            raise ValueError("Source labels are required for robust biological fitting")
        replacements, detail = {}, {}
        for c in np.unique(labels[rows]):
            candidates = rows[labels[rows] == c]
            chosen = sample_groups(
                candidates,
                groups,
                min(settings["class_samples_per_class"], len(candidates)),
                seed + 7901 + int(c),
            )
            x = np.asarray(features[chosen], dtype=np.float64)
            if not np.isfinite(x).all():
                raise ValueError("Non-finite source features")
            capped, diagnostics = biological_radial_cap(
                x, biological_case_weights(groups[chosen]), settings["epsilon"]
            )
            replacements.update(zip(chosen.tolist(), capped, strict=True))
            detail[str(c)] = diagnostics

        class SourceRobustFeatures:
            def __getitem__(self, indices):
                values = np.asarray(features[indices], dtype=np.float64).copy()
                for i, index in enumerate(indices):
                    if int(index) in replacements:
                        values[i] = replacements[int(index)]
                return values

        view = SourceRobustFeatures()
        mapped_settings = {**settings, "biological_boundary_versions": ["mcc"]}
        for name in selected:
            original = (
                "biological_boundary_mcc"
                if name.endswith("_mcc")
                else ("biological_boundary_margin")
            )
            function = (
                biological_boundary_overlap_scores
                if name.endswith("_mcc")
                else (biological_boundary_scores)
            )
            measured = function(
                view, labels, groups, split, probe, mapped_settings, seed, names={original}
            )
            result["scores"][name] = measured["scores"][original]
            if original in measured["unavailable"]:
                result["unavailable"][name] = measured["unavailable"][original]
        result["diagnostics"] = {
            "estimator": "source_radial_biological_boundary_v1",
            "source_classes": detail,
            "target_inputs_used": False,
            "validation_outcome_used": False,
            "source_reference_and_validation_winsorized": False,
        }
    except ValueError as exc:
        result["unavailable"] = dict.fromkeys(selected, str(exc))
    return result


def metric_catalog(settings):
    """Information budgets and definitions are exported alongside every run."""
    catalog = {}

    def add(names, family, labels, definition):
        for name in names.split():
            catalog[name] = {
                "family": family,
                "labels": labels,
                "definition": definition,
                "direction": "higher_is_better",
            }

    add(
        "validation_mcc source_reference_mcc",
        "performance baseline",
        "source / validation",
        "MCC of the frozen source classifier on the named held-out subset.",
    )
    add(
        (
            "source_fisher source_fisher_regularized validation_fisher "
            "validation_fisher_regularized minimum_domain_fisher source_silhouette "
            "validation_silhouette pooled_biology_silhouette"
        ),
        "class separation",
        "source train + validation geometry",
        "Class-balanced biological separation; see README for estimator definitions.",
    )
    add(
        "negative_domain_silhouette",
        "domain separation",
        "A/V biological labels for sampling; domain IDs",
        "Negative silhouette of source-vs-validation domain IDs on balanced class samples.",
    )
    add(
        (
            "negative_class_mmd_mean negative_class_mmd_worst "
            "negative_class_frechet_mean negative_class_frechet_worst "
            "negative_class_centroid_shift"
        ),
        "class alignment",
        "source train + validation geometry",
        "Negative macro/worst same-class source-validation shift; shared source kernel for MMD.",
    )
    add(
        "draft_centroid_sdr_mean draft_centroid_sdr_worst draft_mmd_sdr class_direction_alignment",
        "draft class geometry",
        "source train + validation geometry",
        "Separation relative to same-class domain shift, or alignment of class-difference vectors.",
    )
    add(
        "validation_nearest_centroid_mcc validation_knn_mcc",
        "geometry classifier",
        "source train + validation outcome",
        "Source biological prototypes/neighbours predict V.",
    )
    add(
        "joint_probe_mcc negative_joint_probe_error",
        "draft joint-error proxy",
        "source train + validation geometry; reference/outcome for scoring",
        "Auxiliary joint classifier; mean MCC or negative summed domain error on held-out rows.",
    )
    add(
        (
            "target_confidence negative_target_entropy target_margin_mean "
            "target_margin_q10 target_prediction_mutual_information target_snd "
            "target_prototype_margin target_prototype_agreement "
            "target_knn_agreement"
        ),
        "target prediction / geometry",
        "source classifier/prototypes; no target labels",
        "Target-only uncertainty, neighbourhood density, or agreement with source geometry.",
    )
    add(
        " ".join(VALIDATION_PREDICTION_METRICS),
        "validation prediction / geometry",
        "none; frozen source classifier evaluated on validation outcome embeddings",
        (
            "Validation versions of confidence, negative entropy, mean/lower-decile"
            " probability margin, prediction mutual information and SND; no target "
            "inputs or validation labels."
        ),
    )
    add(
        "importance_weighted_validation_mcc",
        "target-weighted validation",
        "validation outcome; domain IDs on validation geometry + target",
        "Validation MCC from a clipped density-ratio-weighted confusion matrix; not exact DEV.",
    )
    add(
        "negative_mmd_sv negative_frechet_sv negative_sliced_wasserstein_sv",
        "validation distribution shift",
        "none",
        "Negative source-reference to whole-V distance.",
    )
    add(
        (
            "negative_mmd_st negative_frechet_st negative_sliced_wasserstein_st "
            "negative_proxy_a_distance_st negative_confidence_decrease "
            "negative_entropy_increase negative_probability_shift negative_sdr_risk"
            " pathorob_ri"
        ),
        "existing criterion",
        "same budget as original experiment",
        "Frozen original metric, reoriented as a selection score. RI uses A-reference/V geometry.",
    )
    add(
        "source_fisher_over_target_mmd minimum_fisher_over_target_mmd negative_relative_target_mmd",
        "separation / shift",
        "source + validation geometry; unlabeled target",
        "Fisher/MMD ratio, or negative MMD(S,T)/MMD(S,V); empirical criteria, not error bounds.",
    )
    for weight in settings["mmd_weights"]:
        tag = weight_tag(weight)
        add(
            f"validation_mcc_minus_target_mmd_w{tag} validation_mcc_minus_extra_mmd_w{tag}",
            "fixed combination",
            "validation outcome; unlabeled source/target distances",
            f"MCC(V) - {float(weight):g} * MMD(S,T), or subtract MMD(S,T)-MMD(S,V). "
            "Weight is fixed in configuration, never selected on target outcomes.",
        )
    catalog.update(variant_catalog(settings))
    catalog.update(literature_catalog(settings))
    catalog.update(advanced_catalog(settings))
    catalog.update(biological_boundary_catalog(settings))
    catalog.update(biological_boundary_variant_catalog(settings))
    catalog.update(biological_standardized_boundary_catalog(settings))
    catalog.update(biological_boundary_overlap_catalog(settings))
    catalog.update(biological_radial_boundary_catalog(settings))
    catalog["pathorob_ri"] = {
        "family": "representation robustness",
        "labels": "source train/reference + validation geometry; centre and physical-group IDs",
        "direction": "higher_is_better",
        "estimator": "pathorob_balanced_v1",
        "definition": (
            "Pooled SO/(SO+OS) on balanced class-centre cells, with case exclusion, all "
            "anchors and a shared median biological-kNN-optimal k; paired 2x2 for TCGA."
        ),
    }
    return catalog


def pathorob_options(settings):
    options = {"max_patches_per_cell": None, **settings.get("pathorob", {})}
    if set(options) != {"max_patches_per_cell"}:
        raise ValueError("Unknown PathoROB setting")
    limit = options["max_patches_per_cell"]
    if limit is not None and (type(limit) is not int or limit < 2):
        raise ValueError("PathoROB max_patches_per_cell must be null or an integer >=2")
    return options


def pathorob_reference(labels, centres, groups, split, classes, settings, seed, cohort):
    """Balanced permitted development data; panel membership never depends on encoder outputs.

    Camelyon uses all eligible development centre pairs. TCGA uses all eligible 2-class/2-centre
    quartets in the available cohort, not the original unavailable 94 quartets.
    Tolkach excludes the pooled TCGA cohort. Other tasks use a balanced full grid.
    """
    options = pathorob_options(settings)
    rows = np.sort(
        np.concatenate([split[k] for k in ("train", "reference", "validation_geometry")])
    )
    if np.any(labels[rows] < 0):
        raise PermissionError("PathoROB requires permitted development labels")
    if cohort == "tolkach_esca":
        rows = rows[np.array(["TCGA" not in str(d).upper() for d in centres[rows]])]
    domains = np.unique(centres[rows])
    if len(domains) < 2:
        raise ValueError("PathoROB needs at least two permitted, non-pooled centres")
    cells = {
        (d, c): rows[(centres[rows] == d) & (labels[rows] == c)]
        for d in domains
        for c in range(classes)
    }
    if cohort.startswith("tcga") or cohort == "camelyon":
        specifications = [
            (ds, cs) for ds in combinations(domains, 2) for cs in combinations(range(classes), 2)
        ]
        mode = "paired_2x2"
    else:
        specifications = [(tuple(domains), tuple(range(classes)))]
        mode = "balanced_full_grid"
    valid, excluded = [], []
    for ds, cs in specifications:
        missing = [(str(d), int(c)) for d in ds for c in cs if len(cells[d, c]) < 2]
        if missing:
            excluded.append(
                {"centres": list(ds), "classes": list(cs), "insufficient_cells": missing}
            )
        else:
            valid.append((ds, cs))
    if not valid:
        raise ValueError("No balanced PathoROB panel has >=2 patches in every class-centre cell")
    # A common cell count gives each paired quartet equal sample weight, as in
    # the paper's TCGA 2x2 dataset (300 patches in each cell of each quartet).
    count = min(len(cells[d, c]) for ds, cs in valid for d in ds for c in cs)
    if options["max_patches_per_cell"] is not None:
        count = min(count, options["max_patches_per_cell"])
    sampled = {}
    for index, (key, cell) in enumerate(cells.items()):
        if len(cell) >= count:
            sampled[key] = sample_groups(cell, groups, count, seed + 1701 + index)
    panels, details = [], []
    for ds, cs in valid:
        panel = np.concatenate([sampled[d, c] for d in ds for c in cs])
        panels.append(panel)
        details.append({"centres": list(ds), "classes": list(cs), "patches_per_cell": count})
    available = min(len(p) - np.unique(groups[p], return_counts=True)[1].max() for p in panels)
    # Same search grid as the official PathoROB implementation. Constrain it
    # using only group counts, before reading any model's features or outcomes.
    maximum = 1200 if cohort.startswith("tcga") else 1000 if cohort == "tolkach_esca" else 600
    candidates = np.array([k for k in [1, 3, 5, 7, 9, *range(11, maximum, 10)] if k <= available])
    if not len(candidates):
        raise ValueError("No case-disjoint PathoROB neighbours available")
    return (
        panels,
        candidates,
        {
            "mode": mode,
            "panels": details,
            "excluded_panels": excluded,
            "patches_per_cell": count,
            "reference_rows": [p.tolist() for p in panels],
            "source_partitions": ["train", "reference"],
            "validation_partition": "validation_geometry",
            "pooled_tcga_excluded": cohort == "tolkach_esca",
            "max_patches_per_cell": options["max_patches_per_cell"],
        },
    )


def pathorob_neighbours(distance, k):
    """Exact stable top-k, including deterministic ties at the kth boundary.

    Sorting every potential neighbour dominates large full-anchor cohorts.
    Partition for the boundary, then sort only the selected neighbours. This
    gives the same result as stable argsort of each complete distance row.
    """
    thresholds = np.partition(distance, k - 1, axis=1)[:, k - 1]
    if not np.isfinite(thresholds).all():
        raise ValueError("Insufficient case-disjoint neighbours")
    nearest = np.empty((len(distance), k), dtype=np.int64)
    for i, (row, threshold) in enumerate(zip(distance, thresholds, strict=True)):
        closer = np.flatnonzero(row < threshold)
        tied = np.flatnonzero(row == threshold)[: k - len(closer)]
        selected = np.concatenate([closer, tied])
        nearest[i] = selected[np.lexsort((selected, row[selected]))]
    return nearest


def pathorob_curves(features, labels, centres, groups, panels, candidates):
    """Exact leave-one-physical-group-out neighbours; no PCA or anchor subsampling."""
    maximum = int(candidates[-1])
    so, os = np.zeros(maximum, dtype=np.int64), np.zeros(maximum, dtype=np.int64)
    accuracies = []
    for rows in panels:
        values = unit(features[rows])
        truth, domains, cases = labels[rows], centres[rows], groups[rows]
        correct = np.zeros(len(candidates))
        for start in range(0, len(rows), 64):
            stop = min(start + 64, len(rows))
            distance = np.maximum(0, 1 - values[start:stop] @ values.T)
            distance[cases[start:stop, None] == cases[None, :]] = np.inf
            nearest = pathorob_neighbours(distance, maximum)
            biology = truth[nearest] == truth[start:stop, None]
            confounder = domains[nearest] == domains[start:stop, None]
            so += np.cumsum(biology & ~confounder, axis=1).sum(0)
            os += np.cumsum(~biology & confounder, axis=1).sum(0)
            # Balanced cells imply equal class counts, so mean accuracy equals
            # balanced accuracy in each panel. Ties use the lowest class ID.
            classes = np.unique(truth)
            votes = np.array(
                [np.cumsum(truth[nearest] == c, axis=1)[:, candidates - 1] for c in classes]
            )
            predicted = classes[votes.argmax(0)]
            correct += (predicted == truth[start:stop, None]).sum(0)
        accuracies.append(correct / len(rows))
    return so, os, np.mean(accuracies, axis=0)


def pathorob_scores(
    features_by_model, labels, centres, groups, split, classes, settings, seed, cohort=""
):
    """One common k across encoders, chosen only from permitted biological labels.

    This is the paper's k-selection procedure reapplied to the available A/V
    cohort and current encoder panel, not its published full-cohort k constants.
    """
    check_label_budget(labels, groups, split)
    results = {
        model: {"scores": {"pathorob_ri": None}, "unavailable": {}, "diagnostics": {}}
        for model in features_by_model
    }
    try:
        if centres is None or np.asarray(centres).shape != labels.shape:
            raise ValueError("Aligned centre IDs are required for PathoROB")
        centres = np.asarray(centres)
        panels, candidates, detail = pathorob_reference(
            labels, centres, groups, split, classes, settings, seed, cohort
        )
    except ValueError as exc:
        for result in results.values():
            result["unavailable"]["pathorob_ri"] = str(exc)
        return results
    curves, optimal = {}, {}
    failures = {}
    for model, features in features_by_model.items():
        try:
            logging.getLogger(__name__).info(
                "Balanced RI %s/%s: %d panels, %d anchors",
                cohort,
                model,
                len(panels),
                sum(map(len, panels)),
            )
            so, os, accuracy = pathorob_curves(
                features, labels, centres, groups, panels, candidates
            )
            curves[model] = (so, os, accuracy)
            optimal[model] = int(candidates[np.argmax(accuracy)])
        except (ValueError, np.linalg.LinAlgError) as exc:
            failures[model] = str(exc)
    # Dropping a failed encoder would change k for every other encoder. Mark
    # the whole panel unavailable instead of silently changing the comparison.
    if failures:
        for result in results.values():
            result["unavailable"]["pathorob_ri"] = f"Incomplete RI encoder panel: {failures}"
        return results
    shared_k = int(np.median(list(optimal.values())))
    for model, (so, os, accuracy) in curves.items():
        denominator = int(so[shared_k - 1] + os[shared_k - 1])
        result = results[model]
        if denominator:
            result["scores"]["pathorob_ri"] = float(so[shared_k - 1] / denominator)
        else:
            result["unavailable"]["pathorob_ri"] = "No SO/OS neighbours at the shared k"
        result["diagnostics"] = {
            **detail,
            "estimator": "pathorob_balanced_v1",
            "k": shared_k,
            "k_candidates": candidates.tolist(),
            "model_optimal_k": optimal,
            "balanced_accuracy_curve": accuracy.tolist(),
            "so": int(so[shared_k - 1]),
            "os": int(os[shared_k - 1]),
            "anchors": sum(map(len, panels)),
            "all_selected_rows_are_anchors": True,
            "target_inputs_used": False,
        }
    return results


def class_sample(indices, labels, groups, classes, limit, seed):
    parts = []
    for label in range(classes):
        rows = indices[labels[indices] == label]
        if len(rows) < 2:
            raise ValueError(f"Class {label} needs at least two geometry patches")
        parts.append(sample_groups(rows, groups, min(limit, len(rows)), seed + label))
    return np.concatenate(parts)


def class_silhouette(x, labels, classes):
    values = silhouette_samples(x, labels, metric="euclidean")
    return float(np.mean([values[labels == c].mean() for c in range(classes)]))


def regularized_fisher(x, labels, classes, epsilon, ridge):
    """Class-balanced tr((Sw + ridge I)^-1 Sb), using biased within scatter."""
    means = np.array([x[labels == c].mean(0) for c in range(classes)])
    centered = means - means.mean(0)
    between = centered.T @ centered / classes
    within = np.zeros_like(between)
    for c in range(classes):
        residual = x[labels == c] - means[c]
        within += residual.T @ residual / (classes * len(residual))
    scale = max(float(np.trace(within) / x.shape[1]), epsilon)
    return float(np.trace(np.linalg.solve(within + ridge * scale * np.eye(x.shape[1]), between)))


def fixed_kernel_mmd(x, y, bandwidth, epsilon):
    """Biased multiscale MMD squared, sharing the SAME kernel across classes."""
    xx, yy, xy = (
        cdist(x, x, "sqeuclidean"),
        cdist(y, y, "sqeuclidean"),
        cdist(x, y, "sqeuclidean"),
    )
    result = []
    for multiplier in (0.5, 1.0, 2.0):
        denominator = 2 * max(bandwidth * multiplier**2, epsilon)
        result.append(
            np.exp(-xx / denominator).mean()
            + np.exp(-yy / denominator).mean()
            - 2 * np.exp(-xy / denominator).mean()
        )
    return max(0.0, float(np.mean(result)))


def class_geometry(x, ys, v, yv, classes, settings):
    """The class-conditional quantities from schema_drift.pdf, generalized to C classes."""
    eps = settings["epsilon"]
    source_means = np.array([x[ys == c].mean(0) for c in range(classes)])
    validation_means = np.array([v[yv == c].mean(0) for c in range(classes)])
    shift = np.linalg.norm(source_means - validation_means, axis=1)
    _, bandwidth = mmd(x, x, eps)
    conditional_mmd, conditional_fd = ([], [])
    for c in range(classes):
        a, b = (x[ys == c], v[yv == c])
        conditional_mmd.append(fixed_kernel_mmd(a, b, bandwidth, eps))
        conditional_fd.append(frechet(a, b))
    ratios, directions, source_separations, validation_separations = ([], [], [], [])
    for a, b in combinations(range(classes), 2):
        ds = source_means[a] - source_means[b]
        dv = validation_means[a] - validation_means[b]
        ratios.append(
            float((np.linalg.norm(ds) + np.linalg.norm(dv)) / (shift[a] + shift[b] + eps))
        )
        directions.append(float(ds @ dv / (np.linalg.norm(ds) * np.linalg.norm(dv) + eps)))
        source_separations.append(fixed_kernel_mmd(x[ys == a], x[ys == b], bandwidth, eps))
        validation_separations.append(fixed_kernel_mmd(v[yv == a], v[yv == b], bandwidth, eps))
    fs, fv = (fisher(x, ys, classes, eps), fisher(v, yv, classes, eps))
    result = {
        "source_fisher": fs,
        "validation_fisher": fv,
        "minimum_domain_fisher": min(fs, fv),
        "source_fisher_regularized": regularized_fisher(
            x, ys, classes, eps, settings["fisher_ridge"]
        ),
        "validation_fisher_regularized": regularized_fisher(
            v, yv, classes, eps, settings["fisher_ridge"]
        ),
        "source_silhouette": class_silhouette(x, ys, classes),
        "validation_silhouette": class_silhouette(v, yv, classes),
        "pooled_biology_silhouette": class_silhouette(
            np.concatenate([x, v]), np.concatenate([ys, yv]), classes
        ),
        "negative_domain_silhouette": -class_silhouette(
            np.concatenate([x, v]), np.r_[np.zeros(len(x)), np.ones(len(v))], 2
        ),
        "negative_class_mmd_mean": -float(np.mean(conditional_mmd)),
        "negative_class_mmd_worst": -float(np.max(conditional_mmd)),
        "negative_class_frechet_mean": -float(np.mean(conditional_fd)),
        "negative_class_frechet_worst": -float(np.max(conditional_fd)),
        "negative_class_centroid_shift": -float(np.mean(shift)),
        "draft_centroid_sdr_mean": float(np.mean(ratios)),
        "draft_centroid_sdr_worst": float(np.min(ratios)),
        "draft_mmd_sdr": float(
            (np.mean(source_separations) + np.mean(validation_separations))
            / (2 * np.mean(conditional_mmd) + eps)
        ),
        "class_direction_alignment": float(np.mean(directions)),
    }
    diagnostics = {
        "source_class_counts": np.bincount(ys, minlength=classes).tolist(),
        "validation_class_counts": np.bincount(yv, minlength=classes).tolist(),
        "class_centroid_shifts": shift.tolist(),
        "class_mmd_squared": conditional_mmd,
        "class_frechet": conditional_fd,
        "class_pair_centroid_sdr": ratios,
        "shared_class_kernel_bandwidth_squared": bandwidth,
    }
    return (result, diagnostics, source_means)


def snd(probability, temperature):
    """Saito et al.: mean neighbour entropy on L2-normalized softmax outputs."""
    if len(probability) < 3:
        raise ValueError("SND needs at least three patches")
    values = unit(probability).astype(float)
    similarity = values @ values.T / temperature
    np.fill_diagonal(similarity, -np.inf)
    neighbours = softmax(similarity, axis=1)
    return float(-(neighbours * np.log(np.maximum(neighbours, 1e-300))).sum(1).mean())


def validation_prediction_scores(features, validation_rows, groups, probe, settings, seed):
    """Six target-independent scores; only V-outcome feature rows are accessed.

    No source/target features, target predictions, or biological labels are an
    input to the score calculation. The source-trained probe is already fixed.
    """
    rows = np.asarray(validation_rows, dtype=np.int64)
    if len(rows) < 3 or len(np.unique(rows)) != len(rows):
        raise ValueError("Validation prediction metrics need >=3 distinct outcome patches")
    _, probability = probe.predict(features[rows])
    probability = np.asarray(probability, dtype=float)
    if (
        probability.ndim != 2
        or probability.shape[0] != len(rows)
        or probability.shape[1] < 2
        or (not np.isfinite(probability).all())
        or np.any(probability < 0)
        or (not np.allclose(probability.sum(1), 1))
    ):
        raise ValueError("Invalid validation probabilities")
    positions = sample_groups(
        np.arange(len(rows)), groups[rows], min(len(rows), settings["snd_samples"]), seed + 401
    )
    scores = {
        probability_name("validation", name): value
        for name, value in probability_summaries(
            probability, positions, settings["snd_temperature"]
        ).items()
    }
    return (
        scores,
        {
            "outcome_rows": rows.tolist(),
            "snd_rows": rows[positions].tolist(),
            "outcome_count": len(rows),
            "snd_count": len(positions),
            "target_inputs_used": False,
            "validation_labels_used": False,
        },
    )


def probe_head_prediction_scores(features, labels, groups, split, probe, settings, seed, names):
    """Existing target-free selectors evaluated with a fixed nonlinear head.

    Geometry is reused separately. Calibration fits source reference or V geometry;
    uncertainty/accuracy is measured on V outcome. LEEP retains its historical
    V-geometry measurement. Auxiliary bootstrap and joint fits use this head's
    source-selected hyperparameters, with no new hyperparameter search.
    """
    check_label_budget(labels, groups, split)
    features = DevelopmentFeatures(features, split)
    selected = set(names)
    permitted = set(correction_metric_catalog(settings)) - correction_geometry_metrics(settings)
    if not selected <= permitted:
        raise ValueError("Unknown, geometric or target-dependent head selector")
    scores, unavailable, diagnostics = dict.fromkeys(selected), {}, {}

    def attempt(keys, function):
        keys = selected & set(keys)
        if not keys:
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                values, detail = function()
            scores.update({k: v for k, v in values.items() if k in keys})
            diagnostics.update(detail)
        except (ValueError, np.linalg.LinAlgError, ConvergenceWarning) as exc:
            unavailable.update(dict.fromkeys(keys, f"{type(exc).__name__}: {exc}"))

    def performance():
        values = {}
        for name, key in (
            ("validation_mcc", "validation_outcome"),
            ("source_reference_mcc", "reference"),
        ):
            values[name] = float(
                matthews_corrcoef(labels[split[key]], probe.predict(features[split[key]])[0])
            )
        for prefix in ("validation_mcc_minus_target_mmd_w", "validation_mcc_minus_extra_mmd_w"):
            values[prefix + "0"] = values["validation_mcc"]
        return values, {}

    attempt(
        {
            "validation_mcc",
            "source_reference_mcc",
            "validation_mcc_minus_target_mmd_w0",
            "validation_mcc_minus_extra_mmd_w0",
        },
        performance,
    )

    def probability():
        values, detail = validation_prediction_scores(
            features, split["validation_outcome"], groups, probe, settings, seed
        )
        return values, {"validation_predictions": detail}

    attempt(VALIDATION_PREDICTION_METRICS, probability)

    def joint():
        rows = np.sort(np.r_[split["train"], split["validation_geometry"]])
        model = probe.fit_auxiliary(np.asarray(features[rows]), labels[rows], seed)
        ref, val = split["reference"], split["validation_outcome"]
        ps, pv = model.predict(features[ref]), model.predict(features[val])
        return {
            "joint_probe_mcc": float(
                (matthews_corrcoef(labels[ref], ps) + matthews_corrcoef(labels[val], pv)) / 2
            ),
            "negative_joint_probe_error": -float(
                np.mean(ps != labels[ref]) + np.mean(pv != labels[val])
            ),
        }, {
            "joint_classifier": {
                "head": probe.head,
                "fit_rows": rows.tolist(),
                "parameters": probe.parameters,
            }
        }

    attempt({"joint_probe_mcc", "negative_joint_probe_error"}, joint)
    for function, catalog in (
        (sensitivity_scores, variant_catalog(settings)),
        (literature_scores, literature_catalog(settings)),
        (advanced_scores, advanced_catalog(settings)),
    ):
        keys = selected & set(catalog)
        if not keys:
            continue
        result = function(
            features, labels, groups, split, probe, settings, seed, names=sorted(keys)
        )
        scores.update(result["scores"])
        unavailable.update(result["unavailable"])
        diagnostics[function.__name__] = result["diagnostics"]
    for name, value in scores.items():
        if value is None:
            unavailable.setdefault(name, "Estimator unavailable or prerequisite failed")
        elif not np.isfinite(value):
            raise ValueError(f"Non-finite head selector: {name}")
        else:
            scores[name] = float(value)
    diagnostics["target_inputs_used"] = False
    return {"scores": scores, "unavailable": unavailable, "diagnostics": diagnostics}


def neighbour_prediction(reference, labels, query, classes, k):
    distance = cdist(query, reference, "sqeuclidean")
    k = min(k, len(reference))
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
    counts = np.eye(classes)[labels[nearest]].sum(1)
    return counts.argmax(1)


def weighted_mcc(y, prediction, weights, classes):
    if np.any(np.asarray(y) < 0):
        raise PermissionError("Weighted MCC requires permitted validation labels")
    weights = np.asarray(weights, dtype=float)
    if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Invalid importance weights")
    matrix = np.zeros((classes, classes), dtype=float)
    np.add.at(matrix, (y, prediction), weights)
    return mcc_from_confusion(matrix)


def importance_weighted_validation(
    v_geometry, target, v_outcome, truth, prediction, classes, settings
):
    """Domain model is fitted on V geometry, never on V outcome groups."""
    domain = pipeline(settings["domain_c"], {"max_iter": settings["max_iter"]})
    domain.fit(
        np.concatenate([v_geometry, target]),
        np.r_[np.zeros(len(v_geometry), dtype=int), np.ones(len(target), dtype=int)],
    )
    probability = np.clip(domain.predict_proba(v_outcome)[:, 1], 1e-06, 1 - 1e-06)
    raw = probability / (1 - probability)
    weights = np.clip(raw, 1 / settings["importance_clip"], settings["importance_clip"])
    ess = float(weights.sum() ** 2 / np.square(weights).sum())
    diagnostics = {
        "effective_sample_size": ess,
        "outcome_count": len(weights),
        "clipped_fraction": float(np.mean(weights != raw)),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
    }
    if ess < settings["importance_min_ess_fraction"] * len(weights):
        return (None, diagnostics)
    return (weighted_mcc(truth, prediction, weights, classes), diagnostics)


def check_label_budget(labels, groups, split):
    if np.any(labels[split["target_test"]] >= 0) or np.any(labels[split["id_test"]] >= 0):
        raise PermissionError("Target and final source-ID labels must be hidden before scoring")
    keys = (
        "train",
        "reference",
        "validation_geometry",
        "validation_outcome",
        "target_test",
        "id_test",
    )
    used = set()
    for key in keys:
        current = set(groups[split[key]].tolist())
        if used & current:
            raise ValueError("Physical groups overlap across source/validation/test partitions")
        used |= current
        if key not in ("target_test", "id_test") and np.any(labels[split[key]] < 0):
            raise PermissionError(f"Missing allowed {key} labels")


def score_base_model(
    features, labels, groups, split, classes, probe, target_probability, original, settings, seed
):
    check_label_budget(labels, groups, split)
    catalog = base_catalog(settings)
    scores = dict.fromkeys(catalog)
    diagnostics, unavailable = ({}, {})
    eps = settings["epsilon"]

    def attempt(names, function):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                return function()
        except (ValueError, np.linalg.LinAlgError, ConvergenceWarning) as exc:
            for name in names:
                unavailable[name] = f"{type(exc).__name__}: {exc}"
            return None

    reference, target = (split["reference"], split["target_test"])
    vg, vo = (split["validation_geometry"], split["validation_outcome"])
    probability = np.asarray(target_probability, dtype=float)
    if probability.shape != (len(target), classes) or not np.isfinite(probability).all():
        raise ValueError("Saved target probability shape/values disagree with this split")
    if np.any(probability < 0) or not np.allclose(probability.sum(1), 1):
        raise ValueError("Invalid saved target probabilities")
    whole_v = np.sort(np.concatenate([vg, vo]))
    validation_scores, validation_detail = validation_prediction_scores(
        features, vo, groups, probe, settings, seed
    )
    scores.update(validation_scores)
    diagnostics["validation_prediction_metrics"] = validation_detail
    count = min(settings["max_samples"], len(reference), len(target))
    r = sample_groups(reference, groups, count, seed)
    t = sample_groups(target, groups, count, seed + 1)
    _, _, pca = source_pca(features, split["train"], r, t, settings, seed)

    def project(rows):
        return pca.transform(unit(features[rows])).astype(float)

    n = min(settings["max_samples"], len(reference), len(whole_v))
    sr = sample_groups(reference, groups, n, seed)
    vr = sample_groups(whole_v, groups, n, seed + 1)
    xr, xv = (project(sr), project(vr))
    mmd_sv, _ = mmd(xr, xv, eps)
    scores.update(
        {
            "negative_mmd_sv": -mmd_sv,
            "negative_frechet_sv": -frechet(xr, xv),
            "negative_sliced_wasserstein_sv": -sliced_wasserstein(
                xr, xv, settings["projections"], seed
            ),
        }
    )
    for old, new in {
        "mmd": "negative_mmd_st",
        "frechet": "negative_frechet_st",
        "sliced_wasserstein": "negative_sliced_wasserstein_st",
        "proxy_a_distance": "negative_proxy_a_distance_st",
        "confidence_decrease": "negative_confidence_decrease",
        "entropy_increase": "negative_entropy_increase",
        "probability_shift": "negative_probability_shift",
        "sdr_risk": "negative_sdr_risk",
    }.items():
        value = original["scores"][old]
        scores[new] = None if value is None else -float(value)
    risk = original["scores"]["pathorob_ri_risk"]
    scores["pathorob_ri"] = None if risk is None else 1 - risk
    scores["validation_mcc"] = float(original["validation_mcc"])
    scores["source_reference_mcc"] = float(original["diagnostics"]["source_reference_mcc"])
    mmd_st = float(original["scores"]["mmd"])
    scores["negative_relative_target_mmd"] = -mmd_st / (mmd_sv + eps)
    for weight in settings["mmd_weights"]:
        tag = weight_tag(weight)
        scores[f"validation_mcc_minus_target_mmd_w{tag}"] = (
            scores["validation_mcc"] - weight * mmd_st
        )
        scores[f"validation_mcc_minus_extra_mmd_w{tag}"] = scores["validation_mcc"] - weight * (
            mmd_st - mmd_sv
        )
    class_names = [
        k
        for k, v in catalog.items()
        if v["family"]
        in ("class separation", "domain separation", "class alignment", "draft class geometry")
    ]

    def geometry():
        a = class_sample(
            split[settings["class_source"]],
            labels,
            groups,
            classes,
            settings["class_samples_per_class"],
            seed + 101,
        )
        b = class_sample(
            vg, labels, groups, classes, settings["class_samples_per_class"], seed + 201
        )
        x, v = (project(a), project(b))
        values, detail, prototypes = class_geometry(x, labels[a], v, labels[b], classes, settings)
        scores.update(values)
        diagnostics["class_geometry"] = {
            **detail,
            "source_rows": a.tolist(),
            "validation_rows": b.tolist(),
        }
        return (a, x, prototypes)

    geometry_result = attempt(class_names, geometry)
    if geometry_result is not None:
        a, x, prototypes = geometry_result
        scores["source_fisher_over_target_mmd"] = scores["source_fisher"] / (mmd_st + eps)
        scores["minimum_fisher_over_target_mmd"] = scores["minimum_domain_fisher"] / (mmd_st + eps)
        outcome_x = project(vo)
        target_rows = sample_groups(
            target, groups, min(len(target), settings["max_samples"]), seed + 301
        )
        target_x = project(target_rows)
        distances = cdist(target_x, prototypes)
        ordered = np.sort(distances, axis=1)
        scores["target_prototype_margin"] = float(
            ((ordered[:, 1] - ordered[:, 0]) / (ordered[:, 1] + ordered[:, 0] + eps)).mean()
        )
        predicted_target = target_probability[np.searchsorted(target, target_rows)].argmax(1)
        scores["target_prototype_agreement"] = float(
            np.mean(distances.argmin(1) == predicted_target)
        )
        scores["validation_nearest_centroid_mcc"] = float(
            matthews_corrcoef(labels[vo], cdist(outcome_x, prototypes).argmin(1))
        )
        scores["validation_knn_mcc"] = float(
            matthews_corrcoef(
                labels[vo],
                neighbour_prediction(x, labels[a], outcome_x, classes, settings["knn_k"]),
            )
        )
        scores["target_knn_agreement"] = float(
            np.mean(
                neighbour_prediction(x, labels[a], target_x, classes, settings["knn_k"])
                == predicted_target
            )
        )
    snd_rows = sample_groups(target, groups, min(len(target), settings["snd_samples"]), seed + 401)
    summaries = probability_summaries(
        probability, np.searchsorted(target, snd_rows), settings["snd_temperature"]
    )
    scores.update({probability_name("target", name): value for name, value in summaries.items()})

    def weighted_validation():
        number = min(settings["max_samples"], len(vg), len(target))
        va = sample_groups(vg, groups, number, seed + 501)
        ta = sample_groups(target, groups, number, seed + 502)
        pred, _ = probe.predict(features[vo])
        value, detail = importance_weighted_validation(
            project(va), project(ta), project(vo), labels[vo], pred, classes, settings
        )
        scores["importance_weighted_validation_mcc"] = value
        diagnostics["importance_weights"] = detail
        if value is None:
            unavailable["importance_weighted_validation_mcc"] = (
                "Importance-weight effective sample size below limit"
            )

    attempt(["importance_weighted_validation_mcc"], weighted_validation)
    joint_names = ["joint_probe_mcc", "negative_joint_probe_error"]
    if settings["joint_probe"]:

        def joint():
            rows = np.sort(np.concatenate([split["train"], vg]))
            model = pipeline(probe.c, {"max_iter": settings["max_iter"]})
            model.fit(np.asarray(features[rows]), labels[rows])
            ps, pv = (
                model.predict(np.asarray(features[reference])),
                model.predict(np.asarray(features[vo])),
            )
            scores["joint_probe_mcc"] = float(
                (matthews_corrcoef(labels[reference], ps) + matthews_corrcoef(labels[vo], pv)) / 2
            )
            scores["negative_joint_probe_error"] = -float(
                np.mean(ps != labels[reference]) + np.mean(pv != labels[vo])
            )

        attempt(joint_names, joint)
    else:
        unavailable.update(dict.fromkeys(joint_names, "Disabled in configuration"))
    for name, value in scores.items():
        if value is None:
            unavailable.setdefault(name, "Required estimator or prerequisite unavailable")
        elif not np.isfinite(value):
            raise ValueError(f"Non-finite selection metric: {name}")
        else:
            scores[name] = float(value)
    diagnostics.update(
        {
            "mmd_sv": mmd_sv,
            "mmd_st": mmd_st,
            "pca_components": int(pca.n_components_),
            "class_source": settings["class_source"],
            "target_labels_used": False,
        }
    )
    return {"scores": scores, "unavailable": unavailable, "diagnostics": diagnostics}


def base_catalog(settings):
    """Base panel, independent of optional extension definitions."""
    catalog = metric_catalog(
        {
            k: v
            for k, v in settings.items()
            if k not in {"sensitivity", "literature", "advanced", "biological_boundary"}
        }
    )
    return {name: entry for name, entry in catalog.items() if name != "pathorob_ri"}


def score_model(
    features,
    labels,
    groups,
    split,
    classes,
    probe,
    target_probability,
    original,
    settings,
    seed,
    *,
    pathorob_result=None,
):
    """Calculate the full configured panel; incremental dispatch uses the same helpers."""
    result = score_base_model(
        features,
        labels,
        groups,
        split,
        classes,
        probe,
        target_probability,
        original,
        settings,
        seed,
    )
    for key, function in (
        ("sensitivity", sensitivity_scores),
        ("literature", literature_scores),
        ("advanced", advanced_scores),
        ("biological_boundary", biological_boundary_scores),
        ("biological_boundary_variants", biological_boundary_variant_scores),
        ("biological_boundary_standardized", biological_standardized_boundary_scores),
        ("biological_boundary_overlap", biological_boundary_overlap_scores),
        ("biological_boundary_radial", biological_radial_boundary_scores),
    ):
        extension = function(features, labels, groups, split, probe, settings, seed)
        result["scores"].update(extension["scores"])
        result["unavailable"].update(extension["unavailable"])
        if extension["scores"]:
            result["diagnostics"][key] = extension["diagnostics"]
    if pathorob_result is None:
        result["scores"]["pathorob_ri"] = None
        result["unavailable"]["pathorob_ri"] = "Balanced all-model PathoROB preparation required"
    else:
        result["scores"].update(pathorob_result["scores"])
        result["unavailable"].update(pathorob_result["unavailable"])
        result["diagnostics"]["pathorob_ri"] = pathorob_result["diagnostics"]
    return result


# Information budgets for every selector.

SOURCE_ONLY = set(
    "source_reference_mcc source_fisher source_fisher_regularized source_silhouette".split()
)
VALIDATION_ONLY = set(
    "validation_mcc validation_fisher validation_fisher_regularized validation_silhouette "
    "validation_confidence negative_validation_entropy validation_margin_mean "
    "validation_margin_q10 validation_prediction_mutual_information validation_snd".split()
)
TARGET_ONLY = set(
    "target_confidence negative_target_entropy target_margin_mean target_margin_q10 "
    "target_prediction_mutual_information target_snd".split()
)
SOURCE_VALIDATION = set(
    "minimum_domain_fisher pooled_biology_silhouette negative_domain_silhouette "
    "negative_class_mmd_mean negative_class_mmd_worst negative_class_frechet_mean "
    "negative_class_frechet_worst negative_class_centroid_shift draft_centroid_sdr_mean "
    "draft_centroid_sdr_worst draft_mmd_sdr class_direction_alignment "
    "validation_nearest_centroid_mcc validation_knn_mcc joint_probe_mcc "
    "negative_joint_probe_error negative_mmd_sv negative_frechet_sv "
    "negative_sliced_wasserstein_sv pathorob_ri biological_boundary_margin "
    "biological_boundary_rank biological_boundary_consensus_margin "
    "biological_boundary_consensus_rank biological_boundary_standardized "
    "biological_boundary_overlap biological_boundary_mcc biological_boundary_crossfit_mcc "
    "biological_boundary_radial_margin biological_boundary_radial_mcc".split()
)
SOURCE_TARGET = set(
    "negative_mmd_st negative_frechet_st negative_sliced_wasserstein_st "
    "negative_proxy_a_distance_st negative_confidence_decrease negative_entropy_increase "
    "negative_probability_shift negative_sdr_risk source_fisher_over_target_mmd "
    "target_prototype_margin target_prototype_agreement target_knn_agreement".split()
)
ALL_DOMAINS = set(
    "importance_weighted_validation_mcc minimum_fisher_over_target_mmd "
    "negative_relative_target_mmd".split()
)


def requirements(metric):
    """Effective score inputs, AFTER source classifier and source PCA are fixed.

    A zero coefficient removes the corresponding dependency algebraically, even
    though the original all-metrics scoring pipeline eagerly computed distances.
    """
    if metric == "random" or metric.startswith("always_"):
        return frozenset()
    if metric.startswith("literature__"):
        return literature_requirements(parse_literature_name(metric))
    if metric.startswith("advanced__"):
        return advanced_requirements(parse_advanced_name(metric))
    if "__" in metric:
        base, suffix = metric.split("__", 1)
        if suffix in ("uncalibrated", "validation_temperature") and base in (
            VALIDATION_ONLY | TARGET_ONLY
        ) - {
            "validation_mcc",
            "validation_fisher",
            "validation_fisher_regularized",
            "validation_silhouette",
        }:
            domain = "target" if base in TARGET_ONLY else "validation"
            return sensitivity_requirements(
                {
                    "kind": "probability",
                    "domain": domain,
                    "calibration": suffix,
                }
            )
        if base in {
            f"negative_{kind}_{domain}"
            for kind in ("mmd", "frechet", "sliced_wasserstein")
            for domain in ("sv", "st")
        } and (
            re.fullmatch(
                r"pca[1-9][0-9]*(?:__(?:linear|rbf_(?:multi|[0-9]+(?:p[0-9]+)?)))?", suffix
            )
            or (base.startswith("negative_mmd_") and suffix == "l2__linear")
        ):
            return sensitivity_requirements({"kind": "distance", "domain": base.rsplit("_", 1)[1]})
    if metric.startswith(("validation_mcc_minus_target_mmd_w", "validation_mcc_minus_extra_mmd_w")):
        weight = float(metric.rsplit("_w", 1)[1].replace("p", "."))
        return frozenset({"validation"} if weight == 0 else {"source", "validation", "target"})
    for names, data in (
        (SOURCE_ONLY, {"source"}),
        (VALIDATION_ONLY, {"validation"}),
        (TARGET_ONLY, {"target"}),
        (SOURCE_VALIDATION, {"source", "validation"}),
        (SOURCE_TARGET, {"source", "target"}),
        (ALL_DOMAINS, {"source", "validation", "target"}),
    ):
        if metric in names:
            return frozenset(data)
    raise ValueError(f"Missing information-budget classification for metric: {metric}")


BASE_DISPLAY = {
    "biological_boundary_radial_margin": (
        "SBBM robust source axis",
        "Original SBBM after source-only radial winsorization "
        "around case-weighted geometric class medians; validation distributions are unchanged.",
    ),
    "biological_boundary_radial_mcc": (
        "SBBM shared MCC, robust source axis",
        "Shared-boundary balanced pairwise MCC after "
        "source-only radial winsorization; independent source/validation distributions unchanged.",
    ),
    "biological_boundary_overlap": (
        "SBBM shared overlap",
        "Best common threshold's worst cross-centre Youden separation "
        "on source biological axes, with equal case/class mass.",
    ),
    "biological_boundary_mcc": (
        "SBBM shared MCC",
        "Best common threshold's worst cross-centre balanced pairwise MCC "
        "on source biological axes; empirical geometric separability, not target MCC.",
    ),
    "biological_boundary_crossfit_mcc": (
        "SBBM shared MCC, cross-fitted",
        "Two-fold case cross-fitted common thresholds on "
        "source biological axes; worst cross-centre balanced pairwise MCC on independent cases.",
    ),
    "biological_boundary_standardized": (
        "SBBM source-standardized",
        "Original SBBM with case/class-balanced source-only feature standardization "
        "before source noise normalization; independent source/validation measurement.",
    ),
    "biological_boundary_rank": (
        "SBBM distributional",
        "Worst case-weighted class-order probability across source/validation, "
        "averaged over each class's closest competitor.",
    ),
    "biological_boundary_consensus_margin": (
        "SBBM consensus",
        "Shared biological margin on centre-balanced source/validation axes; "
        "independent cases and each class's closest competitor.",
    ),
    "biological_boundary_consensus_rank": (
        "SBBM consensus distributional",
        "Worst class-order probability on centre-balanced consensus biological axes; "
        "independent cases and each class's closest competitor.",
    ),
    "biological_boundary_margin": (
        "Shared biological boundary margin (SBBM)",
        "Worst within/cross-domain class gap along a source biological axis, normalized "
        "by projected class spread; case-balanced, averaged over class pairs.",
    ),
    "class_direction_alignment": (
        "Class-direction alignment",
        "Cosine alignment of source and validation class-separation directions.",
    ),
    "draft_centroid_sdr_mean": (
        "Draft centroid SDR, mean",
        "Mean class-pair separation divided by same-class source–validation shift.",
    ),
    "draft_centroid_sdr_worst": (
        "Draft centroid SDR, worst pair",
        "Smallest class-pair separation-to-shift ratio.",
    ),
    "draft_mmd_sdr": (
        "Draft MMD SDR",
        "Between-class MMD divided by same-class source–validation MMD.",
    ),
    "importance_weighted_validation_mcc": (
        "Target-weighted validation MCC",
        "Weight validation examples by estimated target "
        "similarity; unavailable because weight support was "
        "insufficient.",
    ),
    "joint_probe_mcc": (
        "Joint-probe MCC",
        "Mean held-out source/validation MCC of a classifier trained on both domains.",
    ),
    "minimum_domain_fisher": (
        "Minimum domain Fisher",
        "Smaller of source and validation between/within-class scatter ratios.",
    ),
    "minimum_fisher_over_target_mmd": (
        "Minimum Fisher / target MMD",
        "Minimum source/validation Fisher separation divided by source–target MMD.",
    ),
    "negative_class_centroid_shift": (
        "Class-centroid shift",
        "Mean distance between matching source/validation class centroids; lower preferred.",
    ),
    "negative_class_frechet_mean": (
        "Classwise Frechet, mean",
        "Mean source–validation Frechet distance within matching classes; lower preferred.",
    ),
    "negative_class_frechet_worst": (
        "Classwise Frechet, worst",
        "Largest source–validation within-class Frechet distance; lower preferred.",
    ),
    "negative_class_mmd_mean": (
        "Classwise MMD, mean",
        "Mean source–validation MMD within matching biological classes; lower preferred.",
    ),
    "negative_class_mmd_worst": (
        "Classwise MMD, worst",
        "Largest source–validation within-class MMD; lower preferred.",
    ),
    "negative_confidence_decrease": (
        "Confidence decrease",
        "Source-reference confidence minus target confidence; lower preferred.",
    ),
    "negative_domain_silhouette": (
        "Domain silhouette",
        "Source/validation domain separation on class-balanced samples; lower preferred.",
    ),
    "negative_entropy_increase": (
        "Entropy increase",
        "Target prediction entropy minus source-reference entropy; lower preferred.",
    ),
    "negative_frechet_st": (
        "Source–target Frechet [PCA64]",
        "Distance between source-reference and target embedding "
        "means/covariances; lower preferred.",
    ),
    "negative_frechet_sv": (
        "Source–validation Frechet [PCA64]",
        "Distance between source-reference and validation embedding "
        "means/covariances; lower preferred.",
    ),
    "negative_joint_probe_error": (
        "Joint-probe error",
        "Sum of held-out source/validation error of the jointly "
        "trained classifier; lower preferred.",
    ),
    "negative_mmd_st": (
        "Source–target MMD [PCA64, multiscale]",
        "Kernel distance between pooled source-reference and target embeddings; lower preferred.",
    ),
    "negative_mmd_sv": (
        "Source–validation MMD [PCA64, multiscale]",
        "Kernel distance between pooled source-reference and validation "
        "embeddings; lower preferred.",
    ),
    "negative_probability_shift": (
        "Prediction-distribution shift",
        "Sliced Wasserstein distance between source-reference and "
        "target probabilities; lower preferred.",
    ),
    "negative_proxy_a_distance_st": (
        "Proxy A-distance",
        "Grouped domain-classifier separability of source-reference "
        "versus target embeddings; lower preferred.",
    ),
    "negative_relative_target_mmd": (
        "Relative target MMD",
        "Source–target MMD divided by source–validation MMD; lower preferred.",
    ),
    "negative_sdr_risk": (
        "Original SDR risk",
        "Source-reference–target MMD divided by source-reference Fisher "
        "separation; lower preferred.",
    ),
    "negative_sliced_wasserstein_st": (
        "Source–target sliced Wasserstein [PCA64]",
        "Average one-dimensional embedding distance over random projections; lower preferred.",
    ),
    "negative_sliced_wasserstein_sv": (
        "Source–validation sliced Wasserstein [PCA64]",
        "Projected distribution distance between source-reference and validation; lower preferred.",
    ),
    "negative_target_entropy": (
        "Target prediction entropy [S-cal]",
        "Mean uncertainty of target class probabilities; lower preferred.",
    ),
    "negative_validation_entropy": (
        "Validation prediction entropy [S-cal]",
        "Mean uncertainty on validation outcome patches; lower preferred.",
    ),
    "pathorob_ri": (
        "PathoROB RI",
        "Same-class cross-centre versus different-class same-centre neighbour counts "
        "on source-reference/validation geometry.",
    ),
    "pooled_biology_silhouette": (
        "Pooled biological silhouette",
        "Biological-class separation in pooled source-training/validation geometry.",
    ),
    "random": (
        "Random selection",
        "Uniform random encoder choice; results are its exact expected selection accuracy.",
    ),
    "source_fisher": (
        "Source Fisher, trace ratio",
        "Between-class scatter divided by within-class scatter on source-training embeddings.",
    ),
    "source_fisher_over_target_mmd": (
        "Source Fisher / target MMD",
        "Source-training Fisher separation divided by source-reference–target MMD.",
    ),
    "source_fisher_regularized": (
        "Regularized source Fisher",
        "Source-training class separation accounting for regularized within-class covariance.",
    ),
    "source_reference_mcc": (
        "Source-reference MCC",
        "Frozen classifier MCC on held-out source-reference patches.",
    ),
    "source_silhouette": (
        "Source biological silhouette",
        "Between-class versus within-class distances on source-training embeddings.",
    ),
    "target_confidence": (
        "Target confidence [S-cal]",
        "Mean highest predicted class probability on target patches.",
    ),
    "target_knn_agreement": (
        "Target kNN agreement",
        "Agreement of source-trained kNN predictions with the frozen classifier on target patches.",
    ),
    "target_margin_mean": (
        "Target probability margin, mean [S-cal]",
        "Mean gap between the two highest target class probabilities.",
    ),
    "target_margin_q10": (
        "Target probability margin, lower decile [S-cal]",
        "10th percentile of the gap between the two highest target class probabilities.",
    ),
    "target_prediction_mutual_information": (
        "Target prediction mutual information [S-cal]",
        "Entropy of mean target probabilities minus mean patch entropy.",
    ),
    "target_prototype_agreement": (
        "Target prototype agreement",
        "Agreement between source class-centroid predictions and the frozen target predictions.",
    ),
    "target_prototype_margin": (
        "Target prototype margin",
        "Relative distance gap between the nearest and second-nearest source class centroids.",
    ),
    "target_snd": (
        "Target neighbourhood density (SND) [S-cal]",
        "Mean entropy of soft neighbour similarities between target prediction vectors.",
    ),
    "validation_confidence": (
        "Validation confidence [S-cal]",
        "Mean highest predicted probability on validation outcome patches.",
    ),
    "validation_fisher": (
        "Validation Fisher, trace ratio",
        "Between-class scatter divided by within-class scatter on validation geometry.",
    ),
    "validation_fisher_regularized": (
        "Regularized validation Fisher",
        "Validation class separation accounting for regularized within-class covariance.",
    ),
    "validation_knn_mcc": (
        "Validation kNN MCC",
        "Source-trained nearest-neighbour classifier MCC on validation outcome patches.",
    ),
    "validation_margin_mean": (
        "Validation mean probability margin [S-cal]",
        "Mean gap between the two highest class probabilities on validation patches.",
    ),
    "validation_margin_q10": (
        "Validation lower-decile margin [S-cal]",
        "Tenth percentile of the probability gap on validation patches.",
    ),
    "validation_mcc": (
        "Validation MCC",
        "Frozen source classifier MCC on labeled validation outcome patches.",
    ),
    "validation_nearest_centroid_mcc": (
        "Validation nearest-centroid MCC",
        "MCC of source class-centroid predictions on validation outcome patches.",
    ),
    "validation_prediction_mutual_information": (
        "Validation prediction mutual information [S-cal]",
        "Entropy of mean validation probabilities minus mean patch entropy.",
    ),
    "validation_silhouette": (
        "Validation biological silhouette",
        "Between-class versus within-class distances on validation geometry.",
    ),
    "validation_snd": (
        "Validation neighbourhood density (SND) [S-cal]",
        "Mean entropy of soft neighbour similarities between validation prediction vectors.",
    ),
}


def display_metadata(name, entry, settings=None):
    """Human-readable names and calculations, independent of previous report files."""
    if name == "pathorob_ri" and entry.get("estimator") == "pathorob_balanced_v1":
        return "PathoROB RI (balanced)", entry["definition"]
    calibration_names = {
        "uncalibrated": "raw",
        "source_temperature": "S-cal",
        "validation_temperature": "V-cal",
    }
    if name.startswith("always_"):
        return "Always " + name[7:], "Always choose this encoder; no outcome-based tuning."
    if name == "random":
        return "Random selection", "Uniform random encoder choice; exact expected outcome."
    if name.startswith("validation_mcc_minus_"):
        weight = float(name.rsplit("_w", 1)[1].replace("p", "."))
        extra = "extra" in name
        label = f"Validation MCC − {weight:g} × {'extra' if extra else 'target'} MMD"
        distance = "[MMD(Sref,T) − MMD(Sref,V)]" if extra else "MMD(Sref,T)"
        return label, f"MCC(V) − {weight:g} × {distance}."
    if name in BASE_DISPLAY:
        label, definition = BASE_DISPLAY[name]
        if settings and "pca_components" in settings:
            label = re.sub(r"PCA[0-9]+", f"PCA{settings['pca_components']}", label)
        return label, definition
    if name.startswith(("literature__", "advanced__")):
        spec = entry["variant"]
        method_names = {
            "nuclear_norm": "nuclear norm",
            "atc_mc": "ATC-MC",
            "atc_ne": "ATC-NE",
            "cot": "COT",
            "cott": "COTT",
            "mano": "MaNo",
            "leep": "LEEP",
            "logme": "LogME",
            "hscore_shrinkage": "shrinkage H-score",
            "gbc_spherical": "GBC (spherical)",
            "gbc_diagonal": "GBC (diagonal)",
            "probe_agreement": "frozen/auxiliary probe agreement",
            "gde_agreement": "GDE pairwise agreement",
            "aline_s": "ALine-S (bootstrap probes)",
            "aline_d": "ALine-D (bootstrap probes)",
            "frechet_ratio": "source-normalized Fréchet",
            "frechet_log_ratio": "log source-normalized Fréchet",
        }
        label = spec["domain"].capitalize() + " " + method_names[spec["method"]]
        if "calibration" in spec:
            label += " [" + calibration_names[spec["calibration"]] + "]"
        definition = entry["definition"]
        if "reference" in spec:
            reference = "Sref" if spec["reference"] == "source_reference" else "V geometry"
            label += " [reference: " + reference + "]"
            definition += " Labeled reference: " + reference + "."
        return label, definition
    base, suffix = name.split("__", 1)
    if suffix in calibration_names and base in BASE_DISPLAY:
        label, definition = BASE_DISPLAY[base]
        label = re.sub(r" \[S-cal\]$", "", label)
        return label + " [" + calibration_names[suffix] + "]", definition
    spec = entry.get("variant", {})
    label = name.replace("negative_", "").replace("_", " ")
    if spec:
        label = (
            ("Sref–V" if spec["domain"] == "sv" else "Sref–T")
            + " "
            + {"mmd": "MMD²", "frechet": "Fréchet", "sliced_wasserstein": "sliced Wasserstein"}.get(
                spec["kind"], spec["kind"]
            )
        )
        label += f" [PCA{spec['pca']}]" if spec.get("pca") else " [L2, no PCA]"
        if "kernel" in spec:
            label += " [kernel: " + str(spec["kernel"]) + "]"
    return label, entry["definition"]


def correction_metric_catalog(settings):
    """Only A selectors; the correction experiment never scores target features."""
    return {
        name: {**entry, "scenario": "A"}
        for name, entry in metric_catalog(settings).items()
        if "target" not in requirements(name)
    }


def correction_display_metadata(name, entry, settings):
    """Describe the correction study's tuning/selection roles explicitly."""
    label, definition = display_metadata(name, entry, settings)
    probability = (
        name.startswith("literature__")
        or (name.startswith("advanced__") and entry.get("variant", {}).get("calibration"))
        or "__" in name
        and name.rsplit("__", 1)[-1]
        in {"uncalibrated", "source_temperature", "validation_temperature"}
    )
    consensus = "biological_boundary_consensus_" in name
    role = "validation tuning" if probability or consensus else "validation selection"
    for old in ("V geometry", "V-geometry", "validation geometry"):
        definition = definition.replace(old, role)
        label = label.replace(old, role)
    for old in ("V outcome", "V-outcome", "validation-outcome"):
        definition = definition.replace(old, "validation selection")
    if entry.get("variant", {}).get("method") == "leep":
        # LEEP fits its class mapping on the measurement subset itself.
        definition = definition.replace("validation tuning", "validation selection")
    definition = definition.replace("source probe", "selected classifier")
    if consensus:
        definition += " Consensus axes fit source training and validation tuning only."
    if probability:
        definition += (
            " Predictions are scored on validation selection; source calibration uses "
            "source reference, and validation calibration/reference fitting uses validation tuning."
        )
    return label, definition


def correction_geometry_metrics(settings):
    """Head-independent scores can be shared across corrections on raw FMs."""
    return {
        name
        for name, entry in correction_metric_catalog(settings).items()
        if entry["family"]
        in {
            "class separation",
            "domain separation",
            "class alignment",
            "draft class geometry",
            "validation distribution shift",
            "embedding distance sensitivity",
            "representation robustness",
        }
        or name.startswith("biological_boundary_")
        or name in {"validation_nearest_centroid_mcc", "validation_knn_mcc"}
        or (
            name.startswith("advanced__")
            and parse_advanced_name(name)["method"] in GEOMETRY | DRIFT
        )
    }


class DevelopmentFeatures:
    """Reject even unlabeled final-target/source-test access during A scoring."""

    def __init__(self, values, split):
        self.values, self.shape = values, values.shape
        self.allowed = np.zeros(values.shape[0], dtype=bool)
        for key in ("train", "reference", "validation_geometry", "validation_outcome"):
            self.allowed[split[key]] = True

    def __getitem__(self, rows):
        positions = np.arange(self.shape[0])[rows]
        if not self.allowed[positions].all():
            raise PermissionError("Scenario A metric attempted final-target/source-test access")
        return self.values[rows]

    def __len__(self):
        return self.shape[0]
