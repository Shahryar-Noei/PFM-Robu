"""Additional literature estimators: numerical identities, budgets and combined reuse."""

from itertools import combinations

import numpy as np
import pytest
import yaml
from scipy.optimize import check_grad
from sklearn.covariance import LedoitWolf
from sklearn.exceptions import ConvergenceWarning
from test_model_selection import make_parent, sensitivity_settings, synthetic
from test_model_selection_literature import configured as literature_settings

from experiments.metric_prediction.artifacts import file_hash, read_json, token, write_json
from experiments.metric_prediction.probes import Probe, pipeline
from experiments.model_selection.evaluation import evaluate
from experiments.model_selection.metrics import advanced_catalog as metric_catalog
from experiments.model_selection.metrics import advanced_scores as score_metrics
from experiments.model_selection.metrics import advanced_specs as metric_specs
from experiments.model_selection.metrics import (
    agreement_predictions,
    gaussian_bhattacharyya,
    log_evidence_spectral,
    logme,
    requirements,
    score_model,
    shrinkage_hscore,
)
from experiments.model_selection.metrics import validate_advanced as validate_settings
from experiments.model_selection.workflow import check_source, load_config, score


def configured():
    return {
        **literature_settings(),
        "advanced": {
            "methods": [
                "logme",
                "hscore_shrinkage",
                "gbc_spherical",
                "gbc_diagonal",
                "probe_agreement",
                "gde_agreement",
                "aline_s",
                "aline_d",
                "frechet_ratio",
                "frechet_log_ratio",
            ],
            "pca_components": 4,
            "samples_per_class": 8,
            "floor_samples": 8,
            "floor_repetitions": 2,
            "ensemble_size": 3,
            "ensemble_train_samples": 40,
            "ensemble_eval_samples": 20,
        },
    }


@pytest.mark.parametrize("rows,dimension", [(12, 4), (4, 12)])
def test_spectral_log_evidence_matches_direct_gaussian_density_and_gradient(rows, dimension):
    rng = np.random.default_rng(41)
    x, y = rng.normal(size=(rows, dimension)), rng.normal(size=rows)
    u, singular, _ = np.linalg.svd(x, full_matrices=False)
    z2 = np.square(u.T @ y)
    residual = max(float(y @ y - z2.sum()), 0)
    parameters = np.array([0.3, -0.7])
    alpha, beta = np.exp(parameters)
    covariance = np.eye(rows) / beta + x @ x.T / alpha
    expected = (
        -0.5
        * (
            rows * np.log(2 * np.pi)
            + np.linalg.slogdet(covariance)[1]
            + y @ np.linalg.solve(covariance, y)
        )
        / rows
    )
    actual, _ = log_evidence_spectral(singular**2, z2, residual, rows, parameters)
    assert actual == pytest.approx(expected)

    def value(p):
        return log_evidence_spectral(singular**2, z2, residual, rows, p)[0]

    def gradient(p):
        return log_evidence_spectral(singular**2, z2, residual, rows, p)[1]

    assert check_grad(value, gradient, parameters) < 1e-6


def test_logme_rewards_features_explaining_labels_and_handles_rank_deficiency():
    rng = np.random.default_rng(42)
    y = np.tile(np.arange(3), 40)
    x = np.c_[np.eye(3)[y] + rng.normal(0, 0.01, (len(y), 3)), np.ones(len(y))]
    informative, _ = logme(x, y)
    shuffled, _ = logme(x, rng.permutation(y))
    assert informative > shuffled
    redundant, _ = logme(np.c_[x, np.zeros((len(x), 5))], y)
    assert redundant == pytest.approx(informative, abs=1e-7)
    assert np.isfinite(logme(np.zeros((len(y), 4)), y)[0])


def test_hscore_matches_coupled_shrinkage_formula_and_is_scale_invariant():
    rng = np.random.default_rng(20)
    y = np.repeat([0, 1], 15)
    x = rng.normal(size=(30, 4)) + y[:, None]
    covariance = LedoitWolf().fit(x)
    means = np.array([x[y == c].mean(0) for c in y])
    between = np.cov(means, rowvar=False, bias=True)
    expected = np.trace(
        np.linalg.solve(covariance.covariance_, (1 - covariance.shrinkage_) * between)
    )
    observed, detail = shrinkage_hscore(x, y)
    assert observed == pytest.approx(expected)
    assert detail["shrinkage"] == covariance.shrinkage_
    assert shrinkage_hscore(10 * x, y)[0] == pytest.approx(observed)


def test_gbc_matches_analytic_gaussian_overlap_and_rewards_separation():
    x = np.array([-1.0, 0.0, 1.0, 1.0, 2.0, 3.0])[:, None]
    y = np.repeat([0, 1], 3)
    for spherical in (True, False):
        observed, _ = gaussian_bhattacharyya(x, y, spherical, 1e-8)
        assert observed == pytest.approx(-2 * np.exp(-0.5))
        separated = x.copy()
        separated[y == 1] += 10
        assert gaussian_bhattacharyya(separated, y, spherical, 1e-8)[0] > observed


def test_aline_recovers_reference_accuracy_for_identity_shift_and_is_permutation_invariant():
    rng = np.random.default_rng(43)
    truth = rng.integers(0, 3, 1000)
    predictions = []
    for error in np.linspace(0.05, 0.4, 6):
        predicted = truth.copy()
        changed = rng.random(len(truth)) < error
        predicted[changed] = (predicted[changed] + rng.integers(1, 3, changed.sum())) % 3
        predictions.append(predicted)
    predictions = np.array(predictions)
    scores, detail = agreement_predictions(predictions, predictions.copy(), truth)
    accuracy = np.mean(predictions[0] == truth)
    assert scores["aline_s"] == pytest.approx(accuracy)
    assert scores["aline_d"] == pytest.approx(accuracy)
    assert detail["slope"] == pytest.approx(1)
    assert detail["intercept"] == pytest.approx(0, abs=1e-12)
    assert detail["agreement_r2"] == pytest.approx(1)
    pairs = list(combinations(range(len(predictions)), 2))
    assert scores["gde_agreement"] == pytest.approx(
        np.mean([np.mean(predictions[i] == predictions[j]) for i, j in pairs])
    )
    reordered = predictions[[0, 5, 3, 1, 4, 2]]
    observed, _ = agreement_predictions(reordered, reordered, truth)
    for name in scores:
        assert observed[name] == pytest.approx(scores[name])


def test_aline_degenerate_source_agreement_is_explicit_without_losing_gde():
    predictions = np.zeros((4, 20), dtype=int)
    scores, detail = agreement_predictions(predictions, predictions, np.zeros(20, dtype=int))
    assert scores == {"probe_agreement": 1.0, "gde_agreement": 1.0}
    assert "unidentified" in detail["aline_unavailable"]


@pytest.mark.parametrize("classes", [2, 4, 5])
def test_advanced_scores_cover_multiclass_tasks_and_preserve_group_disjoint_floors(classes):
    _, _, _, groups, split, _, _ = synthetic()
    rng = np.random.default_rng(44)
    truth = np.arange(len(groups)) % classes
    features = np.eye(classes)[truth] + rng.normal(0, 0.3, (len(truth), classes))
    model = pipeline(1.0, {"max_iter": 2000}).fit(features[split["train"]], truth[split["train"]])
    probe = Probe(model, 1.0, 1.0, 1.0, classes)
    labels = truth.copy()
    labels[np.r_[split["target_test"], split["id_test"]]] = -1
    result = score_metrics(features, labels, groups, split, probe, configured(), 0)
    assert len(result["scores"]) == 16
    assert set(result["scores"]) == set(metric_catalog(configured()))
    for name, value in result["scores"].items():
        assert np.isfinite(value) if value is not None else name in result["unavailable"]
    for name in ("logme", "hscore_shrinkage", "gbc_spherical", "gbc_diagonal"):
        assert result["scores"][f"advanced__validation__{name}"] is not None
    for domain in ("validation", "target"):
        detail = result["diagnostics"][f"floor_{domain}"]
        count = detail["matched_count"]
        assert len(detail["source_rows"]) == len(detail["destination_rows"]) == count
        for record in detail["floor_rows"]:
            assert len(record["first"]) == len(record["second"]) == count
            assert not set(groups[record["first"]]) & set(groups[record["second"]])
        ratio = detail["drift"] / np.mean(detail["individual_floors"])
        assert result["scores"][f"advanced__{domain}__frechet_ratio"] == pytest.approx(-ratio)
        assert result["scores"][f"advanced__{domain}__frechet_log_ratio"] == pytest.approx(
            -np.log(ratio)
        )
    assert set(result["diagnostics"]["geometry_rows"]) <= set(split["validation_geometry"])
    assert set(result["diagnostics"]["bootstrap"]["source_training_rows"]) <= set(split["train"])


def test_a_metrics_never_read_target_features_and_ignore_validation_outcome_truth():
    features, _, labels, groups, split, probe, _ = synthetic()
    names = [n for n in metric_specs(configured()) if "target" not in requirements(n)]
    permitted = set(
        np.r_[
            split["train"],
            split["reference"],
            split["validation_geometry"],
            split["validation_outcome"],
        ]
    )

    class DevelopmentOnly:
        def __getitem__(self, rows):
            assert set(rows) <= permitted
            return features[rows]

    first = score_metrics(DevelopmentOnly(), labels, groups, split, probe, configured(), 0, names)
    changed = labels.copy()
    changed[split["validation_outcome"]] = 1 - labels[split["validation_outcome"]]
    second = score_metrics(DevelopmentOnly(), changed, groups, split, probe, configured(), 0, names)
    assert first == second
    assert len(names) == 10
    for name in names:
        assert "target" not in requirements(name)
    contaminated = labels.copy()
    contaminated[split["target_test"]] = 0
    with pytest.raises(PermissionError, match="hidden"):
        score_metrics(None, contaminated, groups, split, None, configured(), 0)


@pytest.mark.parametrize(
    "options",
    [
        {"methods": ["fake"]},
        {"methods": ["logme", "logme"]},
        {"pca_components": 0},
        {"ensemble_size": 1},
        {"floor_samples": 3},
        {"floor_repetitions": 0},
        {"unknown": 1},
    ],
)
def test_invalid_advanced_settings_rejected(options):
    with pytest.raises(ValueError):
        validate_settings({"advanced": options})


def test_combined_fresh_scoring_preserves_all_previous_criteria_and_predictions():
    features, _, labels, groups, split, probe, original = synthetic()
    prediction, probability = probe.predict(features[split["target_test"]])
    before = score_model(
        features, labels, groups, split, 2, probe, probability, original, literature_settings(), 0
    )
    after = score_model(
        features, labels, groups, split, 2, probe, probability, original, configured(), 0
    )
    assert all(after["scores"][k] == v for k, v in before["scores"].items())
    assert len(after["scores"]) == len(before["scores"]) + 16
    np.testing.assert_array_equal(probe.predict(features[split["target_test"]])[0], prediction)


@pytest.mark.parametrize("reuse_literature", [False, True])
def test_incremental_advanced_extension_preserves_sealed_scores_and_hides_target_labels(
    tmp_path, monkeypatch, reuse_literature
):
    config_path, parent = make_parent(tmp_path)
    raw = yaml.safe_load(config_path.read_text())
    raw["metrics"] = literature_settings() if reuse_literature else sensitivity_settings()
    additions = 16 if reuse_literature else 75
    config_path.write_text(yaml.safe_dump(raw))
    config, previous_dir, identity, binding, manifest, parent_seal = load_config(config_path)
    previous = score(config, previous_dir, identity, binding, manifest, parent_seal)
    write_json(previous_dir / "run.json", {"config": config})
    original_hash = file_hash(previous_dir / "scores_manifest.json")
    raw["metrics"] = configured()
    config_path.write_text(yaml.safe_dump(raw))
    updated = load_config(config_path, reuse_override=str(previous_dir))
    config, output, new_id, new_binding, manifest, parent_seal = updated
    check_source(config, new_binding, manifest, parent_seal)
    target_labels = parent / "prepared/toy/labels" / f"{token('T')}.npz"
    target_labels.rename(target_labels.with_suffix(".hidden"))

    def forbidden(*args, **kwargs):
        raise AssertionError("Old criteria must be reused unchanged")

    old_functions = ["score_model", "validation_prediction_scores", "sensitivity_scores"]
    if reuse_literature:
        old_functions.append("literature_scores")
    for method in old_functions:
        monkeypatch.setattr(f"experiments.model_selection.workflow.{method}", forbidden)
    added = score(config, output, new_id, new_binding, manifest, parent_seal)
    assert score(config, output, new_id, new_binding, manifest, parent_seal) == added
    for relative in previous["files"]:
        before = read_json(previous_dir / relative)["result"]
        after = read_json(output / relative)["result"]
        assert all(after["scores"][k] == v for k, v in before["scores"].items())
        assert len(after["scores"]) == len(before["scores"]) + additions
    assert file_hash(previous_dir / "scores_manifest.json") == original_hash
    target_labels.with_suffix(".hidden").rename(target_labels)
    result = evaluate(config, output, new_id, new_binding, manifest, parent_seal)
    assert result["criteria_including_random"] == len(previous["metrics"]) + additions + 1


def test_failed_auxiliary_fit_preserves_geometry_and_drift(monkeypatch):
    features, _, labels, groups, split, probe, _ = synthetic()

    def failed_fit(*args, **kwargs):
        raise ConvergenceWarning("synthetic nonconvergence")

    monkeypatch.setattr("experiments.model_selection.metrics.pipeline", failed_fit)
    result = score_metrics(features, labels, groups, split, probe, configured(), 0)
    for name, spec in metric_specs(configured()).items():
        if spec["method"] in {"probe_agreement", "gde_agreement", "aline_s", "aline_d"}:
            assert result["scores"][name] is None
            assert "nonconvergence" in result["unavailable"][name]
        else:
            assert result["scores"][name] is not None


def test_missing_source_floor_does_not_delete_other_metrics():
    features, _, labels, groups, split, probe, _ = synthetic()
    groups[split["reference"]] = "source-reference-one-group"
    result = score_metrics(features, labels, groups, split, probe, configured(), 0)
    for domain in ("validation", "target"):
        for method in ("frechet_ratio", "frechet_log_ratio"):
            name = f"advanced__{domain}__{method}"
            assert result["scores"][name] is None
            assert "two disjoint source groups" in result["unavailable"][name]
        assert result["scores"][f"advanced__{domain}__gde_agreement"] is not None
    assert result["scores"]["advanced__validation__logme"] is not None
