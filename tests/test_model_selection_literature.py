"""Formula checks, forbidden-label guards and immutable incremental reuse."""

import numpy as np
import pytest
import yaml
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, softmax
from test_model_selection import make_parent, sensitivity_settings, synthetic

from experiments.metric_prediction.artifacts import file_hash, read_json, token, write_json
from experiments.metric_prediction.probes import Probe, pipeline
from experiments.model_selection.evaluation import evaluate
from experiments.model_selection.metrics import (
    accepted_fraction,
    class_quotas,
    fit_acceptance_rule,
    leep,
    mano,
    nuclear_norm,
    optimal_transport_costs,
    requirements,
    score_model,
)
from experiments.model_selection.metrics import literature_catalog as metric_catalog
from experiments.model_selection.metrics import literature_scores as score_metrics
from experiments.model_selection.metrics import literature_specs as metric_specs
from experiments.model_selection.metrics import validate_literature as validate_settings
from experiments.model_selection.workflow import check_source, load_config, score


def configured():
    return {
        **sensitivity_settings(),
        "literature": {
            "methods": ["nuclear_norm", "atc_mc", "atc_ne", "cot", "cott", "mano", "leep"],
            "calibrations": ["uncalibrated", "source_temperature", "validation_temperature"],
            "references": ["source_reference", "validation_geometry"],
            "transport_samples": 12,
            "temperature_bounds": [0.1, 10.0],
            "mano_p": 4.0,
            "mano_eta": 5.0,
        },
    }


def test_normalized_nuclear_norm_distinguishes_uniform_collapse_and_separation():
    uniform = np.full((12, 3), 1 / 3)
    collapsed = np.tile([1.0, 0.0, 0.0], (12, 1))
    balanced = np.tile(np.eye(3), (4, 1))
    assert nuclear_norm(uniform) == pytest.approx(1 / 3)
    assert nuclear_norm(collapsed) == pytest.approx(1 / np.sqrt(3))
    assert nuclear_norm(balanced) == pytest.approx(1)
    assert nuclear_norm(np.repeat(balanced, 3, axis=0)) == pytest.approx(1)


@pytest.mark.parametrize("accuracy", [0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0])
def test_atc_threshold_fits_reference_accuracy_even_with_ties(accuracy):
    for values in (np.ones(8), np.array([0.1, 0.1, 0.2, 0.4, 0.4, 0.9, 0.9, 0.9])):
        rule = fit_acceptance_rule(values, accuracy)
        assert accepted_fraction(values, rule) == pytest.approx(accuracy)
        assert accepted_fraction(values[::-1], rule) == pytest.approx(accuracy)
        assert accepted_fraction(values + 1, rule) >= accepted_fraction(values, rule)


@pytest.mark.parametrize("classes", [2, 3, 5])
def test_compressed_transport_matches_explicit_one_hot_hungarian_assignment(classes):
    rng = np.random.default_rng(23 + classes)
    probability = rng.dirichlet(np.ones(classes), size=11)
    prior = rng.dirichlet(np.ones(classes))
    quotas = class_quotas(prior, len(probability))
    labels = np.repeat(np.arange(classes), quotas)
    full_cost = cdist(probability, np.eye(classes)[labels], metric="chebyshev")
    rows, columns = linear_sum_assignment(full_cost)
    expected = full_cost[rows, columns]
    observed, detail = optimal_transport_costs(probability, prior)
    assert observed.mean() == pytest.approx(expected.mean())
    np.testing.assert_allclose(np.sort(observed), np.sort(expected))
    assert detail["quotas"] == quotas.tolist()
    assert observed.mean() >= 1 - probability.max(1).mean() - 1e-12
    assert sum(quotas) == len(probability)


def test_transport_detects_class_collapse_and_allows_zero_prior_classes():
    collapsed = np.tile([1.0, 0.0, 0.0], (12, 1))
    costs, _ = optimal_transport_costs(collapsed, np.array([0.5, 0.5, 0.0]))
    assert costs.mean() == 0.5
    accepted = fit_acceptance_rule(-costs, 0.75)
    assert accepted_fraction(-costs, accepted) == 0.75


def test_mano_matches_paper_softtrun_and_power_mean_in_both_branches():
    for logits in (
        np.array([[0.0, 1.0, -1.0], [1.0, 0.0, 2.0]]),
        np.array([[20.0, -20.0], [0.0, 40.0]]),
    ):
        observed, detail = mano(logits)
        phi = np.mean(logsumexp(logits, axis=1) - logits.mean(1))
        if phi <= 5:
            values = 1 + logits + logits**2 / 2
            expected = values / values.sum(1, keepdims=True)
            assert detail["normalization"] == "quadratic_taylor"
        else:
            expected = softmax(logits, axis=1)
            assert detail["normalization"] == "softmax"
        assert observed == pytest.approx(np.mean(expected**4) ** 0.25)
    assert mano(np.zeros((8, 3)))[0] == pytest.approx(1 / 3)


def test_leep_recognizes_predictive_class_mapping_and_uninformative_predictions():
    y = np.tile(np.arange(3), 4)
    assert leep(np.eye(3)[y], y) == pytest.approx(0)
    assert leep(np.eye(3)[(y + 1) % 3], y) == pytest.approx(0)
    assert leep(np.full((12, 3), 1 / 3), y) == pytest.approx(-np.log(3))
    assert leep(np.tile([1.0, 0.0, 0.0], (12, 1)), y) == pytest.approx(-np.log(3))


def test_all_literature_methods_have_explicit_coverage_and_information_budgets():
    features, _, labels, groups, split, probe, _ = synthetic()
    result = score_metrics(features, labels, groups, split, probe, configured(), 0)
    assert len(result["scores"]) == 59
    assert not result["unavailable"]
    assert all(np.isfinite(v) for v in result["scores"].values())
    assert set(result["scores"]) == set(metric_catalog(configured()))
    assert sum("target" not in requirements(n) for n in result["scores"]) == 31
    assert sum("target" in requirements(n) for n in result["scores"]) == 28
    assert requirements("literature__target__nuclear_norm__source_temperature") == {"target"}
    assert requirements("literature__target__cot__source_temperature__source_reference") == {
        "source",
        "target",
    }
    assert requirements("literature__target__cott__validation_temperature__source_reference") == {
        "source",
        "validation",
        "target",
    }
    assert requirements("literature__validation__atc_mc__uncalibrated__source_reference") == {
        "source",
        "validation",
    }


@pytest.mark.parametrize("classes", [3, 4, 5])
def test_literature_scoring_supports_each_multiclass_task(classes):
    _, _, _, groups, split, _, _ = synthetic()
    y = np.arange(len(groups)) % classes
    features = np.eye(classes)[y] + np.random.default_rng(8).normal(0, 0.1, (len(y), classes))
    train = split["train"]
    model = pipeline(1.0, {"max_iter": 2000}).fit(features[train], y[train])
    probe = Probe(model, 1.2, 1.0, 1.0, classes)
    labels = y.copy()
    labels[np.r_[split["target_test"], split["id_test"]]] = -1
    result = score_metrics(features, labels, groups, split, probe, configured(), 0)
    assert len(result["scores"]) == 59
    assert not result["unavailable"]
    for name, spec in metric_specs(configured()).items():
        value = result["scores"][name]
        assert value <= 0 if spec["method"] == "leep" else 0 <= value <= 1 + 1e-12


def test_a_scores_do_not_access_target_features_or_validation_outcome_labels():
    features, _, labels, groups, split, probe, _ = synthetic()
    names = [n for n in metric_specs(configured()) if "target" not in requirements(n)]
    permitted = set(
        np.r_[split["reference"], split["validation_geometry"], split["validation_outcome"]]
    )

    class DevelopmentFeaturesOnly:
        def __getitem__(self, rows):
            assert set(rows) <= permitted
            return features[rows]

    before = score_metrics(
        DevelopmentFeaturesOnly(), labels, groups, split, probe, configured(), 0, names
    )
    changed_labels = labels.copy()
    changed_labels[split["validation_outcome"]] = 1 - labels[split["validation_outcome"]]
    after = score_metrics(
        DevelopmentFeaturesOnly(), changed_labels, groups, split, probe, configured(), 0, names
    )
    assert before == after
    assert not before["unavailable"]
    for name, detail in before["diagnostics"].items():
        if name != "temperatures":
            assert detail["target_labels_used"] is False


def test_forbidden_truth_is_rejected_before_reading_features():
    _, truth, labels, groups, split, _, _ = synthetic()
    labels[split["target_test"]] = truth[split["target_test"]]
    with pytest.raises(PermissionError, match="hidden"):
        score_metrics(None, labels, groups, split, None, configured(), 0)


def test_transport_failure_does_not_remove_other_criteria(monkeypatch):
    features, _, labels, groups, split, probe, _ = synthetic()

    def fail(*args):
        raise ValueError("synthetic LP failure")

    monkeypatch.setattr("experiments.model_selection.metrics.optimal_transport_costs", fail)
    result = score_metrics(features, labels, groups, split, probe, configured(), 0)
    for name, spec in metric_specs(configured()).items():
        if spec["method"] in {"cot", "cott"}:
            assert result["scores"][name] is None
            assert "synthetic LP failure" in result["unavailable"][name]
        else:
            assert result["scores"][name] is not None


@pytest.mark.parametrize(
    "options",
    [
        {"methods": ["fake"]},
        {"methods": ["cot"], "calibrations": ["uncalibrated"]},
        {"methods": ["nuclear_norm"]},
        {"transport_samples": 0},
        {"mano_p": 1},
        {"mano_eta": -1},
        {"temperature_bounds": [2, 10]},
        {"references": ["target_test"]},
        {"calibrations": ["target_temperature"]},
    ],
)
def test_invalid_literature_budgets_are_rejected(options):
    with pytest.raises(ValueError):
        validate_settings({"literature": options})


def test_full_scoring_preserves_old_scores_and_final_classifier():
    features, _, labels, groups, split, probe, original = synthetic()
    before_prediction, probability = probe.predict(features[split["target_test"]])
    before = score_model(
        features, labels, groups, split, 2, probe, probability, original, sensitivity_settings(), 0
    )
    after = score_model(
        features, labels, groups, split, 2, probe, probability, original, configured(), 0
    )
    assert all(after["scores"][k] == v for k, v in before["scores"].items())
    assert len(after["scores"]) == len(before["scores"]) + 59
    np.testing.assert_array_equal(
        probe.predict(features[split["target_test"]])[0], before_prediction
    )


def test_incremental_run_reuses_all_133_panel_scores_and_never_decodes_target_labels(
    tmp_path, monkeypatch
):
    config_path, parent = make_parent(tmp_path)
    raw = yaml.safe_load(config_path.read_text())
    raw["metrics"] = sensitivity_settings()
    config_path.write_text(yaml.safe_dump(raw))
    config, previous_dir, identity, binding, manifest, parent_seal = load_config(config_path)
    previous = score(config, previous_dir, identity, binding, manifest, parent_seal)
    write_json(previous_dir / "run.json", {"config": config})
    original_hash = file_hash(previous_dir / "scores_manifest.json")
    raw["metrics"] = configured()
    config_path.write_text(yaml.safe_dump(raw))
    new_config, output, new_id, new_binding, manifest, parent_seal = load_config(
        config_path, reuse_override=str(previous_dir)
    )
    check_source(new_config, new_binding, manifest, parent_seal)
    target_labels = parent / "prepared/toy/labels" / f"{token('T')}.npz"
    target_labels.rename(target_labels.with_suffix(".hidden"))

    def forbidden(*args, **kwargs):
        raise AssertionError("Old scores must not be recomputed")

    for method in ("score_model", "validation_prediction_scores", "sensitivity_scores"):
        monkeypatch.setattr(f"experiments.model_selection.workflow.{method}", forbidden)
    added = score(new_config, output, new_id, new_binding, manifest, parent_seal)
    assert score(new_config, output, new_id, new_binding, manifest, parent_seal) == added
    for relative in previous["files"]:
        before = read_json(previous_dir / relative)["result"]
        after = read_json(output / relative)["result"]
        assert all(after["scores"][k] == value for k, value in before["scores"].items())
        assert len(after["scores"]) == len(before["scores"]) + 59
        assert after["diagnostics"]["class_geometry"] == before["diagnostics"]["class_geometry"]
    assert file_hash(previous_dir / "scores_manifest.json") == original_hash
    target_labels.with_suffix(".hidden").rename(target_labels)
    result = evaluate(new_config, output, new_id, new_binding, manifest, parent_seal)
    assert result["criteria_including_random"] == len(previous["metrics"]) + 60
