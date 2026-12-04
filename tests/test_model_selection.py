"""Synthetic checks for model selection, label isolation, geometry and sealing."""

import csv

import joblib
import numpy as np
import pytest
import yaml
from sklearn.metrics import matthews_corrcoef

from experiments.metric_prediction.artifacts import (
    file_hash,
    read_json,
    token,
    write_csv,
    write_json,
    write_npz,
)
from experiments.metric_prediction.data import Cohort
from experiments.metric_prediction.probes import Probe, pipeline
from experiments.model_selection.evaluation import (
    evaluate,
    paired_regret_interval,
    selection_statistics,
    summarize,
)
from experiments.model_selection.metrics import (
    VALIDATION_PREDICTION_METRICS,
    biological_boundary_aggregation_ablation,
    biological_boundary_overlap_scores,
    biological_boundary_scores,
    biological_boundary_variant_scores,
    biological_case_weights,
    biological_class_bottleneck,
    biological_noise_directions,
    biological_order_concordance,
    biological_radial_boundary_scores,
    biological_radial_cap,
    biological_standardized_boundary_scores,
    biological_threshold_curve,
    class_geometry,
    fit_temperature,
    kernel_mmd_scores,
    logits_for_rows,
    metric_catalog,
    pathorob_curves,
    pathorob_neighbours,
    pathorob_reference,
    pathorob_scores,
    score_model,
    sensitivity_scores,
    snd,
    validation_prediction_scores,
    variant_catalog,
    weighted_mcc,
)
from experiments.model_selection.metrics import validate_sensitivity as validate_settings
from experiments.model_selection.workflow import (
    DEFAULT_METRICS,
    check_source,
    load_config,
    score,
    verify_scores,
)


def settings():
    return {
        **DEFAULT_METRICS,
        "max_samples": 20,
        "pca_components": 4,
        "projections": 8,
        "epsilon": 1e-8,
        "class_samples_per_class": 8,
        "snd_samples": 16,
        "joint_probe": False,
    }


def synthetic():
    rng = np.random.default_rng(52)
    truth = np.tile([0, 1], 70)
    features = rng.normal(0, 0.1, size=(140, 6))
    features[:, 0] += np.where(truth == 0, -2, 2)
    features[:, 1] += 1
    split = {
        "train": np.arange(40),
        "reference": np.arange(40, 60),
        "validation_geometry": np.arange(60, 80),
        "validation_outcome": np.arange(80, 100),
        "target_test": np.arange(100, 120),
        "id_test": np.arange(120, 140),
    }
    groups = np.array([f"case-{i}" for i in range(len(truth))])
    estimator = pipeline(1.0, {"max_iter": 2000}).fit(
        features[split["train"]], truth[split["train"]]
    )
    probe = Probe(estimator, 1.0, 1.0, 1.0, 2)
    labels = truth.copy()
    labels[np.r_[split["target_test"], split["id_test"]]] = -1
    original = {
        "scores": {
            k: 0.1
            for k in (
                "mmd",
                "frechet",
                "sliced_wasserstein",
                "proxy_a_distance",
                "confidence_decrease",
                "entropy_increase",
                "probability_shift",
                "sdr_risk",
                "pathorob_ri_risk",
            )
        },
        "validation_mcc": 1.0,
        "diagnostics": {"source_reference_mcc": 1.0},
    }
    return features, truth, labels, groups, split, probe, original


def test_shared_threshold_curve_matches_explicit_four_confusion_matrices():
    cells = {
        ("reference", 0): np.array([0.0, 2.0, 4.0]),
        ("reference", 1): np.array([-2.0, 0.0, 3.0]),
        ("validation_geometry", 0): np.array([1.0, 2.0, 5.0]),
        ("validation_geometry", 1): np.array([-3.0, -1.0, 2.0]),
    }
    weights = {key: np.array([0.2, 0.3, 0.5]) for key in cells}
    thresholds = np.array([-np.inf, -1.0, 0.0, 1.0, 3.0, np.inf])
    expected = []
    for threshold in thresholds:
        scores = []
        for da in ("reference", "validation_geometry"):
            for db in ("reference", "validation_geometry"):
                a, b = cells[da, 0] >= threshold, cells[db, 1] >= threshold
                scores.append(
                    matthews_corrcoef(
                        np.r_[np.ones(3), np.zeros(3)],
                        np.r_[a, b],
                        sample_weight=np.r_[weights[da, 0], weights[db, 1]],
                    )
                )
        expected.append(min(scores))
    np.testing.assert_allclose(
        biological_threshold_curve(cells, weights, thresholds, "mcc"), expected, atol=1e-12
    )


def test_overlap_metrics_ignore_target_and_assess_independent_case_folds():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True, "class_samples_per_class": 100}
    result = biological_boundary_overlap_scores(
        features, labels, groups, split, None, configured, 0
    )
    assert not result["unavailable"]
    assert all(value == pytest.approx(1.0) for value in result["scores"].values())
    changed = features.copy()
    changed[np.r_[split["target_test"], split["id_test"], split["validation_outcome"]]] = np.nan
    other = biological_boundary_overlap_scores(changed, labels, groups, split, None, configured, 0)
    assert result == other
    # A severe class reversal must eliminate a common biological boundary.
    changed = features.copy()
    changed[split["validation_geometry"], 0] *= -1
    reverse = biological_boundary_overlap_scores(
        changed, labels, groups, split, None, configured, 0
    )
    assert reverse["scores"]["biological_boundary_mcc"] == pytest.approx(0.0)
    assert reverse["scores"]["biological_boundary_crossfit_mcc"] <= 0


def test_source_radial_fit_rejects_a_reversed_extreme_case_without_cleaning_validation():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True, "class_samples_per_class": 100}
    changed = features.copy()
    changed[1, 0] = -1000  # One source-positive extreme reverses its ordinary centroid.
    ordinary = biological_boundary_overlap_scores(
        changed, labels, groups, split, None, configured, 0
    )
    robust = biological_radial_boundary_scores(changed, labels, groups, split, None, configured, 0)
    assert robust["scores"]["biological_boundary_radial_mcc"] == pytest.approx(1.0)
    assert ordinary["scores"]["biological_boundary_mcc"] == pytest.approx(0.0)
    changed[split["validation_geometry"], 0] *= -1
    reversed_validation = biological_radial_boundary_scores(
        changed, labels, groups, split, None, configured, 0
    )
    assert reversed_validation["scores"]["biological_boundary_radial_mcc"] == pytest.approx(0.0)
    assert robust["diagnostics"]["source_reference_and_validation_winsorized"] is False


def test_radial_source_cap_is_rotation_translation_and_scale_equivariant():
    rng = np.random.default_rng(951)
    values = rng.normal(size=(40, 6))
    values[0] *= 100
    weights = np.ones(len(values)) / len(values)
    rotation, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    expected, _ = biological_radial_cap(values, weights, 1e-8)
    actual, _ = biological_radial_cap(7 * values @ rotation + 5, weights, 1e-8)
    np.testing.assert_allclose(actual, 7 * expected @ rotation + 5, atol=1e-6)
    constant = np.full((128, 8), 8.0)
    with np.errstate(all="raise"):
        capped, _ = biological_radial_cap(constant, np.ones(128) / 128, 1e-8)
    np.testing.assert_array_equal(capped, constant)


def test_crossfit_unavailability_does_not_hide_full_sample_geometry():
    features, _, labels, groups, split, _, _ = synthetic()
    groups[split["validation_geometry"]] = "one-validation-patient"
    configured = {**settings(), "biological_boundary": True}
    scores = biological_boundary_overlap_scores(
        features, labels, groups, split, None, configured, 0
    )
    assert scores["scores"]["biological_boundary_mcc"] == pytest.approx(1.0)
    assert scores["scores"]["biological_boundary_crossfit_mcc"] is None
    assert set(scores["unavailable"]) == {"biological_boundary_crossfit_mcc"}


def test_biological_boundary_ignores_unused_data_and_preserves_coordinate_invariances():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True}

    def calculate(values):
        result = biological_boundary_scores(values, labels, groups, split, None, configured, 0)
        assert not result["unavailable"]
        return result["scores"]["biological_boundary_margin"]

    baseline = calculate(features)
    assert baseline > 0.9
    changed = features.copy()
    changed[np.r_[split["target_test"], split["id_test"], split["validation_outcome"]]] = np.nan
    assert calculate(changed) == baseline
    rotation, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(6, 6)))
    assert calculate(features @ rotation) == pytest.approx(baseline)
    assert calculate(7 * features + 13) == pytest.approx(baseline)


def test_biological_boundary_detects_class_collapse_reversal_and_harmful_shift():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True}

    def calculate(values):
        return biological_boundary_scores(values, labels, groups, split, None, configured, 0)[
            "scores"
        ]["biological_boundary_margin"]

    baseline = calculate(features)
    shifted = features.copy()
    shifted[split["validation_geometry"], 0] += 8
    reversed_values = features.copy()
    reversed_values[split["validation_geometry"], 0] *= -1
    collapsed = features.copy()
    collapsed[split["validation_geometry"], 0] = 0
    assert calculate(shifted) < 0
    assert calculate(reversed_values) < 0
    assert calculate(collapsed) < baseline
    # A large acquisition shift exactly orthogonal to the biological contrast
    # must not be punished merely for making centres easy to identify.
    simple = np.zeros_like(features)
    simple[:, 0] = features[:, 0]
    nuisance = simple.copy()
    nuisance[split["validation_geometry"], 1] = 100
    assert calculate(nuisance) == calculate(simple)


def test_boundary_aggregation_isolates_cross_domain_shift_without_refitting():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True}
    baseline = biological_boundary_scores(features, labels, groups, split, None, configured, 0)
    before = biological_boundary_aggregation_ablation(baseline["diagnostics"])
    shifted = features.copy()
    shifted[split["validation_geometry"], 0] += 8
    after_fit = biological_boundary_scores(shifted, labels, groups, split, None, configured, 0)
    after = biological_boundary_aggregation_ablation(after_fit["diagnostics"])
    assert before["scores"]["shared_min"] == baseline["scores"]["biological_boundary_margin"]
    assert after["scores"]["shared_min"] == after_fit["scores"]["biological_boundary_margin"]
    # A common translation preserves class gaps within BOTH domains. Only the
    # cross-domain comparisons detect incompatible boundary locations.
    for name in ("source_only", "validation_only", "within_mean", "within_min"):
        assert after["scores"][name] == pytest.approx(before["scores"][name])
        assert after["scores"][name] > 0.9
    assert after["scores"]["shared_min"] < 0
    assert after["cross_limited_pair_fraction"] == 1
    assert after_fit["diagnostics"]["source_noise"] == baseline["diagnostics"]["source_noise"]


def test_boundary_aggregation_rejects_missing_or_corrupt_comparisons():
    import copy

    features, _, labels, groups, split, _, _ = synthetic()
    result = biological_boundary_scores(
        features, labels, groups, split, None, {**settings(), "biological_boundary": True}, 0
    )
    missing = copy.deepcopy(result["diagnostics"])
    missing["class_pairs"][0]["comparisons"].pop()
    with pytest.raises(ValueError, match="four original"):
        biological_boundary_aggregation_ablation(missing)
    corrupt = copy.deepcopy(result["diagnostics"])
    corrupt["class_pairs"][0]["comparisons"][0]["margin"] = -10
    with pytest.raises(ValueError, match="Inconsistent"):
        biological_boundary_aggregation_ablation(corrupt)
    collapsed = {
        "estimator": "shared_biological_boundary_v1",
        "class_pairs": [{"classes": [0, 1], "margin": 0.0, "collapsed_axis": True}],
    }
    ablated = biological_boundary_aggregation_ablation(collapsed)
    assert set(ablated["scores"].values()) == {0.0}
    assert ablated["cross_domain_penalty"] == 0


def test_biological_boundary_enforces_case_separation_and_has_explicit_budget():
    from experiments.model_selection.metrics import requirements

    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True}
    groups[split["reference"][0]] = groups[split["train"][0]]
    result = biological_boundary_scores(features, labels, groups, split, None, configured, 0)
    assert result["scores"]["biological_boundary_margin"] is None
    assert "disjoint" in result["unavailable"]["biological_boundary_margin"]
    assert requirements("biological_boundary_margin") == {"source", "validation"}
    weights = biological_case_weights(np.array(["a", "a", "b"]))
    np.testing.assert_allclose(weights, [0.25, 0.25, 0.5])


def test_biological_boundary_multiclass_does_not_depend_on_label_names():
    rng = np.random.default_rng(51)
    labels = np.tile(np.arange(3), 60)
    values = 4 * np.eye(3)[labels] + rng.normal(0, 0.1, size=(180, 3))
    groups = np.arange(len(labels)).astype(str)
    split = {
        "train": np.arange(60),
        "reference": np.arange(60, 120),
        "validation_geometry": np.arange(120, 180),
    }
    configured = {**settings(), "biological_boundary": True, "class_samples_per_class": 100}
    first = biological_boundary_scores(values, labels, groups, split, None, configured, 0)
    other = biological_boundary_scores(values, 2 - labels, groups, split, None, configured, 0)
    assert len(first["diagnostics"]["class_pairs"]) == 3
    assert first["scores"] == pytest.approx(other["scores"])


def test_sbbm_weighting_ablation_keeps_samples_and_matches_for_single_patch_groups():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True, "class_samples_per_class": 12}
    case = biological_boundary_scores(features, labels, groups, split, None, configured, 0)
    patch = biological_boundary_scores(
        features, labels, groups, split, None, configured, 0, weighting="patch"
    )
    assert case["scores"] == pytest.approx(patch["scores"], abs=1e-12)
    assert case["diagnostics"]["cells"] == patch["diagnostics"]["cells"]
    assert case["diagnostics"]["equal_case_weights"] is True
    assert patch["diagnostics"]["equal_case_weights"] is False
    for row in case["diagnostics"]["cells"].values():
        assert row["weight_tv_from_uniform"] == pytest.approx(0)
    with pytest.raises(ValueError, match="weighting"):
        biological_boundary_scores(
            features, labels, groups, split, None, configured, 0, weighting="invalid"
        )


def test_sbbm_patch_weights_change_uneven_groups_without_changing_sampled_rows():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True, "class_samples_per_class": 128}
    # Class-zero reference has one group with 8 patches and two singleton groups.
    groups[split["reference"][::2][:8]] = "large-reference-case"
    case = biological_boundary_scores(features, labels, groups, split, None, configured, 0)
    patch = biological_boundary_scores(
        features, labels, groups, split, None, configured, 0, weighting="patch"
    )
    for cell in case["diagnostics"]["cells"]:
        assert (
            case["diagnostics"]["cells"][cell]["sampled_rows_sha256"]
            == patch["diagnostics"]["cells"][cell]["sampled_rows_sha256"]
        )
    assert case["diagnostics"]["cells"]["reference/class_0"]["weight_tv_from_uniform"] > 0.4
    assert patch["diagnostics"]["cells"]["reference/class_0"]["weight_tv_from_uniform"] == 0
    assert (
        abs(
            case["scores"]["biological_boundary_margin"]
            - patch["scores"]["biological_boundary_margin"]
        )
        > 1e-8
    )


def test_sampling_ablation_rank_stability_gives_tasks_equal_weight():
    from experiments.model_selection.ablation import sampling_weighting_stability

    rows = []
    for task, targets in (("a", ["t1"]), ("b", ["t1", "t2"])):
        for target in targets:
            for i, model in enumerate(("m1", "m2", "m3")):
                rows.append(
                    {
                        "head": "linear",
                        "cohort": task,
                        "target": target,
                        "validation": "v",
                        "model": model,
                        "scores": {"cap128_group": i, "cap128_patch": i if task == "a" else -i},
                    }
                )
    summary = sampling_weighting_stability(
        rows, ["cap128_group", "cap128_patch"], ["m1", "m2", "m3"]
    )
    assert summary[0]["rank_agreement"] == pytest.approx(1)
    assert summary[1]["rank_agreement"] == pytest.approx(0)
    assert summary[1]["paired_weight_rank_agreement"] == pytest.approx(0)


def test_biological_noise_normalization_matches_dense_covariance_solution():
    rng = np.random.default_rng(22)
    sampled = {("train", c): rng.normal(size=(12, 5)) + c for c in range(3)}
    weights = {("train", c): np.full(12, 1 / 12) for c in range(3)}
    means = {c: sampled["train", c].mean(0) for c in range(3)}
    axes, detail = biological_noise_directions(sampled, weights, means, np.arange(3), 1e-8)
    residual = np.concatenate([sampled["train", c] - means[c] for c in range(3)])
    covariance = residual.T @ residual / len(residual)
    shrinkage = detail["noise_shrinkage"]
    covariance = (1 - shrinkage) * covariance + (shrinkage * np.trace(covariance) / 5 * np.eye(5))
    contrasts = np.column_stack([means[a] - means[b] for a, b in [(0, 1), (0, 2), (1, 2)]])
    expected = np.linalg.solve(covariance, contrasts)
    expected /= np.linalg.norm(expected, axis=0)
    np.testing.assert_allclose(axes, expected, atol=1e-12)


def test_biological_order_concordance_is_weighted_and_tie_aware():
    positive, negative = np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 3.0])
    wp, wn = np.array([0.2, 0.3, 0.5]), np.array([0.5, 0.3, 0.2])
    brute = sum(
        wp[i] * wn[j] * (float(a > b) + 0.5 * float(a == b))
        for i, a in enumerate(positive)
        for j, b in enumerate(negative)
    )
    assert biological_order_concordance(positive, negative, wp, wn) == pytest.approx(brute)
    assert biological_order_concordance(np.zeros(3), np.zeros(3), wp, wn) == pytest.approx(0.5)
    assert biological_class_bottleneck({(0, 1): 0.1, (0, 2): 0.9, (1, 2): 0.8}, range(3)) == (
        pytest.approx((0.1 + 0.1 + 0.8) / 3)
    )


def test_biological_variants_ignore_target_and_use_separate_consensus_cases():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True}
    expected = biological_boundary_variant_scores(
        features, labels, groups, split, None, configured, 0
    )
    assert not expected["unavailable"]
    assert len(expected["scores"]) == 3
    assert all(v > 0.9 for v in expected["scores"].values())
    changed = features.copy()
    changed[np.r_[split["target_test"], split["id_test"]]] = np.nan
    actual = biological_boundary_variant_scores(changed, labels, groups, split, None, configured, 0)
    assert actual["scores"] == expected["scores"]
    detail = actual["diagnostics"]["consensus"]
    assert detail["fitting_partitions"] == ["train", "validation_geometry"]
    assert detail["evaluation_partitions"] == ["reference", "validation_outcome"]
    # Source-only distributional scoring must not require V-outcome features or labels.
    changed[split["validation_outcome"]] = np.nan
    hidden = labels.copy()
    hidden[split["validation_outcome"]] = -1
    isolated = biological_boundary_variant_scores(
        changed,
        hidden,
        groups,
        split,
        None,
        configured,
        0,
        names={"biological_boundary_rank"},
    )
    assert (
        isolated["scores"]["biological_boundary_rank"]
        == expected["scores"]["biological_boundary_rank"]
    )


def test_biological_variant_axes_are_coordinate_invariant_and_detect_transfer_failure():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True}

    def calculate(values):
        return biological_boundary_variant_scores(
            values, labels, groups, split, None, configured, 0
        )["scores"]

    expected = calculate(features)
    rotation, _ = np.linalg.qr(np.random.default_rng(11).normal(size=(6, 6)))
    assert calculate(features @ rotation + 7) == pytest.approx(expected)
    changed = features.copy()
    changed[np.r_[split["validation_geometry"], split["validation_outcome"]], 0] += 10
    assert all(v < 0 for v in calculate(changed).values())
    overlapping = groups.copy()
    overlapping[split["validation_outcome"][0]] = groups[split["validation_geometry"][0]]
    invalid = biological_boundary_variant_scores(
        features,
        labels,
        overlapping,
        split,
        None,
        configured,
        0,
        names={"biological_boundary_consensus_rank"},
    )
    assert invalid["scores"]["biological_boundary_consensus_rank"] is None
    assert "disjoint" in invalid["unavailable"]["biological_boundary_consensus_rank"]


def test_consensus_axes_remove_fitting_centre_offsets_without_changing_measurement():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True}
    names = {"biological_boundary_consensus_margin", "biological_boundary_consensus_rank"}
    expected = biological_boundary_variant_scores(
        features, labels, groups, split, None, configured, 0, names=names
    )
    changed = features.copy()
    # Only the fitting centre's common offset changes. Biological contrasts and
    # the independent measurement cases are unchanged.
    changed[split["validation_geometry"]] += np.arange(features.shape[1]) * 10
    actual = biological_boundary_variant_scores(
        changed, labels, groups, split, None, configured, 0, names=names
    )
    assert actual["scores"] == pytest.approx(expected["scores"], abs=1e-9)


def test_standardized_sbbm_is_feature_unit_invariant_and_does_not_read_forbidden_data():
    features, _, labels, groups, split, _, _ = synthetic()
    configured = {**settings(), "biological_boundary": True}

    def calculate(values):
        measured = biological_standardized_boundary_scores(
            values, labels, groups, split, None, configured, 0
        )
        assert not measured["unavailable"]
        assert measured["diagnostics"]["validation_outcome_used"] is False
        return measured["scores"]["biological_boundary_standardized"]

    baseline = calculate(features)
    changed = features * np.array([0.001, 1000, 0.01, 10, 1, 3]) + 7
    changed[np.r_[split["target_test"], split["id_test"], split["validation_outcome"]]] = np.nan
    assert calculate(changed) == pytest.approx(baseline)
    shifted = features.copy()
    shifted[split["validation_geometry"], 0] += 8
    assert calculate(shifted) < 0


def test_select_best_absolute_mcc_rather_than_smallest_drop():
    # Weak A drops .01; stronger B drops .05 but remains the better target model.
    truth = [0.74, 0.90]
    correct = selection_statistics([0.74, 0.90], truth)
    wrong_objective = selection_statistics([-0.01, -0.05], truth)
    assert correct["chosen"] == [1]
    assert correct["regret"] == 0
    assert wrong_objective["regret"] == pytest.approx(0.16)


def test_numerical_score_ties_use_random_expectation_not_model_order():
    a = selection_statistics([0, 0, 0], [0.1, 0.4, 0.7])
    b = selection_statistics([0, 0, 0], [0.7, 0.1, 0.4])
    assert a["top1"] == b["top1"] == pytest.approx(1 / 3)
    assert a["regret"] == b["regret"] == pytest.approx(0.3)
    assert a["spearman"] is None
    assert a["pairwise_accuracy"] == 0.5


def test_class_alignment_detects_label_swaps_that_marginal_distance_cannot():
    rng = np.random.default_rng(11)
    y = np.repeat([0, 1], 12)
    x = rng.normal(0, 0.03, size=(24, 4))
    x[:, 0] += np.where(y == 0, -1, 1)
    aligned, _, _ = class_geometry(x, y, x.copy(), y, 2, settings())
    swapped, _, _ = class_geometry(x, y, x.copy(), 1 - y, 2, settings())
    assert aligned["negative_class_mmd_mean"] == pytest.approx(0.0)
    assert swapped["negative_class_mmd_mean"] < -0.1
    assert aligned["class_direction_alignment"] > 0.99
    assert swapped["class_direction_alignment"] < -0.99
    assert aligned["draft_centroid_sdr_worst"] > swapped["draft_centroid_sdr_worst"]


def test_pathorob_reference_balances_cells_without_accessing_outcome_or_target_labels():
    _, _, labels, groups, split, _, _ = synthetic()
    centres = np.array(["s"] * 60 + ["v"] * 40 + ["t"] * 20 + ["s"] * 20)
    panels, candidates, detail = pathorob_reference(
        labels, centres, groups, split, 2, settings(), 0, "toy"
    )
    assert len(panels) == 1
    rows = panels[0]
    assert detail["patches_per_cell"] == 10
    assert all(
        np.sum((labels[rows] == c) & (centres[rows] == d)) == 10
        for c in range(2)
        for d in ("s", "v")
    )
    assert not np.isin(
        rows, np.r_[split["validation_outcome"], split["target_test"], split["id_test"]]
    ).any()
    assert candidates[0] == 1 and candidates[-1] <= len(rows) - 1
    capped = {**settings(), "pathorob": {"max_patches_per_cell": 3}}
    assert len(pathorob_reference(labels, centres, groups, split, 2, capped, 0, "toy")[0][0]) == 12


def test_pathorob_curves_match_brute_force_group_excluded_counts_and_majority_votes():
    rng = np.random.default_rng(94)
    x = rng.normal(size=(24, 6))
    y = np.tile([0, 0, 1, 1], 6)
    centres = np.repeat(["a", "b"], 12)
    groups = np.repeat(np.arange(12), 2)
    candidates = np.array([1, 3, 5])
    so, os, accuracy = pathorob_curves(x, y, centres, groups, [np.arange(24)], candidates)
    normalized = x / np.linalg.norm(x, axis=1, keepdims=True)
    expected_so, expected_os, correct = np.zeros(5), np.zeros(5), np.zeros(3)
    for i in range(len(x)):
        eligible = np.flatnonzero(groups != groups[i])
        nearest = eligible[
            np.argsort(np.linalg.norm(normalized[eligible] - normalized[i], axis=1))
        ][:5]
        for k in range(1, 6):
            neighbours = nearest[:k]
            expected_so[k - 1] += np.sum(
                (y[neighbours] == y[i]) & (centres[neighbours] != centres[i])
            )
            expected_os[k - 1] += np.sum(
                (y[neighbours] != y[i]) & (centres[neighbours] == centres[i])
            )
        for j, k in enumerate(candidates):
            correct[j] += np.bincount(y[nearest[:k]], minlength=2).argmax() == y[i]
    np.testing.assert_array_equal(so, expected_so)
    np.testing.assert_array_equal(os, expected_os)
    np.testing.assert_allclose(accuracy, correct / len(x))


@pytest.mark.parametrize("k", [1, 3, 9, 20])
def test_pathorob_partial_sort_exactly_matches_stable_full_sort_with_ties(k):
    distance = np.random.default_rng(92).integers(0, 5, size=(12, 30)).astype(float)
    distance[:, -5:] = np.inf
    expected = np.argsort(distance, axis=1, kind="stable")[:, :k]
    np.testing.assert_array_equal(pathorob_neighbours(distance, k), expected)


def test_pathorob_uses_all_anchors_one_shared_k_and_no_target_features():
    features, _, labels, groups, split, _, _ = synthetic()
    centres = np.array(["s"] * 60 + ["v"] * 40 + ["t"] * 20 + ["s"] * 20)
    permitted = np.r_[split["train"], split["reference"], split["validation_geometry"]]

    class PermittedFeatures:
        def __getitem__(self, rows):
            assert np.isin(rows, permitted).all(), "Forbidden embedding access"
            return features[rows]

    result = pathorob_scores(
        {"a": PermittedFeatures(), "b": PermittedFeatures()},
        labels,
        centres,
        groups,
        split,
        2,
        settings(),
        0,
        cohort="toy",
    )
    for item in result.values():
        assert item["scores"]["pathorob_ri"] == 1
        detail = item["diagnostics"]
        assert detail["anchors"] == 40
        assert detail["all_selected_rows_are_anchors"]
        assert detail["target_inputs_used"] is False
        assert detail["k"] == np.median(list(detail["model_optimal_k"].values()))
    assert result["a"]["diagnostics"]["k"] == result["b"]["diagnostics"]["k"]


def test_pathorob_tcga_pairs_and_tolkach_pooled_centre_exclusion():
    _, _, labels, groups, split, _, _ = synthetic()
    centres = np.array(["s1"] * 30 + ["s2"] * 30 + ["v"] * 40 + ["t"] * 40, dtype=object)
    panels, _, detail = pathorob_reference(labels, centres, groups, split, 2, settings(), 0, "tcga")
    assert detail["mode"] == "paired_2x2"
    assert len(panels) == 3
    assert all(len(np.unique(centres[p])) == 2 for p in panels)
    assert len({len(p) for p in panels}) == 1
    centres[centres == "s2"] = "TCGA"
    panels, _, detail = pathorob_reference(
        labels, centres, groups, split, 2, settings(), 0, "tolkach_esca"
    )
    assert detail["pooled_tcga_excluded"]
    assert not any("TCGA" in str(d) for d in centres[panels[0]])
    assert len(np.unique(centres[panels[0]])) == 2


def test_pathorob_camelyon_includes_all_development_pairs_and_validation():
    _, _, labels, groups, split, _, _ = synthetic()
    centres = np.array(["RUMC"] * 30 + ["UMCU"] * 30 + ["other"] * 40 + ["target"] * 40)
    panels, _, detail = pathorob_reference(
        labels, centres, groups, split, 2, settings(), 0, "camelyon"
    )
    assert detail["mode"] == "paired_2x2"
    assert len(panels) == 3
    assert {tuple(p["centres"]) for p in detail["panels"]} == {
        ("RUMC", "UMCU"),
        ("RUMC", "other"),
        ("UMCU", "other"),
    }
    assert set(centres[np.concatenate(panels)]) == {"RUMC", "UMCU", "other"}
    assert all(len(np.unique(centres[p])) == 2 for p in panels)
    assert len({len(p) for p in panels}) == 1


def test_camelyon_ri_refresh_preserves_other_scores_and_resumes(tmp_path, monkeypatch):
    from experiments.model_selection import workflow

    parent = tmp_path / "parent"
    previous = tmp_path / "old"
    write_json(parent / "prepared.json", {"files": {}})
    write_json(parent / "predictions_manifest.json", {"complete": True})
    binding = {
        "parent_prepared_sha256": file_hash(parent / "prepared.json"),
        "parent_predictions_sha256": file_hash(parent / "predictions_manifest.json"),
    }
    config = {"input_run": str(parent), "metrics": {}}
    write_json(previous / "run.json", {"identity": "old", "binding": binding, "config": config})
    plan = {"key": "p", "seed": 0, "target": "T"}
    episodes = [{"cohort": c, "plan": plan} for c in ("camelyon", "tcga")]
    files = {}
    for episode in episodes:
        for model in ("a", "b"):
            relative = f"scores/{episode['cohort']}/p/{model}.json"
            write_json(
                previous / relative,
                {
                    "binding": {
                        "identity": "old",
                        "cohort": episode["cohort"],
                        "plan": plan,
                        "model": model,
                    },
                    "result": {
                        "scores": {"pathorob_ri": 0.1, "other": 0.7},
                        "unavailable": {},
                        "diagnostics": {"pathorob_ri": {"mode": "old"}},
                    },
                },
            )
            files[relative] = file_hash(previous / relative)
    write_json(
        previous / "scores_manifest.json",
        {
            "identity": "old",
            "binding": binding,
            "complete": True,
            "target_labels_used_for_selection": False,
            "models": ["a", "b"],
            "episodes": episodes,
            "files": files,
            "metric_signatures": {"pathorob_ri": "old", "other": "preserved"},
        },
    )

    class FakeCohort:
        centres = np.array(["S", "S", "V", "V", "T"])
        groups = np.arange(5)
        classes = 2

        def __init__(self, *args):
            pass

        def split(self, plan):
            return {
                "train": np.array([0]),
                "reference": np.array([1]),
                "validation_geometry": np.array([2]),
                "validation_outcome": np.array([3]),
            }

        def label_values(self, rows, forbidden_centres):
            assert list(rows) == [0, 1, 2, 3]
            assert forbidden_centres == ("T",)
            return np.array([0, 1, 0, 1, -1])

        def features(self, model):
            return np.zeros((5, 2))

    calls = []

    def calculate(*args, **kwargs):
        calls.append(kwargs["cohort"])
        return {
            m: {
                "scores": {"pathorob_ri": 0.9},
                "unavailable": {},
                "diagnostics": {"mode": "paired_2x2"},
            }
            for m in ("a", "b")
        }

    monkeypatch.setattr(workflow, "Cohort", FakeCohort)
    monkeypatch.setattr(workflow, "pathorob_scores", calculate)
    monkeypatch.setattr(workflow, "signatures", lambda *args: {"pathorob_ri": "new"})
    output = workflow.refresh_camelyon_ri(previous)
    assert calls == ["camelyon"]
    for relative in files:
        before = read_json(previous / relative)["result"]
        after = read_json(output / relative)["result"]
        if "/tcga/" in relative:
            assert before == after
        else:
            assert after["scores"] == {"pathorob_ri": 0.9, "other": 0.7}
        assert file_hash(previous / relative) == files[relative]
    assert read_json(output / "scores_manifest.json")["metric_signatures"]["other"] == "preserved"
    assert workflow.refresh_camelyon_ri(previous) == output
    assert calls == ["camelyon"]


def test_pathorob_shared_k_is_median_even_when_between_grid_values(monkeypatch):
    _, _, labels, groups, split, _, _ = synthetic()
    centres = np.array(["s"] * 60 + ["v"] * 40 + ["t"] * 20 + ["s"] * 20)

    def controlled_curves(model, labels, centres, groups, panels, candidates):
        accuracy = np.zeros(len(candidates))
        accuracy[model] = 1
        return np.arange(1, candidates[-1] + 1), np.ones(candidates[-1]), accuracy

    monkeypatch.setattr("experiments.model_selection.metrics.pathorob_curves", controlled_curves)
    results = pathorob_scores({"a": 0, "b": 1}, labels, centres, groups, split, 2, settings(), 0)
    for result in results.values():
        assert result["diagnostics"]["model_optimal_k"] == {"a": 1, "b": 3}
        assert result["diagnostics"]["k"] == 2
        assert result["scores"]["pathorob_ri"] == pytest.approx(2 / 3)


def test_uniform_importance_weights_reproduce_binary_and_multiclass_mcc():
    for y, pred in [
        (np.array([0, 1, 1, 0]), np.array([0, 1, 0, 0])),
        (np.array([0, 1, 2, 2]), np.array([0, 2, 2, 1])),
    ]:
        assert weighted_mcc(y, pred, np.ones(len(y)), int(y.max() + 1)) == pytest.approx(
            matthews_corrcoef(y, pred)
        )
        weights = np.array([0.2, 3.0, 1.0, 2.0])
        assert weighted_mcc(y, pred, weights, int(y.max() + 1)) == pytest.approx(
            matthews_corrcoef(y, pred, sample_weight=weights)
        )


def test_snd_excludes_self_and_reports_collapsed_output_baseline():
    collapsed = np.tile([0.9, 0.1], (8, 1))
    assert snd(collapsed, 0.05) == pytest.approx(np.log(7))
    clusters = np.repeat([[0.99, 0.01], [0.01, 0.99]], 4, axis=0)
    assert snd(clusters, 0.05) < snd(collapsed, 0.05)


def test_validation_prediction_metrics_access_only_validation_outcome_rows():
    features, _, _, groups, split, probe, _ = synthetic()
    rows = split["validation_outcome"]

    class ValidationFeaturesOnly:
        def __getitem__(self, indices):
            np.testing.assert_array_equal(indices, rows)
            return features[indices]

    scores, detail = validation_prediction_scores(
        ValidationFeaturesOnly(), rows, groups, probe, settings(), 0
    )
    _, probability = probe.predict(features[rows])
    ordered = np.sort(probability, axis=1)
    entropy = -(probability * np.log(probability)).sum(1)
    assert set(scores) == set(VALIDATION_PREDICTION_METRICS)
    assert scores["validation_confidence"] == pytest.approx(probability.max(1).mean())
    assert scores["negative_validation_entropy"] == pytest.approx(-entropy.mean())
    assert scores["validation_margin_mean"] == pytest.approx(
        (ordered[:, -1] - ordered[:, -2]).mean()
    )
    assert scores["validation_margin_q10"] == pytest.approx(
        np.quantile(ordered[:, -1] - ordered[:, -2], 0.1)
    )
    assert set(detail["snd_rows"]) <= set(rows)
    assert detail["validation_labels_used"] is False
    assert detail["target_inputs_used"] is False


def test_validation_prediction_scores_ignore_other_domain_features():
    features, _, _, groups, split, probe, _ = synthetic()
    rows = split["validation_outcome"]
    expected, _ = validation_prediction_scores(features, rows, groups, probe, settings(), 0)
    changed = features.copy()
    changed[np.setdiff1d(np.arange(len(features)), rows)] = np.nan
    observed, _ = validation_prediction_scores(changed, rows, groups, probe, settings(), 0)
    assert observed == expected


def test_visible_target_labels_rejected_before_accessing_features():
    _, truth, labels, groups, split, _, _ = synthetic()
    labels[split["target_test"]] = truth[split["target_test"]]
    with pytest.raises(PermissionError, match="hidden"):
        score_model(None, labels, groups, split, 2, None, None, None, {}, 0)


def test_group_leakage_rejected():
    _, _, labels, groups, split, _, _ = synthetic()
    groups[60] = groups[0]
    with pytest.raises(ValueError, match="overlap"):
        score_model(None, labels, groups, split, 2, None, None, None, {}, 0)


def test_every_metric_has_explicit_score_or_reason_and_zero_weight_matches_validation():
    features, _, labels, groups, split, probe, original = synthetic()
    _, probability = probe.predict(features[split["target_test"]])
    result = score_model(
        features, labels, groups, split, 2, probe, probability, original, settings(), 0
    )
    assert set(result["scores"]) == set(metric_catalog(settings()))
    for name, value in result["scores"].items():
        assert np.isfinite(value) if value is not None else name in result["unavailable"]
    assert result["scores"]["validation_mcc_minus_extra_mmd_w0"] == original["validation_mcc"]
    assert result["scores"]["validation_mcc_minus_target_mmd_w0"] == original["validation_mcc"]
    assert result["scores"]["validation_knn_mcc"] == pytest.approx(1.0)
    assert result["diagnostics"]["target_labels_used"] is False
    assert not any("croma" in name for name in result["scores"])


def test_auxiliary_joint_probe_uses_only_development_labels():
    features, _, labels, groups, split, probe, original = synthetic()
    _, probability = probe.predict(features[split["target_test"]])
    configured = {**settings(), "joint_probe": True}
    result = score_model(
        features, labels, groups, split, 2, probe, probability, original, configured, 0
    )
    assert result["scores"]["joint_probe_mcc"] == 1.0
    assert result["scores"]["negative_joint_probe_error"] == 0.0


def test_multiclass_scores_use_the_same_target_label_budget():
    rng = np.random.default_rng(81)
    truth = np.tile(np.arange(4), 40)
    features = np.eye(4)[truth] + rng.normal(0, 0.02, (160, 4))
    split = {
        "train": np.arange(40),
        "reference": np.arange(40, 64),
        "validation_geometry": np.arange(64, 88),
        "validation_outcome": np.arange(88, 112),
        "target_test": np.arange(112, 136),
        "id_test": np.arange(136, 160),
    }
    labels = truth.copy()
    labels[112:] = -1
    groups = np.arange(len(truth))
    estimator = pipeline(1.0, {"max_iter": 2000}).fit(features[:40], truth[:40])
    probe = Probe(estimator, 1.0, 1.0, 1.0, 4)
    original = synthetic()[-1]
    _, probability = probe.predict(features[split["target_test"]])
    result = score_model(
        features,
        labels,
        groups,
        split,
        4,
        probe,
        probability,
        original,
        {**sensitivity_settings(), "joint_probe": True},
        0,
    )
    assert all(
        value is not None for name, value in result["scores"].items() if name != "pathorob_ri"
    )
    assert "pathorob_ri" in result["unavailable"]
    assert result["scores"]["validation_nearest_centroid_mcc"] == 1.0
    assert result["scores"]["joint_probe_mcc"] == 1.0
    assert len(result["diagnostics"]["class_geometry"]["class_pair_centroid_sdr"]) == 6


def test_failed_metric_does_not_remove_other_methods():
    rows = [
        {
            "cohort": "c",
            "target": "T",
            "validation": "V",
            "model": m,
            "target_mcc": truth,
            "scores": {"available": score, "missing": None},
        }
        for m, truth, score in [("a", 0.6, 0), ("b", 0.9, 1)]
    ]
    comparisons, _ = summarize(rows, ["available", "missing", "random"], ["a", "b"], 1e-12)
    result = {r["metric"]: r for r in comparisons}
    assert result["available"]["top1"] == 1.0
    assert result["missing"]["available"] is False
    assert result["random"]["top1"] == 0.5


def test_paired_regret_comparison_uses_same_settings():
    rows = [{"cohort": "c", "target": "T", "validation": "V", "available": True, "regret": 0.1}]
    baseline = [{**rows[0], "regret": 0.2}, {**rows[0], "validation": "Other", "regret": 0.9}]
    result = paired_regret_interval(rows, baseline, ["c"], 20, 0)
    assert result["paired_settings"] == 1
    assert result["paired_regret_difference"] == pytest.approx(-0.1)


def make_parent(tmp_path):
    """Build a tiny completed parent with arbitrary encoder names/dimensions."""
    features, truth, _, groups, split, probe, original = synthetic()
    parent = tmp_path / "parent"
    prepared = parent / "prepared" / "toy"
    centres = np.full(len(truth), "A")
    centres[np.r_[split["validation_geometry"], split["validation_outcome"]]] = "V"
    centres[split["target_test"]] = "T"
    rows = [
        {
            "row": i,
            "sample_id": str(i),
            "centre": str(centres[i]),
            "group": str(groups[i]),
            "group_kind": "slide",
        }
        for i in range(len(truth))
    ]
    write_csv(prepared / "rows.csv", rows)
    for centre in np.unique(centres):
        indices = np.flatnonzero(centres == centre)
        write_npz(prepared / "labels" / f"{token(centre)}.npz", indices=indices, y=truth[indices])
    plan = {"key": "toy-s0", "seed": 0, "target": "T", "validation": "V"}
    write_npz(prepared / "splits" / "toy-s0.npz", **split)
    geometry = {
        k: settings()[k] for k in ("max_samples", "pca_components", "projections", "epsilon")
    }
    models = ["arbitrary-A", "arbitrary-B"]
    for model in models:
        values = features if model == models[0] else np.c_[features, features[:, :1]]
        np.save(prepared / f"{model}.npy", values)
        estimator = pipeline(1.0, {"max_iter": 2000}).fit(
            values[split["train"]], truth[split["train"]]
        )
        probe = Probe(estimator, 1.0, 1.0, 1.0, 2)
        folder = parent / "predictions" / "toy" / "toy-s0" / model
        folder.mkdir(parents=True)
        joblib.dump(probe, folder / "probe.joblib")
        prediction, probability = probe.predict(values[split["target_test"]])
        write_npz(
            folder / "target_predictions.npz",
            indices=split["target_test"],
            prediction=prediction,
            probability=probability,
        )
        write_json(folder / "results.json", original)
    manifest = {
        "identity": "parent",
        "cohorts": {"toy": {"classes": ["n", "t"], "centres": ["A", "V", "T"], "rows": len(truth)}},
        "files": {
            str(f.relative_to(parent)): file_hash(f) for f in prepared.rglob("*") if f.is_file()
        },
    }
    write_json(parent / "prepared.json", manifest)
    parent_seal = {
        "identity": "parent",
        "complete": True,
        "test_labels_used_for_predictions": False,
        "prepared_sha256": file_hash(parent / "prepared.json"),
        "episodes": [{"cohort": "toy", "plan": plan, "folder": "predictions/toy/toy-s0"}],
        "files": {
            str(f.relative_to(parent)): file_hash(f)
            for f in (parent / "predictions").rglob("*")
            if f.is_file()
        },
    }
    write_json(parent / "predictions_manifest.json", parent_seal)
    write_json(
        parent / "run.json",
        {
            "identity": "parent",
            "config": {
                "models": dict.fromkeys(models, "unused"),
                "seeds": [0],
                "metrics": geometry,
            },
        },
    )
    config = {
        "root": str(tmp_path),
        "input_run": "parent",
        "output": "selection",
        "threads": 1,
        "metrics": settings(),
        "evaluation": {"bootstrap_repetitions": 20, "bootstrap_seed": 0, "tie_tolerance": 1e-12},
    }
    config_path = tmp_path / "selection.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return config_path, parent


def test_end_to_end_scores_without_target_label_file_then_evaluates_and_resumes(
    tmp_path, monkeypatch
):
    config_path, parent = make_parent(tmp_path)
    config, output, identity, binding, manifest, seal = load_config(config_path)
    check_source(config, binding, manifest, seal)
    target_file = parent / "prepared" / "toy" / "labels" / f"{token('T')}.npz"
    hidden = target_file.with_suffix(".hidden")
    target_file.rename(hidden)
    original_access = Cohort.label_values

    def restricted_access(self, allowed_rows, forbidden_centres=()):
        assert forbidden_centres == ("T",)
        return original_access(self, allowed_rows, forbidden_centres)

    with monkeypatch.context() as guarded:
        guarded.setattr(Cohort, "label_values", restricted_access)
        scored = score(config, output, identity, binding, manifest, seal)
        assert score(config, output, identity, binding, manifest, seal) == scored
    hidden.rename(target_file)
    verify_scores(output, scored, identity, binding)
    report = evaluate(config, output, identity, binding, manifest, seal)
    assert report["settings"] == 1
    assert report["model_episodes"] == 2
    with (output / "evaluation" / "selection_by_cohort.csv").open() as f:
        rows = {r["metric"]: r for r in csv.DictReader(f)}
    assert float(rows["validation_mcc"]["coverage"]) == 1.0
    assert float(rows["joint_probe_mcc"]["coverage"]) == 0.0
    parent_hash = file_hash(parent / "predictions_manifest.json")
    one_score = output / next(iter(scored["files"]))
    modified = read_json(one_score)
    modified["result"]["scores"]["validation_mcc"] = 0.123
    write_json(one_score, modified)
    with pytest.raises(ValueError, match="changed"):
        evaluate(config, output, identity, binding, manifest, seal)
    assert file_hash(parent / "predictions_manifest.json") == parent_hash


def test_evaluation_refuses_to_reveal_labels_without_a_complete_seal(tmp_path):
    config_path, _ = make_parent(tmp_path)
    config, output, identity, binding, manifest, seal = load_config(config_path)
    with pytest.raises(FileNotFoundError):
        evaluate(config, output, identity, binding, manifest, seal)


def test_parent_metric_geometry_cannot_silently_change(tmp_path):
    config_path, _ = make_parent(tmp_path)
    config = yaml.safe_load(config_path.read_text())
    config["metrics"]["pca_components"] = 3
    config_path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="equal to parent"):
        load_config(config_path)


def test_reuse_adds_only_validation_scores_without_recomputing_class_metrics(tmp_path, monkeypatch):
    config_path, parent = make_parent(tmp_path)
    config, previous_dir, identity, binding, manifest, parent_seal = load_config(config_path)
    previous = score(config, previous_dir, identity, binding, manifest, parent_seal)
    # Construct a legacy panel lacking precisely the six new validation scores.
    for name in VALIDATION_PREDICTION_METRICS:
        previous["metrics"].pop(name)
    original_scores = {}
    for relative in previous["files"]:
        item = read_json(previous_dir / relative)
        for name in VALIDATION_PREDICTION_METRICS:
            item["result"]["scores"].pop(name)
        original_scores[relative] = item["result"]["scores"].copy()
        write_json(previous_dir / relative, item)
        previous["files"][relative] = file_hash(previous_dir / relative)
    write_json(previous_dir / "scores_manifest.json", previous)
    write_json(previous_dir / "run.json", {"config": config})
    old_hash = file_hash(previous_dir / "scores_manifest.json")
    updated = load_config(config_path, reuse_override=str(previous_dir))
    new_config, output, new_identity, new_binding, manifest, parent_seal = updated
    assert output != previous_dir
    check_source(new_config, new_binding, manifest, parent_seal)
    target_files = list((parent / "predictions").rglob("target_predictions.npz"))
    for path in target_files:
        path.rename(path.with_suffix(".hidden"))

    def forbidden_recomputation(*args, **kwargs):
        raise AssertionError("Existing class/target metrics must not be recomputed")

    monkeypatch.setattr("experiments.model_selection.workflow.score_model", forbidden_recomputation)
    added = score(new_config, output, new_identity, new_binding, manifest, parent_seal)
    for relative in added["files"]:
        values = read_json(output / relative)["result"]["scores"]
        assert all(name in values for name in VALIDATION_PREDICTION_METRICS)
        assert {
            k: v for k, v in values.items() if k not in VALIDATION_PREDICTION_METRICS
        } == original_scores[relative]
    assert file_hash(previous_dir / "scores_manifest.json") == old_hash
    for path in target_files:
        path.with_suffix(".hidden").rename(path)
    report = evaluate(new_config, output, new_identity, new_binding, manifest, parent_seal)
    assert report["criteria_including_random"] == len(previous["metrics"]) + 7


def sensitivity_settings():
    return {
        **settings(),
        "sensitivity": {
            "calibrations": ["uncalibrated", "validation_temperature"],
            "temperature_bounds": [0.1, 10.0],
            "pca_components": [2, 4, 8],
            "rbf_scales": [0.5, 1.0, 2.0],
            "linear_mmd": True,
            "l2_linear_mmd": True,
        },
    }


def test_temperature_variants_preserve_decisions_and_support_multiclass():
    from scipy.special import softmax

    for logits, y in (
        (np.array([[0, 8], [0, -8], [0, 8], [0, -8]]), np.array([1, 0, 0, 1])),
        (np.eye(3)[[0, 1, 2, 0, 1, 2]] * 8, np.array([0, 1, 2, 1, 2, 0])),
    ):
        temperature, detail = fit_temperature(logits, y, [0.1, 10.0])
        assert 1 < temperature <= 10.0
        assert detail["nll_fitted"] < detail["nll_raw"]
        np.testing.assert_array_equal(
            softmax(logits / temperature, axis=1).argmax(1), logits.argmax(1)
        )
    features, _, _, _, split, probe, _ = synthetic()
    probe.temperature = 2.3
    logits = logits_for_rows(features, split["target_test"], probe)
    _, expected = probe.predict(features[split["target_test"]])
    np.testing.assert_allclose(softmax(logits / probe.temperature, axis=1), expected)


def test_kernel_variants_match_existing_multiscale_and_use_only_source_bandwidth():
    from experiments.model_selection.metrics import mmd

    rng = np.random.default_rng(3)
    x, y = rng.normal(size=(12, 4)), rng.normal(1, 2, size=(12, 4))
    values, bandwidth = kernel_mmd_scores(x, y, [0.5, 1.0, 2.0], 1e-8)
    old, old_bandwidth = mmd(x, y, 1e-8)
    assert bandwidth == old_bandwidth
    assert values["multi"] == pytest.approx(old)
    assert len({values[s] for s in (0.5, 1.0, 2.0)}) == 3
    _, changed_bandwidth = kernel_mmd_scores(x, y * 100, [1.0], 1e-8)
    assert changed_bandwidth == bandwidth
    equal, _ = kernel_mmd_scores(x, x.copy(), [1.0], 1e-8)
    assert all(v == pytest.approx(0) for v in equal.values())


def test_sensitivity_label_isolation_geometry_and_calibration_independence():
    from experiments.model_selection.metrics import requirements, unit

    features, _, labels, groups, split, probe, _ = synthetic()
    configured = sensitivity_settings()
    first = sensitivity_scores(features, labels, groups, split, probe, configured, 0)
    assert set(first["scores"]) == set(variant_catalog(configured))
    assert not first["unavailable"]
    detail = first["diagnostics"]
    assert detail["pca8"]["actual_components"] == features.shape[1]
    assert set(detail["pca8"]["fit_rows"]) <= set(split["train"])
    assert detail["pca2"]["fit_rows"] == detail["pca4"]["fit_rows"]
    assert detail["validation_temperature"]["fit_rows"] == split["validation_geometry"].tolist()
    for domain in ("sv", "st"):
        rows = detail[f"rows_{domain}"]
        x, y = unit(features[rows["source"]]), unit(features[rows["destination"]])
        expected = -np.square(x.astype(float).mean(0) - y.astype(float).mean(0)).sum()
        assert first["scores"][f"negative_mmd_{domain}__l2__linear"] == pytest.approx(expected)

    # Target features cannot alter either the fitted calibration or any A selector.
    changed = features.copy()
    changed[split["target_test"]] *= np.arange(1, features.shape[1] + 1) * -10
    second = sensitivity_scores(changed, labels, groups, split, probe, configured, 0)
    assert second["diagnostics"]["validation_temperature"] == detail["validation_temperature"]
    for name, value in first["scores"].items():
        if "target" not in requirements(name):
            assert second["scores"][name] == value
    # Validation outcome labels do not fit the temperature or enter any variant.
    altered_labels = labels.copy()
    altered_labels[split["validation_outcome"]] = 1 - labels[split["validation_outcome"]]
    third = sensitivity_scores(features, altered_labels, groups, split, probe, configured, 0)
    assert third == first

    # With T=1, new probability summaries reproduce the existing formulas.
    old, _ = validation_prediction_scores(
        features, split["validation_outcome"], groups, probe, configured, 0
    )
    for name, value in old.items():
        assert first["scores"][f"{name}__uncalibrated"] == pytest.approx(value)


def test_full_sensitivity_scoring_preserves_all_original_values():
    features, _, labels, groups, split, probe, original = synthetic()
    _, probability = probe.predict(features[split["target_test"]])
    before = score_model(
        features, labels, groups, split, 2, probe, probability, original, settings(), 0
    )
    after = score_model(
        features, labels, groups, split, 2, probe, probability, original, sensitivity_settings(), 0
    )
    assert all(after["scores"][k] == value for k, value in before["scores"].items())
    assert len(after["scores"]) == len(before["scores"]) + 62


def test_calibration_failure_is_local_and_target_truth_is_rejected_first():
    features, truth, labels, groups, split, probe, _ = synthetic()
    labels[split["validation_geometry"]] = 0
    result = sensitivity_scores(features, labels, groups, split, probe, sensitivity_settings(), 0)
    for name, value in result["scores"].items():
        if name.endswith("__validation_temperature"):
            assert (
                value is None and "every permitted biological class" in result["unavailable"][name]
            )
        else:
            assert value is not None
    labels[split["target_test"]] = truth[split["target_test"]]
    with pytest.raises(PermissionError, match="hidden"):
        sensitivity_scores(None, labels, groups, split, None, sensitivity_settings(), 0)


@pytest.mark.parametrize(
    "options",
    [
        {"pca_components": [0]},
        {"pca_components": [4, 4]},
        {"rbf_scales": [0]},
        {"calibrations": ["target_temperature"]},
        {"temperature_bounds": [0, 1]},
        {"temperature_bounds": [2, 10]},
        {"unknown": True},
        {"linear_mmd": "yes"},
    ],
)
def test_invalid_sensitivity_choices_are_rejected(options):
    with pytest.raises(ValueError):
        validate_settings({"sensitivity": options})


def test_reuse_adds_sensitivity_only_preserving_every_completed_score(tmp_path, monkeypatch):
    config_path, parent = make_parent(tmp_path)
    config, previous_dir, identity, binding, manifest, parent_seal = load_config(config_path)
    previous = score(config, previous_dir, identity, binding, manifest, parent_seal)
    # Latest real selection run itself reused an older run: nested provenance is allowed.
    previous["binding"]["reuse_scores_manifest_sha256"] = "earlier-sealed-run"
    write_json(previous_dir / "scores_manifest.json", previous)
    write_json(previous_dir / "run.json", {"config": config})
    old_hash = file_hash(previous_dir / "scores_manifest.json")
    raw = yaml.safe_load(config_path.read_text())
    raw["metrics"] = sensitivity_settings()
    config_path.write_text(yaml.safe_dump(raw))
    updated = load_config(config_path, reuse_override=str(previous_dir))
    new_config, output, new_identity, new_binding, manifest, parent_seal = updated
    check_source(new_config, new_binding, manifest, parent_seal)
    target_file = parent / "prepared" / "toy" / "labels" / f"{token('T')}.npz"
    target_file.rename(target_file.with_suffix(".hidden"))

    def forbid_old_scores(*args, **kwargs):
        raise AssertionError("Completed metrics and classifiers must not be recomputed")

    monkeypatch.setattr("experiments.model_selection.workflow.score_model", forbid_old_scores)
    monkeypatch.setattr(
        "experiments.model_selection.workflow.validation_prediction_scores", forbid_old_scores
    )
    score(new_config, output, new_identity, new_binding, manifest, parent_seal)
    for relative in previous["files"]:
        before = read_json(previous_dir / relative)["result"]
        after = read_json(output / relative)["result"]
        assert all(after["scores"][k] == v for k, v in before["scores"].items())
        assert after["diagnostics"]["class_geometry"] == before["diagnostics"]["class_geometry"]
        assert len(after["scores"]) == len(before["scores"]) + 62
    assert file_hash(previous_dir / "scores_manifest.json") == old_hash
    target_file.with_suffix(".hidden").rename(target_file)
    report = evaluate(new_config, output, new_identity, new_binding, manifest, parent_seal)
    assert report["criteria_including_random"] == len(previous["metrics"]) + 63
