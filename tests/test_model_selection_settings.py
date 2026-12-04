"""Information budgets are functional score dependencies, not target truth access."""

import pytest

from experiments.model_selection.metrics import metric_catalog, requirements
from experiments.model_selection.reporting import split_rows
from experiments.model_selection.workflow import DEFAULT_METRICS


def test_all_current_selectors_have_an_explicit_information_budget():
    catalog = metric_catalog(DEFAULT_METRICS)
    methods = list(catalog) + ["random"] + [f"always_model_{i}" for i in range(5)]
    assert len(methods) == 71
    assert sum("target" not in requirements(m) for m in methods) == 42
    assert sum("target" in requirements(m) for m in methods) == 29


def test_zero_weight_combinations_do_not_require_target_information():
    assert requirements("validation_mcc_minus_target_mmd_w0") == {"validation"}
    assert requirements("validation_mcc_minus_extra_mmd_w0") == {"validation"}
    assert "target" in requirements("validation_mcc_minus_target_mmd_w0p1")


def test_target_available_setting_keeps_target_free_baselines():
    rows = [{"metric": m} for m in ("validation_mcc", "negative_mmd_st", "random")]
    assert split_rows(rows, True) == rows
    assert split_rows(rows, False) == [rows[0], rows[2]]


def test_validation_prediction_metrics_are_target_independent():
    for metric in (
        "validation_confidence",
        "negative_validation_entropy",
        "validation_margin_mean",
        "validation_margin_q10",
        "validation_prediction_mutual_information",
        "validation_snd",
    ):
        assert requirements(metric) == {"validation"}


def test_unclassified_new_metrics_fail_instead_of_silently_assuming_no_target():
    with pytest.raises(ValueError, match="Missing information-budget"):
        requirements("new_unreviewed_metric")


def test_sensitivity_panel_is_partitioned_by_calibration_and_scoring_inputs():
    settings = {
        **DEFAULT_METRICS,
        "pca_components": 64,
        "sensitivity": {
            "calibrations": ["uncalibrated", "validation_temperature"],
            "pca_components": [32, 64, 128],
            "rbf_scales": [0.5, 1, 2],
            "linear_mmd": True,
            "l2_linear_mmd": True,
        },
    }
    methods = list(metric_catalog(settings)) + ["random"] + [f"always_model_{i}" for i in range(5)]
    assert len(methods) == 133
    assert sum("target" not in requirements(m) for m in methods) == 73
    assert sum("target" in requirements(m) for m in methods) == 60
    assert requirements("target_confidence__uncalibrated") == {"target"}
    assert requirements("target_confidence__validation_temperature") == {"validation", "target"}
    assert requirements("validation_snd__validation_temperature") == {"validation"}
    assert requirements("negative_mmd_sv__pca32__rbf_0p5") == {"source", "validation"}
    assert requirements("negative_frechet_st__pca128") == {"source", "target"}
