"""Important invariants for the research pipeline; intentionally not run on creation."""

# ruff: noqa: E402

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

from experiments.metric_prediction.artifacts import (
    digest,
    file_hash,
    read_json,
    token,
    write_json,
    write_npz,
)
from experiments.metric_prediction.data import Cohort
from experiments.metric_prediction.probes import mcc
from experiments.metric_prediction.protocol import verify_predictions
from experiments.metric_prediction.splits import partition
from experiments.model_selection.metrics import legacy_score_metrics as score_metrics
from experiments.model_selection.metrics import mcc_from_confusion, robustness


def test_numpy_scalar_artifacts_preserve_values_and_identity(tmp_path):
    values = {
        "trials": [
            {
                "steps": np.int64(5001),
                "lr": np.float32(0.125),
                "enabled": np.bool_(True),
                "name": np.str_("IRM"),
            }
        ],
        "seed": np.uint32(1),
    }
    expected = {"trials": [{"steps": 5001, "lr": 0.125, "enabled": True, "name": "IRM"}], "seed": 1}
    path = tmp_path / "fit.json"
    write_json(path, values)
    assert read_json(path) == expected
    assert digest(values) == digest(expected) == digest(read_json(path))


@pytest.mark.parametrize("value", [np.float32(np.nan), np.float32(np.inf), float("nan")])
def test_numpy_json_support_keeps_nonfinite_values_forbidden(tmp_path, value):
    path = tmp_path / "fit.json"
    write_json(path, {"valid": True})
    before = path.read_bytes()
    with pytest.raises(ValueError):
        write_json(path, {"invalid": value})
    with pytest.raises(ValueError):
        digest({"invalid": value})
    assert path.read_bytes() == before


def test_json_scalar_support_does_not_stringify_unsupported_objects(tmp_path):
    with pytest.raises(TypeError):
        write_json(tmp_path / "invalid.json", {"object": object()})
    with pytest.raises(TypeError):
        digest({"object": object()})


def test_target_centre_labels_are_never_requested(tmp_path):
    cohort = Cohort.__new__(Cohort)
    cohort.folder = tmp_path
    cohort.rows = [{}, {}, {}, {}]
    cohort.centres = np.asarray(["A", "A", "T", "T"])
    write_npz(
        tmp_path / "labels" / f"{token('A')}.npz", indices=np.asarray([0, 1]), y=np.asarray([0, 1])
    )
    # No T label file exists: valid prediction must not try to open one.
    observed = cohort.label_values(np.asarray([0]), forbidden_centres=("T",))
    np.testing.assert_array_equal(observed, [0, -1, -1, -1])
    with pytest.raises(PermissionError):
        cohort.label_values(np.asarray([2]), forbidden_centres=("T",))


def test_metrics_reject_visible_target_labels_before_computing():
    with pytest.raises(PermissionError):
        score_metrics(
            features=np.zeros((4, 2)),
            labels=np.asarray([0, 1, 0, 1]),
            centres=np.asarray(["A", "A", "T", "T"]),
            groups=np.arange(4),
            train=np.asarray([0]),
            reference=np.asarray([1]),
            geometry=np.asarray([0]),
            target=np.asarray([2, 3]),
            probe=None,
            classes=2,
            settings={},
            seed=0,
        )


def test_robust_biology_has_positive_croma_and_unit_ri():
    features = np.asarray([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    scores, diagnostics = robustness(
        features,
        np.asarray([0, 1, 0, 1]),
        np.asarray(["A", "A", "B", "B"]),
        np.asarray(["g0", "g1", "g2", "g3"]),
        np.arange(4),
        k=1,
        m=1,
        epsilon=1e-8,
    )
    assert diagnostics["ri"] == 1
    assert diagnostics["croma_median"] == 1
    assert scores["croma_tail_risk"] == -1
    assert diagnostics["croma_support"] == 1


def test_same_physical_group_is_excluded_from_typed_neighbours():
    features = np.asarray([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    scores, diagnostics = robustness(
        features,
        np.asarray([0, 1, 0, 1]),
        np.asarray(["A", "A", "B", "B"]),
        np.asarray(["g0", "g1", "g0", "g1"]),
        np.arange(4),
        k=1,
        m=1,
        epsilon=1e-8,
    )
    assert scores["croma_median_risk"] is None
    assert diagnostics["croma_support"] == 0


@pytest.mark.parametrize(
    ("truth", "predicted", "classes"),
    [([0, 0, 1, 1], [0, 1, 1, 1], 2), ([0, 1, 2, 0, 1, 2], [0, 2, 2, 1, 1, 0], 3)],
)
def test_bootstrap_confusion_mcc_agrees_with_sklearn(truth, predicted, classes):
    matrix = np.zeros((classes, classes), dtype=int)
    np.add.at(matrix, (truth, predicted), 1)
    assert mcc_from_confusion(matrix) == pytest.approx(
        mcc(np.asarray(truth), np.asarray(predicted))
    )


def test_partitions_keep_whole_groups_and_full_class_coverage():
    centres = np.repeat(["A", "B"], 24)
    groups = np.repeat(np.arange(24), 2)
    labels = np.tile([0, 0, 1, 1], 12)
    parts = partition(np.arange(48), groups, centres, labels, 2, 7, (0.6, 0.2, 0.2))
    assert sorted(np.concatenate(parts).tolist()) == list(range(48))
    for i, part in enumerate(parts):
        assert set(labels[part]) == {0, 1}
        for other in parts[i + 1 :]:
            assert set(groups[part]).isdisjoint(groups[other])


def test_modified_prediction_artifacts_cannot_be_evaluated(tmp_path):
    path = tmp_path / "prediction.json"
    path.write_text('{"predicted_drop": 0.1}')
    seal = {
        "complete": True,
        "test_labels_used_for_predictions": False,
        "files": {path.name: file_hash(path)},
    }
    verify_predictions(tmp_path, seal)
    path.write_text('{"predicted_drop": 0.2}')
    with pytest.raises(ValueError, match="Frozen prediction changed"):
        verify_predictions(tmp_path, seal)
