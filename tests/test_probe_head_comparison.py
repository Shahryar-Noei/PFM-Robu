"""Nonlinear-head behavior, grouped development isolation and matched ranking."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold

from experiments import compare_probe_heads as runner
from experiments.metric_prediction.artifacts import file_hash


def test_nonlinear_heads_capture_xor_with_grouped_source_tuning():
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(64), 4)
    x = np.tile(np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]), (64, 1))
    x = x + rng.normal(0, 0.08, x.shape)
    y = (x[:, 0] * x[:, 1] > 0).astype(int)
    folds = list(StratifiedGroupKFold(2, shuffle=True, random_state=4).split(x, y, groups))
    settings = copy.deepcopy(runner.SETTINGS)
    settings["rbf_svm"]["c_values"] = [1.0]
    settings["mlp"].update(alphas=[0.001], max_iter=400, batch_size=64)
    test = np.array([[-1.0, -1], [-1, 1], [1, -1], [1, 1]])
    for head in ("rbf_svm", "mlp"):
        fitted, detail = runner.fit_head(head, x, y, folds, settings, seed=0)
        assert matthews_corrcoef([1, 0, 0, 1], fitted.predict(test)) == 1
        assert detail["source_cv_mcc"] > 0.9
        assert len(detail["trials"][0]["fold_mcc"]) == 2
        assert detail["fit_classes"] == [0, 1]
        if head == "mlp":
            assert not fitted[-1].early_stopping


def test_plan_selection_is_deterministic_and_covers_different_targets():
    plans = [{"target": a, "validation": b, "seed": 0} for a in "ABCD" for b in "ABCD" if a != b]
    spec = {"plans": plans}
    assert [(p["target"], p["validation"]) for p in runner.choose_plans(spec, 0, 2)] == [
        ("A", "B"),
        ("D", "A"),
    ]
    assert runner.choose_plans(spec, 0, 0) == plans
    with pytest.raises(ValueError, match="No saved"):
        runner.choose_plans(spec, 5, 2)


def test_saved_source_folds_reject_patient_leakage(tmp_path):
    folder = tmp_path / "prepared" / "test"
    (folder / "source_cv").mkdir(parents=True)
    path = folder / "source_cv" / "s0.npz"
    np.savez(path, train_0=[0, 1], validation_0=[2, 3], train_1=[2, 3], validation_1=[0, 1])
    manifest = {"files": {"prepared/test/source_cv/s0.npz": file_hash(path)}}
    cohort = SimpleNamespace(folder=folder, groups=np.array(["a", "a", "b", "b"]), classes=2)
    plan = {"key": "s0", "source_cv_folds": 2}
    split = {"train": np.arange(4)}
    labels = np.array([0, 1, 0, 1])
    folds = runner.source_folds(cohort, plan, split, labels, manifest)
    assert len(folds) == 2
    cohort.groups[2] = "a"
    with pytest.raises(ValueError, match="Patient leakage"):
        runner.source_folds(cohort, plan, split, labels, manifest)


def test_geometry_scores_can_stay_fixed_while_nonlinear_rankings_reverse():
    rows = []
    for head in runner.HEADS:
        for model, value in [("one", 0.1), ("two", 0.9)]:
            rows.append(
                {
                    "head": head,
                    "cohort": "test",
                    "target": "T",
                    "validation": "V",
                    "model": model,
                    "target_mcc": value if head == "linear" else 1 - value,
                    "scores": {metric: value for metric in runner.SCORES},
                }
            )
    _, _, summary = runner.summarize(rows, ["one", "two"])
    metric = [
        r
        for r in summary
        if r["metric"] == "biological_boundary_margin" and r["head"] != "combined"
    ]
    assert [r["spearman"] for r in metric] == pytest.approx([1, -1, -1])
    assert [r["top1"] for r in metric] == [1, 0, 0]
    combined = next(
        r
        for r in summary
        if r["head"] == "combined" and r["metric"] == "biological_boundary_margin"
    )
    assert combined["spearman"] == pytest.approx(-1 / 3)
    with pytest.raises(ValueError, match="Incomplete FM"):
        runner.summarize(rows[:-1], ["one", "two"])


def test_fit_only_receives_source_rows_and_balances_mlp_loss(monkeypatch):
    observed = []

    class Model:
        def fit(self, x, y, **kwargs):
            observed.append((x.copy(), y.copy(), kwargs))

    monkeypatch.setattr(runner, "make_estimator", lambda *args: Model())
    runner.train_estimator(
        "mlp",
        np.arange(12).reshape(4, 3),
        np.array([0, 0, 0, 1]),
        {"alpha": 0.1},
        runner.SETTINGS,
        0,
    )
    weights = observed[0][2]["mlpclassifier__sample_weight"]
    assert weights[:3].sum() == pytest.approx(weights[3])


@pytest.mark.parametrize("include_prepared_hash", [False, True])
def test_mean_loader_accepts_balanced_and_replayed_manifest_formats(
    tmp_path, include_prepared_hash
):
    from experiments.metric_prediction.artifacts import write_csv, write_json

    selection = tmp_path / "selection"
    config = {
        "selection_run": str(selection),
        "scores_sha256": "scores",
        "prepared_sha256": "prepared",
        "models": ["fm"],
        "episodes": [
            {
                "cohort": "test",
                "plan": {
                    "target": "T",
                    "validation": "V",
                    "seed": 0,
                },
            }
        ],
    }
    row = {
        "cohort": "test",
        "target": "T",
        "validation": "V",
        "seed": 0,
        "model": "fm",
        "shared_min": 0.2,
        "within_mean": 0.6,
    }
    write_csv(tmp_path / "scores.csv", [row])
    inputs = {"run": str(selection), "scores_manifest_sha256": "scores"}
    if include_prepared_hash:
        inputs["parent_prepared_sha256"] = "prepared"
    write_json(
        tmp_path / "scores_manifest.json",
        {
            "target_inputs_used_for_scores": False,
            "inputs": inputs,
            "models": ["fm"],
            "files": {"scores.csv": file_hash(tmp_path / "scores.csv")},
        },
    )
    lookup = runner.load_mean_scores(config, tmp_path)
    assert float(lookup["test", "T", "V", "0", "fm"]["within_mean"]) == 0.6
    config["scores_sha256"] = "different_balancing"
    with pytest.raises(ValueError, match="do not match"):
        runner.load_mean_scores(config, tmp_path)


def test_evaluation_refuses_to_open_labels_before_prediction_seal(tmp_path, monkeypatch):
    from experiments.metric_prediction.artifacts import write_json

    write_json(tmp_path / "predictions_manifest.json", {"identity": "test", "complete": False})

    def forbidden(*args):
        raise AssertionError("Labels/cohort must not be loaded")

    monkeypatch.setattr(runner, "Cohort", forbidden)
    with pytest.raises(ValueError, match="before all predictions"):
        runner.evaluate(None, None, None, [], None, None, tmp_path, "test")


def test_prediction_never_requests_validation_or_target_labels_and_resumes(tmp_path, monkeypatch):
    split = {
        "train": np.arange(4),
        "reference": np.array([4]),
        "id_test": np.array([5]),
        "validation_geometry": np.array([6]),
        "validation_outcome": np.array([7]),
        "target_test": np.array([8]),
    }
    label_calls = []
    x = np.arange(18, dtype=np.float32).reshape(9, 2)

    def permitted_labels(rows, forbidden):
        assert np.array_equal(rows, split["train"])
        assert forbidden == ("T", "V")
        label_calls.append(rows)
        return np.array([0, 1, 0, 1, -1, -1, -1, -1, -1])

    cohort = SimpleNamespace(
        groups=np.arange(9),
        split=lambda p: split,
        label_values=permitted_labels,
        features=lambda m: x,
    )
    monkeypatch.setattr(runner, "Cohort", lambda *args: cohort)
    monkeypatch.setattr(runner, "source_folds", lambda *args: [])

    def fit(head, features, y, *args):
        np.testing.assert_array_equal(features, x[:4])
        assert len(y) == 4 and (y >= 0).all()
        return SimpleNamespace(predict=lambda z: np.zeros(len(z), dtype=int)), {}

    monkeypatch.setattr(runner, "fit_head", fit)
    episode = {"cohort": "test", "plan": {"key": "s0", "target": "T", "validation": "V", "seed": 0}}
    result = runner.predict_job(
        tmp_path, {}, episode, "fm", "mlp", tmp_path, "identity", runner.SETTINGS, 1
    )
    assert result["reused"] is False and len(label_calls) == 1
    result = runner.predict_job(
        tmp_path, {}, episode, "fm", "mlp", tmp_path, "identity", runner.SETTINGS, 1
    )
    assert result["reused"] is True and len(label_calls) == 1
    artifact = tmp_path / "predictions/test/s0/fm/mlp/predictions.npz"
    artifact.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checkpoint artifact changed"):
        runner.predict_job(
            tmp_path, {}, episode, "fm", "mlp", tmp_path, "identity", runner.SETTINGS, 1
        )


def test_multiple_seeds_are_averaged_before_ranking_and_missing_seeds_rejected():
    rows = []
    for head in runner.HEADS:
        for seed in (0, 1):
            for model, score in [("a", 0.1), ("b", 0.9)]:
                # Seed 0 ranks B first, seed 1 ranks A first. The average MCC
                # ranks B first: averaging correlations would instead give zero.
                outcome = ({"a": 0.0, "b": 0.9} if seed == 0 else {"a": 0.2, "b": 0.1})[model]
                rows.append(
                    dict(
                        head=head,
                        cohort="test",
                        target="T",
                        validation="V",
                        seed=seed,
                        model=model,
                        target_mcc=outcome,
                        scores={"score": score},
                    )
                )
    panels, _, summary = runner.summarize(rows, ["a", "b"], {"score": "Score"})
    assert len(panels) == 3
    assert all(r["seeds"] == 2 and r["spearman"] == pytest.approx(1) for r in panels)
    assert all(r["regret"] == 0 for r in summary)
    with pytest.raises(ValueError, match="Missing or duplicate seed"):
        runner.summarize(rows[:-1], ["a", "b"], {"score": "Score"})
    with pytest.raises(ValueError, match="Missing or duplicate seed"):
        runner.summarize(rows + [rows[0]], ["a", "b"], {"score": "Score"})


def test_unavailable_seed_is_not_dropped_or_treated_as_zero():
    rows = [
        dict(
            head=head,
            cohort="test",
            target="T",
            validation="V",
            seed=seed,
            model=model,
            target_mcc=value,
            scores={"score": None if seed == 1 and model == "a" else value},
        )
        for head in runner.HEADS
        for seed in (0, 1)
        for model, value in [("a", 0.1), ("b", 0.9)]
    ]
    panels, _, summary = runner.summarize(rows, ["a", "b"], {"score": "Score"})
    assert all(not r["available"] and r["missing_models"] == "a" for r in panels)
    assert all(r["coverage"] == 0 and r["regret"] is None for r in summary)


@pytest.mark.parametrize("classes", [2, 3])
def test_mlp_logits_recover_actual_output_layer_and_match_probabilities(classes):
    from scipy.special import expit, softmax
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Deterministic fixed weights: this test performs no training.
    x = np.array([[-2.0, 1.0], [1.0, -1.0], [2.0, 3.0]])
    scaler = StandardScaler().fit(x)
    weights = np.arange(2 * (1 if classes == 2 else classes)).reshape(2, -1) / 10
    bias = np.arange(weights.shape[1]) / 5
    z = np.maximum(scaler.transform(x), 0) @ weights + bias
    prob = np.c_[1 - expit(z[:, 0]), expit(z[:, 0])] if classes == 2 else softmax(z, axis=1)
    network = SimpleNamespace(coefs_=[np.eye(2), weights], intercepts_=[np.zeros(2), bias])
    pipe = make_pipeline(scaler, network)
    probe = runner.HeadProbe(pipe, "mlp", {}, {}, 0, classes)
    np.testing.assert_allclose(softmax(probe.decision_function(x), axis=1), prob)


def test_extended_job_reuses_saved_predictions_and_selectors_without_fitting(tmp_path, monkeypatch):
    from experiments.metric_prediction.artifacts import write_json

    episode = {"cohort": "test", "plan": {"key": "s0", "seed": 0}}
    folder = tmp_path / "predictions/test/s0/fm/mlp"
    folder.mkdir(parents=True)
    binding = dict(identity="id", cohort="test", plan=episode["plan"], model="fm", head="mlp")
    for name in ("fit.json", "selectors.json"):
        write_json(folder / name, {})
    write_json(
        folder / "checkpoint.json",
        {"binding": binding, "files": {"fit.json": file_hash(folder / "fit.json")}},
    )
    write_json(
        folder / "scores_checkpoint.json",
        {
            "binding": {**binding, "metric_settings": {}, "names": ["score"]},
            "files": {"selectors.json": file_hash(folder / "selectors.json")},
        },
    )
    monkeypatch.setattr(
        runner, "Cohort", lambda *args: pytest.fail("Resume loaded features/labels")
    )
    monkeypatch.setattr(runner, "fit_head", lambda *args: pytest.fail("Resume refitted a head"))
    assert runner.extended_job(
        None, {}, episode, "fm", "mlp", tmp_path, "id", runner.SETTINGS, 1, {}, ["score"]
    ) == {"reused": True}


def test_prediction_selectors_use_head_specific_auxiliaries_and_no_target_features(monkeypatch):
    library = runner.metric_library
    split = dict(
        train=np.arange(4),
        reference=np.arange(4, 8),
        validation_geometry=np.arange(8, 12),
        validation_outcome=np.arange(12, 16),
        target_test=np.arange(16, 20),
        id_test=np.arange(20, 24),
    )
    labels = np.r_[np.tile([0, 1], 8), np.full(8, -1)]
    values = np.c_[np.arange(24), np.arange(24) % 2].astype(float)
    calls = []

    class Features:
        shape = values.shape

        def __getitem__(self, rows):
            indices = np.arange(24)[rows]
            assert np.all(indices < 16), "Metric accessed target/source-test features"
            return values[rows]

    def predict(x):
        return x[:, 1].astype(int)

    class Probe:
        classes, head, parameters = 2, "rbf_svm", {"C": 1}

        def predict(self, x):
            hard = predict(x)
            return hard, 0.1 + 0.8 * np.eye(2)[hard]

        def fit_auxiliary(self, x, y, seed):
            calls.append((x.copy(), y.copy()))
            return SimpleNamespace(predict=predict)

    monkeypatch.setattr(library, "pipeline", lambda *a: pytest.fail("Used a logistic auxiliary"))
    settings = dict(
        mmd_weights=[0.0],
        snd_samples=4,
        snd_temperature=0.05,
        max_iter=100,
        advanced=dict(
            methods=["probe_agreement", "gde_agreement", "aline_s", "aline_d"],
            ensemble_size=2,
            ensemble_train_samples=4,
            ensemble_eval_samples=4,
        ),
    )
    names = [
        "validation_mcc",
        "validation_confidence",
        "joint_probe_mcc",
        "advanced__validation__probe_agreement",
        "advanced__validation__gde_agreement",
        "advanced__validation__aline_s",
        "advanced__validation__aline_d",
    ]
    result = library.probe_head_prediction_scores(
        Features(), labels, np.arange(24), split, Probe(), settings, 0, names
    )
    assert result["scores"]["validation_mcc"] == 1
    assert result["scores"]["validation_confidence"] == pytest.approx(0.9)
    assert result["scores"]["joint_probe_mcc"] == 1
    assert result["scores"]["advanced__validation__probe_agreement"] == 1
    assert result["scores"]["advanced__validation__gde_agreement"] == 1
    assert result["scores"]["advanced__validation__aline_s"] is None
    assert "advanced__validation__aline_s" in result["unavailable"]
    assert len(calls) == 3  # One joint classifier and two bootstrap members.
    for x, _ in calls[1:]:
        assert set(x[:, 0]) <= set(split["train"])


def test_imported_checkpoint_is_verified_and_rebound_without_mutating_original(tmp_path):
    from experiments.metric_prediction.artifacts import write_json

    episode = dict(cohort="test", plan=dict(key="s0", seed=0))
    old, new = tmp_path / "old", tmp_path / "new"
    relative = "predictions/test/s0/fm/mlp"
    folder = old / relative
    folder.mkdir(parents=True)
    write_json(folder / "fit.json", {"selected_parameters": {"alpha": 0.1}})
    np.savez(folder / "predictions.npz", prediction=[0, 1])
    binding = dict(identity="old", cohort="test", plan=episode["plan"], model="fm", head="mlp")
    write_json(
        folder / "checkpoint.json",
        {
            "binding": binding,
            "files": {k: file_hash(folder / k) for k in ["fit.json", "predictions.npz"]},
        },
    )
    write_json(
        old / "predictions_manifest.json",
        {
            "files": {
                relative + "/" + k: file_hash(folder / k)
                for k in ["fit.json", "predictions.npz", "checkpoint.json"]
            }
        },
    )
    reuse = dict(
        path=str(old),
        identity="old",
        episodes=[episode],
        manifest_sha256=file_hash(old / "predictions_manifest.json"),
    )
    original = file_hash(folder / "checkpoint.json")
    assert runner.import_completed_fit(reuse, episode, "fm", "mlp", new, "new")
    assert file_hash(folder / "checkpoint.json") == original
    assert runner.checked_checkpoint(
        new / relative / "checkpoint.json", {**binding, "identity": "new"}
    )
    (folder / "predictions.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Checkpoint artifact changed"):
        runner.import_completed_fit(reuse, episode, "fm", "mlp", new, "new")


def test_evaluation_uses_nonlinear_selectors_instead_of_linear_confidence(tmp_path, monkeypatch):
    from experiments.metric_prediction.artifacts import write_json

    parent, selection, output = (tmp_path / s for s in ["parent", "selection", "output"])
    episode = {"cohort": "test", "plan": {"key": "s0", "target": "T", "validation": "V", "seed": 0}}
    split = dict(
        reference=np.array([0, 1]),
        validation_outcome=np.array([2, 3]),
        target_test=np.array([4, 5]),
        id_test=np.array([6, 7]),
    )
    cohort = SimpleNamespace(split=lambda p: split, label_values=lambda rows: np.tile([0, 1], 4))
    monkeypatch.setattr(runner, "Cohort", lambda *a: cohort)
    monkeypatch.setattr(runner, "write_evaluation", lambda out, observations, *a: observations)
    write_json(output / "run.json", {"config": {"all_metrics": True}})
    parent_seal, score_seal = {"files": {}}, {"files": {}, "models": ["a", "b"]}
    files = {}
    for model, value in [("a", 0.9), ("b", 0.1)]:
        relative = Path("predictions/test/s0") / model
        folder = parent / relative
        folder.mkdir(parents=True)
        np.savez(folder / "target_predictions.npz", indices=[4, 5], prediction=[0, 1])
        write_json(folder / "results.json", {"validation_mcc": 1})
        for name in ["target_predictions.npz", "results.json"]:
            parent_seal["files"][str(relative / name)] = file_hash(folder / name)
        scored = Path("scores/test/s0") / (model + ".json")
        write_json(selection / scored, {"result": {"scores": {"validation_confidence": value}}})
        score_seal["files"][str(scored)] = file_hash(selection / scored)
        for head in runner.HEADS[1:]:
            folder = output / relative / head
            write_json(folder / "fit.json", {"final_convergence_warnings": []})
            write_json(folder / "checkpoint.json", {})
            np.savez(
                folder / "predictions.npz",
                **{
                    k + suffix: v
                    for k, rows in split.items()
                    for suffix, v in [("_indices", rows), ("_prediction", np.array([0, 1]))]
                },
            )
            write_json(
                folder / "selectors.json",
                {"scores": {"validation_confidence": 1 - value}, "unavailable": {}},
            )
            for path in folder.iterdir():
                files[str(path.relative_to(output))] = file_hash(path)
    write_json(
        output / "predictions_manifest.json", {"identity": "id", "complete": True, "files": files}
    )
    rows = runner.evaluate(
        parent,
        selection,
        {},
        [episode],
        parent_seal,
        score_seal,
        output,
        "id",
        {"validation_confidence": "Confidence", "validation_mcc": "MCC"},
    )
    for row in rows:
        expected = 0.9 if row["model"] == "a" else 0.1
        assert row["scores"]["validation_confidence"] == pytest.approx(
            expected if row["head"] == "linear" else 1 - expected
        )
    (output / "predictions/test/s0/a/mlp/selectors.json").unlink()
    with pytest.raises(FileNotFoundError):
        runner.evaluate(
            parent,
            selection,
            {},
            [episode],
            parent_seal,
            score_seal,
            output,
            "id",
            {"validation_confidence": "Confidence", "validation_mcc": "MCC"},
        )
