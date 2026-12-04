"""Automatic incremental reuse, provenance, integrity, and report regeneration."""

import csv

import pytest
import yaml
from test_model_selection import make_parent, synthetic
from test_model_selection_literature import configured

from experiments.metric_prediction.artifacts import file_hash, read_json, write_json
from experiments.model_selection.cache import signatures
from experiments.model_selection.evaluation import evaluate
from experiments.model_selection.metrics import score_model
from experiments.model_selection.reporting import number, percent, report
from experiments.model_selection.workflow import load_config, read_config, score


def run_score(config_path):
    state = load_config(config_path)
    return state, score(*state)


def test_auto_discovery_adds_only_missing_metrics_without_explicit_reuse(tmp_path, monkeypatch):
    config_path, parent = make_parent(tmp_path)
    raw = yaml.safe_load(config_path.read_text())
    raw["metrics"] = configured()
    raw["metrics"]["literature"]["methods"] = ["nuclear_norm"]
    raw["metrics"].pop("sensitivity")
    config_path.write_text(yaml.safe_dump(raw))
    previous_state, previous = run_score(config_path)
    previous_dir = previous_state[1]
    original_hash = file_hash(previous_dir / "scores_manifest.json")
    raw["metrics"]["literature"]["methods"].append("atc_mc")
    config_path.write_text(yaml.safe_dump(raw))
    state = load_config(config_path)
    # Target truth is absent throughout this incremental calculation.
    target_labels = next((parent / "prepared/toy/labels").glob("*.npz"))
    # All label access is separately guarded by the existing forbidden-centre tests.
    assert target_labels.exists()
    import experiments.model_selection.workflow as workflow

    original_function = workflow.literature_scores
    calls = []

    def only_new(*args, names, **kwargs):
        assert names and all("__atc_mc__" in name for name in names)
        calls.append(names)
        return original_function(*args, names=names, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("Already calculated base criteria must not run")

    monkeypatch.setattr(workflow, "literature_scores", only_new)
    monkeypatch.setattr(workflow, "score_model", forbidden)
    monkeypatch.setattr(workflow, "score_base_model", forbidden)
    new = score(*state)
    assert len(calls) == 2
    assert new["cache"]["reused_scores"] > 0
    assert new["cache"]["calculated_scores"] == sum(map(len, calls))
    for relative in previous["files"]:
        old = read_json(previous_dir / relative)["result"]["scores"]
        fresh = read_json(state[1] / relative)["result"]
        assert all(fresh["scores"][name] == value for name, value in old.items())
        assert fresh["diagnostics"]["reused_score_files"]
    assert file_hash(previous_dir / "scores_manifest.json") == original_hash
    # Unchanged default discovery must not create a new identity on the next invocation.
    assert load_config(config_path)[1:4] == state[1:4]
    assert score(*state) == new


def test_changed_formula_and_settings_change_cache_signatures(monkeypatch):
    import experiments.model_selection.metrics as metrics

    settings = configured()
    before = signatures(settings)
    changed = configured()
    changed["literature"]["temperature_bounds"] = [0.2, 10.0]
    after = signatures(changed)
    raw = "literature__target__nuclear_norm__uncalibrated"
    calibrated = "literature__target__nuclear_norm__validation_temperature"
    assert before[raw] == after[raw]
    assert before[calibrated] != after[calibrated]

    def different_nuclear_norm(probability):
        return 0.5

    monkeypatch.setattr(metrics, "nuclear_norm", different_nuclear_norm)
    formula_change = signatures(settings)
    assert formula_change[raw] != before[raw]
    assert formula_change["validation_mcc"] == before["validation_mcc"]


def test_biological_boundary_addition_reuses_every_existing_metric():
    before = signatures(configured())
    after = signatures({**configured(), "biological_boundary": True})
    assert {k: after[k] for k in before} == before
    assert set(after) - set(before) == {
        "biological_boundary_margin",
        "biological_boundary_rank",
        "biological_boundary_consensus_margin",
        "biological_boundary_consensus_rank",
        "biological_boundary_standardized",
        "biological_boundary_overlap",
        "biological_boundary_mcc",
        "biological_boundary_crossfit_mcc",
        "biological_boundary_radial_margin",
        "biological_boundary_radial_mcc",
    }


def test_changing_biological_extensions_does_not_invalidate_original_sbbm(monkeypatch):
    import experiments.model_selection.metrics as metrics

    settings = {**configured(), "biological_boundary": True}
    before = signatures(settings)

    def changed_extensions(*args, **kwargs):
        return {}

    monkeypatch.setattr(metrics, "biological_boundary_variant_scores", changed_extensions)
    after = signatures(settings)
    assert after["biological_boundary_margin"] == before["biological_boundary_margin"]
    assert after["validation_mcc"] == before["validation_mcc"]
    assert (
        after["biological_boundary_consensus_rank"] != before["biological_boundary_consensus_rank"]
    )


def test_disabling_research_versions_preserves_remaining_metric_signatures():
    before = signatures({**configured(), "biological_boundary": True})
    after = signatures(
        {
            **configured(),
            "biological_boundary": True,
            "biological_boundary_versions": ["consensus_margin"],
        }
    )
    assert all(value == before[name] for name, value in after.items())
    assert set(before) - set(after) == {
        "biological_boundary_rank",
        "biological_boundary_consensus_rank",
        "biological_boundary_standardized",
        "biological_boundary_overlap",
        "biological_boundary_mcc",
        "biological_boundary_crossfit_mcc",
        "biological_boundary_radial_margin",
        "biological_boundary_radial_mcc",
    }


def test_run_identity_includes_loaded_selector_signatures(tmp_path, monkeypatch):
    import experiments.model_selection.workflow as workflow

    config_path, _ = make_parent(tmp_path)
    before = load_config(config_path)
    original = workflow.signatures

    def changed(settings, models=()):
        return {**original(settings, models), "pathorob_ri": "loaded-formula-change"}

    monkeypatch.setattr(workflow, "signatures", changed)
    after = load_config(config_path)
    assert before[2] != after[2]
    assert before[1] != after[1]


def test_completed_run_rejects_stale_loaded_formula_fingerprints(tmp_path):
    config_path, _ = make_parent(tmp_path)
    state, seal = run_score(config_path)
    seal["metric_signatures"]["pathorob_ri"] = "stale"
    write_json(state[1] / "scores_manifest.json", seal)
    with pytest.raises(ValueError, match="signatures differ"):
        score(*state)


def test_exact_seal_audit_can_replace_stale_fingerprints_but_excludes_ri(tmp_path, monkeypatch):
    from pathlib import Path

    import experiments.model_selection.cache as cache

    config_path, _ = make_parent(tmp_path)
    previous_state, previous = run_score(config_path)
    expected = signatures(previous_state[0]["metrics"], previous_state[0]["models"])
    previous["metric_signatures"] = dict.fromkeys(expected, "stale-inspection")
    path = previous_state[1] / "scores_manifest.json"
    write_json(path, previous)
    seal_hash = file_hash(path)
    audit = {k: v for k, v in expected.items() if k != "pathorob_ri"}
    original = cache.read_json

    def audited(path):
        if Path(path).name == "cache_migrations.json":
            return {"manifests": {seal_hash: audit}}
        return original(path)

    monkeypatch.setattr(cache, "read_json", audited)
    cfg = yaml.safe_load(config_path.read_text())
    cfg["evaluation"]["bootstrap_seed"] += 1
    config_path.write_text(yaml.safe_dump(cfg))
    config, output, _, binding, _, _ = load_config(config_path)
    found = cache.discover(config, output, binding, expected)
    assert len(found) == 1
    assert found[0]["metrics"] == set(expected) - {"pathorob_ri"}


def test_pathorob_model_panel_and_sampling_settings_invalidate_only_ri():
    settings = configured()
    before = signatures(settings, ["a", "b"])
    changed_panel = signatures(settings, ["a", "b", "c"])
    changed_cap = signatures({**settings, "pathorob": {"max_patches_per_cell": 20}}, ["a", "b"])
    for after in (changed_panel, changed_cap):
        assert after["pathorob_ri"] != before["pathorob_ri"]
        assert all(after[k] == v for k, v in before.items() if k != "pathorob_ri")
    assert signatures(settings, ["b", "a"]) == before


def test_changed_ri_reuses_other_scores_without_loading_or_refitting_probes(tmp_path, monkeypatch):
    import experiments.model_selection.metrics as metrics
    import experiments.model_selection.workflow as workflow

    config_path, _ = make_parent(tmp_path)
    previous_state, previous = run_score(config_path)
    original = metrics.pathorob_curves

    def changed_formula(*args, **kwargs):
        return original(*args, **kwargs)

    monkeypatch.setattr(metrics, "pathorob_curves", changed_formula)
    state = load_config(config_path)
    # The in-memory monkeypatch does not change on-disk code identity.
    raw = yaml.safe_load(config_path.read_text())
    raw["evaluation"]["bootstrap_seed"] += 1
    config_path.write_text(yaml.safe_dump(raw))
    state = load_config(config_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("RI-only updates must not load probes or recompute other metrics")

    monkeypatch.setattr(workflow.joblib, "load", forbidden)
    monkeypatch.setattr(workflow, "score_base_model", forbidden)
    monkeypatch.setattr(workflow, "score_model", forbidden)
    fresh = score(*state)
    assert fresh["cache"]["calculated_scores"] == len(previous["files"])
    for relative in previous["files"]:
        old = read_json(previous_state[1] / relative)["result"]["scores"]
        new = read_json(state[1] / relative)["result"]
        assert new["diagnostics"]["pathorob_ri"]["estimator"] == "pathorob_balanced_v1"
        assert all(new["scores"][k] == v for k, v in old.items())


def test_auto_cache_tampering_is_rejected(tmp_path):
    config_path, _ = make_parent(tmp_path)
    state, seal = run_score(config_path)
    cached_file = state[1] / next(iter(seal["files"]))
    cached_file.write_text(cached_file.read_text() + " ")
    raw = yaml.safe_load(config_path.read_text())
    raw["metrics"]["literature"] = configured()["literature"]
    config_path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="Frozen cached score changed"):
        score(*load_config(config_path))


def test_report_is_one_reproducible_artifact_and_evaluation_skips_labels_on_resume(
    tmp_path, monkeypatch
):
    config_path, parent = make_parent(tmp_path)
    state, _ = run_score(config_path)
    evaluated = evaluate(*state)
    output = state[1]
    destination = output / "evaluation/report.md"
    before = destination.stat().st_mtime_ns
    with (output / "evaluation/report.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == [
        "Setting",
        "Metric",
        "Rank correlation",
        "Best model selected (%)",
        "Brief explanation",
    ]
    assert {r["Setting"] for r in rows} == {"A", "B", ""}
    # One empty separator row makes the two blocks visible in a spreadsheet.
    populated = [r for r in rows if r["Setting"]]
    assert [r["Setting"] for r in populated] == sorted(r["Setting"] for r in populated)
    assert all(r["Brief explanation"] and r["Metric"] for r in populated)
    # Display validation MCC once; preserve its two zero-weight aliases in raw data.
    assert len(populated) == evaluated["criteria_including_random"] - 2
    with (output / "evaluation/metric_comparison.csv").open() as handle:
        raw = {r["metric"] for r in csv.DictReader(handle)}
    assert {"validation_mcc_minus_target_mmd_w0", "validation_mcc_minus_extra_mmd_w0"} <= raw
    with (output / "evaluation/report_by_dataset.csv").open() as handle:
        dataset_rows = [r for r in csv.DictReader(handle) if r["Setting"]]
    assert {r["Dataset"] for r in dataset_rows} == {"toy"}
    assert len(dataset_rows) == len(populated)
    assert number("0") == "0.000"
    assert percent("0") == "0.0%"
    assert percent("") == "N/A"
    assert "N/A%" not in destination.read_text()
    assert report(output) == destination
    assert destination.stat().st_mtime_ns == before

    def forbidden(*args, **kwargs):
        raise AssertionError("A completed evaluation must not decode labels again")

    monkeypatch.setattr("experiments.model_selection.evaluation.Cohort", forbidden)
    assert evaluate(*state) == evaluated
    assert parent.exists()


def test_recursive_configuration_and_cycle_rejection(tmp_path):
    (tmp_path / "base.yaml").write_text("root: .\nmetrics:\n  one: 1\n")
    (tmp_path / "middle.yaml").write_text("extends: base.yaml\nmetrics:\n  two: 2\n")
    child = tmp_path / "child.yaml"
    child.write_text("extends: middle.yaml\nmetrics:\n  three: 3\n")
    assert read_config(child)["metrics"] == {"one": 1, "two": 2, "three": 3}
    (tmp_path / "base.yaml").write_text("extends: child.yaml\n")
    with pytest.raises(ValueError, match="inheritance cycle"):
        read_config(child)


def test_consolidation_preserves_unmodified_pre_refactor_scores():
    # Recorded from the pre-refactor implementation on the existing deterministic fixture.
    import json
    from pathlib import Path

    from test_model_selection_advanced import configured as full_settings

    expected = json.loads(
        (Path(__file__).parent / "fixtures/model_selection_scores.json").read_text()
    )
    features, _, labels, groups, split, probe, original = synthetic()
    _, probability = probe.predict(features[split["target_test"]])
    actual = score_model(
        features,
        labels,
        groups,
        split,
        probe.classes,
        probe,
        probability,
        original,
        full_settings(),
        0,
    )["scores"]
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        if name == "pathorob_ri":
            # The deliberately replaced estimator cannot reuse the old 0.9
            # fixture value; a bare single-model call lacks balanced panel prep.
            assert actual[name] is None
            continue
        assert (
            actual[name] is None
            if value is None
            # Frechet distances use a matrix square root, which differs slightly across platforms.
            else actual[name]
            == pytest.approx(value, abs=1e-8, rel=1e-6 if "frechet" in name else 1e-8)
        ), f"{name}: {actual[name]!r} vs fixture {value!r}"


def test_new_mmd_weights_use_cached_scalars_without_loading_features(tmp_path, monkeypatch):
    config_path, _ = make_parent(tmp_path)
    previous_state, previous = run_score(config_path)
    raw = yaml.safe_load(config_path.read_text())
    raw["metrics"]["mmd_weights"].append(3.0)
    config_path.write_text(yaml.safe_dump(raw))

    def forbidden(*args, **kwargs):
        raise AssertionError("A new scalar combination must not load features or fit probes")

    monkeypatch.setattr("experiments.model_selection.workflow.Cohort", forbidden)
    state = load_config(config_path)
    added = score(*state)
    assert added["cache"]["calculated_scores"] == 4
    for relative in previous["files"]:
        values = read_json(state[1] / relative)["result"]["scores"]
        assert values["validation_mcc_minus_target_mmd_w3"] == pytest.approx(
            values["validation_mcc"] + 3 * values["negative_mmd_st"]
        )
        old = read_json(previous_state[1] / relative)["result"]["scores"]
        assert all(values[key] == value for key, value in old.items())
