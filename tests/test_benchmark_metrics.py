"""Synthetic integration checks; no real dataset fitting or FM inference."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from experiments import benchmark_metrics as runner
from experiments.benchmark_data import balanced_group_partition, sample, write_task
from experiments.metric_prediction.artifacts import file_hash, read_json, write_json
from experiments.metric_prediction.data import Cohort
from experiments.model_selection.metrics import metric_catalog
from pfm_robu.embeddings.storage import fingerprint


def inputs(tmp_path, centres=("a", "b", "c"), unbalanced=False):
    bundle = tmp_path / "bundle"
    folder = bundle / "prepared/toy"
    rows = []
    for centre in centres:
        for case in range(12):
            for label in ("normal", "tumor"):
                repeats = 1 + centres.index(centre) + (label == "normal") if unbalanced else 1
                for patch in range(repeats):
                    key = f"{centre}/{case}/{label}/{patch}"
                    rows.append(
                        sample(
                            key + ".png",
                            key,
                            str(case),
                            centre,
                            f"{centre}/{case}",
                            "source_case",
                            label,
                        )
                    )
    spec = {"classes": ["normal", "tumor"], "centres": list(centres)}
    plans, _ = write_task(
        folder,
        "toy",
        spec,
        rows,
        {"seeds": [0], "source_cv_folds": 3, "source_cv_minimum_folds": 2},
    )
    manifest = {
        "identity": {"config": {"seeds": [0]}},
        "cohorts": {"toy": {**spec, "rows": len(rows), "plans": plans}},
        "files": {
            str(p.relative_to(bundle)): file_hash(p) for p in folder.rglob("*") if p.is_file()
        },
    }
    write_json(bundle / "manifest.json", manifest)
    models = {"first": {"precision": "fp32"}, "second": {"precision": "fp32"}}
    rng = np.random.default_rng(7)
    for model in models:
        features = rng.normal(size=(len(rows), 6)).astype(np.float32)
        features[:, 0] += np.array([4 if r["label"] == "tumor" else -4 for r in rows])
        path = tmp_path / "features/prepared/toy" / f"{model}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, features)
        job = {
            "bundle": str(bundle),
            "task": "toy",
            "model": model,
            "rows_sha256": file_hash(folder / "rows.csv"),
            "precision": "fp32",
            "profile": {"dim": 6},
        }
        write_json(
            path.with_suffix(".json"),
            {
                "job": job,
                "rows": len(rows),
                "dim": 6,
                "signature": fingerprint(runner.cache_identity(job)),
                "sha256": file_hash(path),
            },
        )
    extraction_path = tmp_path / "embeddings.yaml"
    extraction_path.write_text(
        yaml.safe_dump({"root": ".", "bundle": "bundle", "output": "features", "models": models})
    )
    repo = Path(__file__).resolve().parents[1]
    config = runner.workflow.read_config(repo / "configs/experiments/patch_model_selection.yaml")
    config.update(
        root=".",
        embedding_config="embeddings.yaml",
        parent_output="probes",
        output="selection",
        threads=1,
        cohorts=["toy"],
    )
    config["probe"]["c_values"] = [0.1, 1.0]
    config["geometry"].update(
        max_samples=16,
        pca_components=3,
        projections=4,
        ri_k=3,
        croma_m=1,
        robustness_samples_per_domain=12,
        robustness_max_anchors=8,
    )
    config["metrics"].update(class_samples_per_class=4, snd_samples=12, knn_k=3)
    config["metrics"]["sensitivity"].update(pca_components=[2, 3])
    config["metrics"]["literature"]["transport_samples"] = 8
    config["metrics"]["advanced"].update(
        pca_components=3,
        samples_per_class=4,
        floor_samples=8,
        floor_repetitions=2,
        ensemble_size=2,
        ensemble_train_samples=12,
        ensemble_eval_samples=8,
    )
    config["evaluation"]["bootstrap_repetitions"] = 20
    config_path = tmp_path / "selection.yaml"
    config_path.write_text(yaml.safe_dump(config))
    return config_path


@pytest.mark.parametrize("balanced", [False, True])
def test_plan_does_not_fit_read_label_values_or_write_outputs(tmp_path, monkeypatch, balanced):
    config = inputs(tmp_path)
    if balanced:
        balanced_config(config)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Read-only plan touched a probe or biological labels")

    monkeypatch.setattr(runner, "fit_probe", forbidden)
    monkeypatch.setattr(runner, "balance_task", forbidden)
    monkeypatch.setattr(Cohort, "label_values", forbidden)
    assert runner.main(["run", "--config", str(config), "--plan"]) == 0
    assert not (tmp_path / "probes").exists()
    assert not (tmp_path / "selection").exists()
    feature = tmp_path / "features/prepared/toy/first.npy"
    with feature.open("ab") as handle:
        handle.write(b"modified")
    with pytest.raises(ValueError, match="checksum mismatch"):
        runner.load_inputs(config)


def test_end_to_end_uses_sealed_splits_masks_target_and_resumes(tmp_path, monkeypatch):
    config_path = inputs(tmp_path)
    original_label_values = Cohort.label_values
    audit = []

    def audited_labels(self, allowed, forbidden_centres=()):
        audit.append(tuple(forbidden_centres))
        values = original_label_values(self, allowed, forbidden_centres)
        if forbidden_centres:
            assert np.all(values[np.isin(self.centres, forbidden_centres)] == -1)
        return values

    monkeypatch.setattr(Cohort, "label_values", audited_labels)
    assert runner.main(["run", "--config", str(config_path)]) == 0
    assert any(audit) and any(not item for item in audit)  # Prediction/scoring, then evaluation.
    _, config, parent, identity, bundle, manifest, _ = runner.load_inputs(config_path)
    prepared = read_json(parent / "prepared.json")
    seal = read_json(parent / "predictions_manifest.json")
    assert prepared["cohorts"]["toy"]["plans"] == manifest["cohorts"]["toy"]["plans"]
    assert len(seal["episodes"]) == 6 and not seal["test_labels_used_for_predictions"]
    assert (parent / "prepared/toy/first.npy").is_symlink()
    saved_split = manifest["cohorts"]["toy"]["plans"][0]["key"]
    relative = f"prepared/toy/splits/{saved_split}.npz"
    assert file_hash(parent / relative) == file_hash(bundle / relative)
    selection = next((tmp_path / "selection").iterdir())
    report = read_json(selection / "evaluation/summary.json")
    assert report["models"] == ["first", "second"]
    assert report["model_episodes"] == 12 and report["settings"] == 6
    scores = read_json(selection / "scores_manifest.json")
    assert len(scores["metrics"]) > 150
    assert not scores["target_labels_used_for_selection"]
    assert (selection / "evaluation/report.csv").exists()
    assert (selection / "evaluation/report_by_dataset.csv").exists()
    assert identity == seal["identity"]

    def forbidden(*_args, **_kwargs):
        pytest.fail("A completed run refitted probes or recomputed metrics")

    monkeypatch.setattr(runner, "fit_probe", forbidden)
    monkeypatch.setattr(runner, "legacy_score_metrics", forbidden)
    # These paths are reached only when score cache reuse failed.
    monkeypatch.setattr(runner.workflow, "score_model", forbidden)
    monkeypatch.setattr(runner.workflow, "advanced_scores", forbidden)
    assert runner.main(["run", "--config", str(config_path)]) == 0


def test_source_cv_changes_are_rejected_before_fitting(tmp_path):
    path = inputs(tmp_path)
    _, config, output, identity, bundle, manifest, binding = runner.load_inputs(path)
    prepared = runner.prepare_parent(config, output, identity, bundle, manifest, binding)
    cohort = Cohort(output, "toy", prepared)
    plan = cohort.spec["plans"][0]
    split = cohort.split(plan)
    labels = cohort.label_values(split["train"], forbidden_centres=(plan["target"],))
    changed = {**config["probe"], "cv_folds": 2}
    with pytest.raises(ValueError, match="saved source-only folds"):
        runner.verify_source_cv(cohort, plan, split, labels, changed)


def test_default_config_keeps_full_metric_panel_and_current_parent():
    root = Path(__file__).resolve().parents[1]
    new = runner.workflow.read_config(root / "configs/experiments/patch_model_selection.yaml")
    assert "extends" not in new
    assert new["input_run"] == "outputs/patch_benchmark/probes/patch_probes-f2145e65ff0b"
    assert len(new["cohorts"]) == 8
    assert new["models"] is None
    assert new["metrics"]["biological_boundary"] is True
    assert new["metrics"]["biological_boundary_versions"] == ["consensus_margin", "radial_mcc"]
    new_panel = metric_catalog(
        {**new["geometry"], **runner.workflow.DEFAULT_METRICS, **new["metrics"]}
    )
    old_panel = metric_catalog(
        {
            **new["geometry"],
            **runner.workflow.DEFAULT_METRICS,
            **{
                k: v
                for k, v in new["metrics"].items()
                if k not in {"biological_boundary", "biological_boundary_versions"}
            },
        }
    )
    assert {k: v for k, v in new_panel.items() if k in old_panel} == old_panel
    assert set(new_panel) - set(old_panel) == {
        "biological_boundary_margin",
        "biological_boundary_consensus_margin",
        "biological_boundary_radial_mcc",
    }


def balanced_config(path):
    config = yaml.safe_load(path.read_text())
    config["balancing"] = {"mode": "class_centre", "seed": 1729, "minimum_patches_per_cell": 2}
    config["parent_output"] = "balanced_probes"
    path.write_text(yaml.safe_dump(config))


def test_balanced_curator_matches_all_cells_and_preserves_group_isolation(tmp_path):
    path = inputs(tmp_path, centres=("a", "b", "c", "d"), unbalanced=True)
    balanced_config(path)
    _, config, output, identity, bundle, manifest, binding = runner.load_inputs(path)
    prepared = runner.prepare_parent(config, output, identity, bundle, manifest, binding)
    cohort = Cohort(output, "toy", prepared)
    labels = cohort.label_values(np.arange(len(cohort.rows)))
    with np.load(cohort.folder / "target_pool.npz") as handle:
        pool = handle["indices"]
    assert len(pool) < len(cohort.rows)
    pool_counts = [
        np.sum((cohort.centres[pool] == d) & (labels[pool] == c))
        for d in cohort.spec["centres"]
        for c in range(cohort.classes)
    ]
    assert len(set(pool_counts)) == 1
    for plan in cohort.spec["plans"]:
        split = cohort.split(plan)
        ideal = (
            min(
                np.sum((cohort.centres == d) & (labels == c))
                for d in cohort.spec["centres"]
                if d not in (plan["target"], plan["validation"])
                for c in range(cohort.classes)
            )
            * 0.6
        )
        train_cell = len(split["train"]) / ((len(cohort.spec["centres"]) - 2) * cohort.classes)
        assert train_cell >= 0.5 * ideal
        groups_seen = set()
        for part, indices in split.items():
            group_set = set(cohort.groups[indices])
            assert not groups_seen & group_set
            groups_seen |= group_set
            counts = [
                np.sum((cohort.centres[indices] == d) & (labels[indices] == c))
                for d in np.unique(cohort.centres[indices])
                for c in range(cohort.classes)
            ]
            assert len(set(counts)) == 1 and min(counts) >= 2, part
        permitted = np.concatenate(
            [split[k] for k in ("train", "reference", "validation_geometry", "validation_outcome")]
        )
        allowed = cohort.label_values(permitted, forbidden_centres=(plan["target"],))
        assert np.all(allowed[cohort.centres == plan["target"]] == -1)
        runner.verify_source_cv(cohort, plan, split, allowed, config["probe"])
    assert runner.prepare_parent(config, output, identity, bundle, manifest, binding) == prepared
    assert (cohort.folder / "first.npy").is_symlink()


def test_patient_allocation_preserves_large_training_cell_before_balancing():
    # One tumour class is concentrated in three patients. Pre-sampling and random
    # assignment could put the largest patient in ID-test and starve training.
    counts = [(0, 67)] * 5 + [(1, 6), (1, 27), (1, 302)]
    labels = np.concatenate([np.full(n, c) for c, n in counts])
    groups = np.concatenate([np.full(n, i) for i, (_, n) in enumerate(counts)])
    rows = np.arange(len(labels))
    first, diagnostic = balanced_group_partition(
        rows, groups, labels, 2, 1729, (0.6, 0.2, 0.2), 2, 0.5
    )
    second, _ = balanced_group_partition(rows, groups, labels, 2, 1729, (0.6, 0.2, 0.2), 2, 0.5)
    assert min(np.bincount(labels[first[0]], minlength=2)) >= 190
    assert len(np.concatenate(first)) == len(rows)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
    assert all(
        not set(groups[a]) & set(groups[b]) for i, a in enumerate(first) for b in first[i + 1 :]
    )
    assert diagnostic["class_fraction_absolute_error"] >= 0


def test_patient_allocation_rejects_infeasible_patient_support():
    labels = np.repeat([0, 1], 20)
    groups = np.repeat([0, 1, 2, 3], 10)
    with pytest.raises(ValueError, match="Too few independent patients"):
        balanced_group_partition(np.arange(40), groups, labels, 2, 1, (0.6, 0.2, 0.2))


def test_patient_allocation_refuses_to_relax_training_retention():
    # Three equal patients per class can give training only one third of each
    # class while preserving two holdouts. A 100%-of-ideal safeguard is infeasible.
    labels = np.repeat([0, 1], 30)
    groups = np.repeat(np.arange(6), 10)
    with pytest.raises(ValueError, match="No supported patient allocation"):
        balanced_group_partition(np.arange(60), groups, labels, 2, 1, (0.6, 0.2, 0.2), 2, 1.0)


@pytest.mark.parametrize("retention", [0, 1.1, True, "0.5"])
def test_balanced_config_rejects_invalid_retention(tmp_path, retention):
    path = inputs(tmp_path)
    balanced_config(path)
    config = yaml.safe_load(path.read_text())
    config["balancing"]["minimum_training_retention"] = retention
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Invalid class-centre"):
        runner.load_inputs(path)


def test_balanced_pipeline_runs_existing_metrics_and_resumes_without_refitting(
    tmp_path, monkeypatch
):
    path = inputs(tmp_path)
    assert runner.main(["run", "--config", str(path)]) == 0
    reference = next((tmp_path / "selection").iterdir())
    original_hash = file_hash(reference / "scores_manifest.json")
    balanced_config(path)
    config = yaml.safe_load(path.read_text())
    config["output"] = "balanced_selection"
    config["comparison_run"] = str(reference)
    path.write_text(yaml.safe_dump(config))
    assert runner.main(["run", "--config", str(path)]) == 0
    selection = next((tmp_path / "balanced_selection").iterdir())
    assert (selection / "evaluation/comparison.md").exists()
    assert (selection / "evaluation/comparison.csv").exists()
    assert (selection / "evaluation/comparison_by_dataset.csv").exists()
    assert file_hash(reference / "scores_manifest.json") == original_hash

    def forbidden(*_args, **_kwargs):
        pytest.fail("Balanced resume attempted curation or refitting")

    monkeypatch.setattr(runner, "balance_task", forbidden)
    monkeypatch.setattr(runner, "fit_probe", forbidden)
    assert runner.main(["run", "--config", str(path)]) == 0
