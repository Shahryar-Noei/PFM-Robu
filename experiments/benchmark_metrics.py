"""CPU probes for sealed patch-benchmark features, followed by existing selectors.

No new metric formulas. Optional balanced curation constructs separate splits.
``--plan`` verifies inputs without fitting, loading label values, or creating
outputs. Full execution is resumable.
"""

import argparse
import copy
import logging
from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

from experiments.benchmark_data import balance_task, source_cv, verify_bundle
from experiments.benchmark_embeddings import cache_identity
from experiments.metric_prediction.artifacts import (
    digest,
    environment_versions,
    experiment_code_hash,
    file_hash,
    read_json,
    stage_lock,
    write_json,
    write_npz,
)
from experiments.metric_prediction.data import Cohort, verify_prepared
from experiments.metric_prediction.probes import fit_probe, mcc
from experiments.metric_prediction.protocol import (
    checked_checkpoint,
    save_probe,
    verify_predictions,
)
from experiments.model_selection import evaluation, reporting, workflow
from experiments.model_selection.cache import implementation_hash
from experiments.model_selection.metrics import check_label_budget, legacy_score_metrics
from pfm_robu.embeddings.storage import fingerprint

LOG = logging.getLogger(__name__)
# Only changes to formulas actually used by the parent invalidate its probes;
# adding unrelated selector variants should not discard completed parent work.
PARENT_METRIC_SIGNATURE = implementation_hash(legacy_score_metrics)


def load_inputs(path):
    """Verify sealed inputs; never decode biological labels or instantiate FMs."""
    config = workflow.read_config(path)
    root = Path(config["root"])
    embedding_path = root / config["embedding_config"]
    extraction = yaml.safe_load(embedding_path.read_text())
    extraction_root = (embedding_path.parent / extraction["root"]).resolve()
    bundle = extraction_root / extraction["bundle"]
    features_root = extraction_root / extraction["output"]
    bundle_manifest = verify_bundle(bundle)
    models = config.get("models") or list(extraction["models"])
    cohorts = config.get("cohorts") or list(bundle_manifest["cohorts"])
    seeds = config.get("seeds") or bundle_manifest["identity"]["config"]["seeds"]
    if len(models) < 2 or len(set(models)) != len(models):
        raise ValueError("Select at least two distinct configured models")
    if not set(models) <= set(extraction["models"]):
        raise ValueError("Unknown model in embedding configuration")
    if not cohorts or len(set(cohorts)) != len(cohorts):
        raise ValueError("Select distinct benchmark tasks")
    if not set(cohorts) <= set(bundle_manifest["cohorts"]):
        raise ValueError("Unknown benchmark task")
    available_seeds = set(bundle_manifest["identity"]["config"]["seeds"])
    if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= available_seeds:
        raise ValueError("Unknown or repeated split seed")
    if not isinstance(config["threads"], int) or config["threads"] < 1:
        raise ValueError("threads must be positive")
    inputs = {}
    for name in cohorts:
        count = bundle_manifest["cohorts"][name]["rows"]
        rows_sha256 = file_hash(bundle / "prepared" / name / "rows.csv")
        for model in models:
            feature_path = features_root / "prepared" / name / f"{model}.npy"
            marker = read_json(feature_path.with_suffix(".json"))
            job = marker["job"]
            if marker["signature"] not in {fingerprint(job), fingerprint(cache_identity(job))}:
                raise ValueError(f"Feature provenance signature mismatch: {feature_path}")
            if (
                Path(job["bundle"]).resolve() != bundle.resolve()
                or job["task"] != name
                or job["model"] != model
                or job["rows_sha256"] != rows_sha256
                or marker["rows"] != count
                or marker["dim"] != job["profile"]["dim"]
                or job["precision"] != extraction["models"][model]["precision"]
            ):
                raise ValueError(f"Features do not match the sealed task/recipe: {feature_path}")
            values = np.load(feature_path, mmap_mode="r", allow_pickle=False)
            if values.shape != (count, marker["dim"]) or values.dtype != np.float32:
                raise ValueError(f"Malformed feature array: {feature_path}")
            if file_hash(feature_path) != marker["sha256"]:
                raise ValueError(f"Feature checksum mismatch: {feature_path}")
            inputs[f"{name}/{model}"] = {
                "path": str(feature_path.resolve()),
                "sha256": marker["sha256"],
                "marker_sha256": file_hash(feature_path.with_suffix(".json")),
            }
    specifications = {}
    for name in cohorts:
        spec = copy.deepcopy(bundle_manifest["cohorts"][name])
        spec["plans"] = [p for p in spec["plans"] if p["seed"] in seeds]
        if not spec["plans"]:
            raise ValueError(f"No saved episodes for {name}")
        specifications[name] = spec
    parent_config = {
        "root": str(root),
        "models": {model: str(features_root) for model in models},
        "cohorts": specifications,
        "seeds": seeds,
        "threads": config["threads"],
        "probe": config["probe"],
        "metrics": config["geometry"],
        "evaluation": config["evaluation"],
        "protocol": "sealed_benchmark_source_only_probes_no_drop_mapping_v1",
    }
    balancing = config.get("balancing")
    if balancing is not None:
        if (
            not isinstance(balancing, dict)
            or not {"mode", "seed", "minimum_patches_per_cell"} <= set(balancing)
            or set(balancing)
            - {"mode", "seed", "minimum_patches_per_cell", "minimum_training_retention"}
            or balancing["mode"] != "class_centre"
            or type(balancing["seed"]) is not int
            or balancing["seed"] < 0
            or type(balancing["minimum_patches_per_cell"]) is not int
            or balancing["minimum_patches_per_cell"] < 2
            or type(balancing.get("minimum_training_retention", 0.5)) not in (int, float)
            or not 0 < balancing.get("minimum_training_retention", 0.5) <= 1
        ):
            raise ValueError("Invalid class-centre balancing configuration")
        balancing = {"minimum_training_retention": 0.5, **balancing}
        parent_config["balancing"] = balancing
    binding = {
        "bundle": str(bundle.resolve()),
        "bundle_manifest_sha256": file_hash(bundle / "manifest.json"),
        "features": inputs,
    }
    if balancing is not None:
        # Curator changes invalidate balanced splits, without changing embeddings.
        binding["balancing_code_sha256"] = file_hash(Path(__file__).with_name("benchmark_data.py"))
    identity = digest(
        {
            "config": parent_config,
            "inputs": binding,
            "bridge_sha256": file_hash(Path(__file__)),
            "library_sha256": experiment_code_hash(),
            "parent_metric_signature": PARENT_METRIC_SIGNATURE,
            "versions": environment_versions(),
        }
    )
    output = root / config["parent_output"] / f"patch_probes-{identity[:12]}"
    return config, parent_config, output, identity, bundle, bundle_manifest, binding


def link_artifact(source, destination):
    """Reference immutable existing artifacts rather than duplicate embeddings."""
    source, destination = Path(source).resolve(), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        if destination.resolve() != source:
            raise ValueError(f"Unexpected artifact link: {destination}")
    elif destination.exists():
        raise FileExistsError(f"Will not replace existing artifact: {destination}")
    else:
        destination.symlink_to(source)


def prepare_parent(parent_config, output, identity, bundle, bundle_manifest, binding):
    path = output / "prepared.json"
    if path.exists():
        previous = read_json(path)
        if previous["identity"] != identity or previous["inputs"] != binding:
            raise ValueError("Parent preparation changed")
        verify_prepared(output, previous)
        return previous
    manifest = {"identity": identity, "inputs": binding, "cohorts": {}, "files": {}}
    for name, spec in parent_config["cohorts"].items():
        prefix = f"prepared/{name}/"
        for relative, checksum in bundle_manifest["files"].items():
            if relative.startswith(prefix):
                if parent_config.get("balancing") and relative.startswith(
                    (prefix + "splits/", prefix + "source_cv/")
                ):
                    continue
                link_artifact(bundle / relative, output / relative)
                manifest["files"][relative] = checksum
        for model in parent_config["models"]:
            relative = prefix + model + ".npy"
            feature = binding["features"][f"{name}/{model}"]
            link_artifact(feature["path"], output / relative)
            manifest["files"][relative] = feature["sha256"]
        if parent_config.get("balancing"):
            cohort = Cohort(bundle, name, {"cohorts": {name: spec}})
            spec = balance_task(
                cohort, output / prefix, parent_config["balancing"], parent_config["probe"]
            )
            for artifact in (output / prefix).rglob("*"):
                if artifact.is_file():
                    relative = str(artifact.relative_to(output))
                    if relative not in manifest["files"]:
                        manifest["files"][relative] = file_hash(artifact)
        manifest["cohorts"][name] = spec
    write_json(path, manifest)
    return manifest


def verify_source_cv(cohort, plan, split, labels, settings):
    """Check the deterministic probe's folds against the curator's sealed folds."""
    folds = source_cv(
        labels,
        cohort.groups,
        split["train"],
        cohort.classes,
        plan["seed"],
        maximum=settings["cv_folds"],
    )
    with np.load(cohort.folder / "source_cv" / f"{plan['key']}.npz", allow_pickle=False) as saved:
        expected_keys = {
            f"{kind}_{i}" for i in range(len(folds)) for kind in ("train", "validation")
        }
        if set(saved.files) != expected_keys or len(folds) != plan["source_cv_folds"]:
            raise ValueError("Probe CV settings differ from the saved source-only folds")
        for i, (a, b) in enumerate(folds):
            if not (
                np.array_equal(a, saved[f"train_{i}"])
                and np.array_equal(b, saved[f"validation_{i}"])
            ):
                raise ValueError("Probe CV differs from the saved source-only folds")


def predict_model(config, cohort, model, plan, split, folder, binding):
    checkpoint = folder / "checkpoint.json"
    if checked_checkpoint(checkpoint, binding):
        LOG.info("SKIP completed probe: %s/%s/%s", cohort.folder.name, plan["key"], model)
        return
    allowed = np.sort(
        np.concatenate(
            [
                split[key]
                for key in ("train", "reference", "validation_geometry", "validation_outcome")
            ]
        )
    )
    labels = cohort.label_values(allowed, forbidden_centres=(plan["target"],))
    check_label_budget(labels, cohort.groups, split)
    verify_source_cv(cohort, plan, split, labels, config["probe"])
    features = cohort.features(model)
    probe = fit_probe(
        features,
        labels,
        cohort.groups,
        split["train"],
        split["reference"],
        cohort.classes,
        config["probe"],
        plan["seed"],
    )
    scores, diagnostics, predicted, probability = legacy_score_metrics(
        features,
        labels,
        cohort.centres,
        cohort.groups,
        split["train"],
        split["reference"],
        split["validation_geometry"],
        split["target_test"],
        probe,
        cohort.classes,
        config["metrics"],
        plan["seed"],
    )
    validation_prediction, _ = probe.predict(features[split["validation_outcome"]])
    id_prediction, id_probability = probe.predict(features[split["id_test"]])
    folder.mkdir(parents=True, exist_ok=True)
    save_probe(folder / "probe.joblib", probe)
    write_npz(
        folder / "target_predictions.npz",
        indices=split["target_test"],
        prediction=predicted,
        probability=probability,
    )
    write_npz(
        folder / "id_predictions.npz",
        indices=split["id_test"],
        prediction=id_prediction,
        probability=id_probability,
    )
    write_json(
        folder / "results.json",
        {
            "model": model,
            "scores": scores,
            "diagnostics": diagnostics,
            "validation_mcc": mcc(labels[split["validation_outcome"]], validation_prediction),
            "probe_c": probe.c,
            "probe_cv_mcc": probe.cv_mcc,
            "temperature": probe.temperature,
            "label_policy": {
                "target_labels_loaded": False,
                "final_source_id_labels_exposed": False,
            },
        },
    )
    names = ("probe.joblib", "target_predictions.npz", "id_predictions.npz", "results.json")
    write_json(
        checkpoint,
        {"binding": binding, "files": {name: file_hash(folder / name) for name in names}},
    )


def predict_parent(config, output, identity, manifest):
    prepared_sha256 = file_hash(output / "prepared.json")
    path = output / "predictions_manifest.json"
    if path.exists():
        previous = read_json(path)
        if previous["identity"] != identity or previous["prepared_sha256"] != prepared_sha256:
            raise ValueError("Parent prediction seal changed")
        verify_predictions(output, previous)
        return previous
    episodes, files = [], {}
    total = sum(len(c["plans"]) for c in manifest["cohorts"].values()) * len(config["models"])
    completed = 0
    for name in config["cohorts"]:
        cohort = Cohort(output, name, manifest)
        for plan in cohort.spec["plans"]:
            split = cohort.split(plan)
            relative = f"predictions/{name}/{plan['key']}"
            for model in config["models"]:
                folder = output / relative / model
                binding = {
                    "identity": identity,
                    "prepared_sha256": prepared_sha256,
                    "cohort": name,
                    "plan": plan,
                    "model": model,
                }
                predict_model(config, cohort, model, plan, split, folder, binding)
                for artifact in folder.iterdir():
                    if artifact.is_file() and ".partial" not in artifact.name:
                        files[str(artifact.relative_to(output))] = file_hash(artifact)
                completed += 1
                LOG.info("Probes %d/%d: %s/%s/%s", completed, total, name, plan["key"], model)
            episodes.append({"cohort": name, "plan": plan, "folder": relative})
    seal = {
        "identity": identity,
        "prepared_sha256": prepared_sha256,
        "endpoint": "MCC",
        "complete": True,
        "episodes": episodes,
        "files": files,
        "test_labels_used_for_predictions": False,
    }
    write_json(path, seal)
    return seal


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["run", "prepare", "predict"])
    parser.add_argument("--config", default="configs/experiments/patch_model_selection.yaml")
    parser.add_argument("--plan", action="store_true", help="Read-only; never fit or decode labels")
    parser.add_argument("--reuse-selection-run")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    LOG.info("Verifying sealed splits and completed embedding checksums; CPU only")
    loaded = load_inputs(args.config)
    config, parent_config, output, identity, bundle, bundle_manifest, binding = loaded
    episodes = sum(len(c["plans"]) for c in parent_config["cohorts"].values())
    if args.plan:
        print(
            f"CPU plan: {len(parent_config['models'])} models, "
            f"{len(parent_config['cohorts'])} tasks, {episodes} episodes, "
            f"{episodes * len(parent_config['models'])} model/episode probes"
        )
        print(f"Models: {', '.join(parent_config['models'])}")
        if parent_config.get("balancing"):
            print(
                "Balanced companion: separate trusted curation; equal class-centre "
                "cells within each partition after full-patient allocation; "
                "training-retention safeguard and small-partition warnings."
            )
        print(f"Parent: {output}")
        return 0
    with stage_lock(output, args.stage), threadpool_limits(limits=config["threads"]):
        (output / "logs").mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(output / "logs" / "benchmark.log")
        logging.getLogger().addHandler(handler)
        try:
            manifest = prepare_parent(
                parent_config,
                output,
                identity,
                bundle,
                bundle_manifest,
                binding,
            )
            write_json(
                output / "run.json",
                {
                    "identity": identity,
                    "config": {**parent_config, "cohorts": manifest["cohorts"]},
                    "versions": environment_versions(),
                },
            )
            if args.stage == "prepare":
                print(f"Prepared parent: {output}")
                return 0
            predict_parent(parent_config, output, identity, manifest)
        finally:
            logging.getLogger().removeHandler(handler)
            handler.close()
    if args.stage == "run":
        loaded_selection = workflow.load_config(
            args.config,
            str(output),
            args.reuse_selection_run,
        )
        selection_config, selection_output, sid, sbinding, smanifest, parent_seal = loaded_selection
        with stage_lock(selection_output, "run"), threadpool_limits(limits=config["threads"]):
            (selection_output / "logs").mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(selection_output / "logs" / "run.log")
            logging.getLogger().addHandler(handler)
            try:
                workflow.check_source(selection_config, sbinding, smanifest, parent_seal)
                workflow.score(
                    selection_config, selection_output, sid, sbinding, smanifest, parent_seal
                )
                evaluation.evaluate(
                    selection_config, selection_output, sid, sbinding, smanifest, parent_seal
                )
                reporting.report(selection_output)
                if config.get("comparison_run"):
                    reporting.compare_runs(
                        reference=Path(config["root"]) / config["comparison_run"],
                        balanced=selection_output,
                    )
            finally:
                logging.getLogger().removeHandler(handler)
                handler.close()
        print(f"Report: {selection_output / 'evaluation/report.csv'}")
        print(f"By dataset: {selection_output / 'evaluation/report_by_dataset.csv'}")
    print(f"{args.stage} complete: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
