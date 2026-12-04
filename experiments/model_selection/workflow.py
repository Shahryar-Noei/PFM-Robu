"""Immutable extension of an existing completed embedding/probe experiment."""

import logging
import re
import time
from pathlib import Path

import joblib
import numpy as np
import yaml

from experiments.metric_prediction.artifacts import (
    digest,
    environment_versions,
    experiment_code_hash,
    file_hash,
    read_json,
    stage_lock,
    write_json,
)
from experiments.metric_prediction.data import Cohort, verify_prepared
from experiments.metric_prediction.protocol import verify_predictions

from .cache import cached_result, discover, signatures
from .metrics import (
    VALIDATION_PREDICTION_METRICS,
    advanced_catalog,
    advanced_scores,
    base_catalog,
    biological_boundary_catalog,
    biological_boundary_overlap_catalog,
    biological_boundary_overlap_scores,
    biological_boundary_scores,
    biological_boundary_variant_catalog,
    biological_boundary_variant_scores,
    biological_radial_boundary_catalog,
    biological_radial_boundary_scores,
    biological_standardized_boundary_catalog,
    biological_standardized_boundary_scores,
    check_label_budget,
    literature_catalog,
    literature_scores,
    metric_catalog,
    pathorob_options,
    pathorob_reference,
    pathorob_scores,
    score_base_model,
    score_model,
    sensitivity_scores,
    validate_advanced,
    validate_literature,
    validation_prediction_scores,
    variant_catalog,
    weight_tag,
)
from .metrics import (
    validate_sensitivity as validate_settings,
)

LOG = logging.getLogger(__name__)

DEFAULT_METRICS = {
    "class_source": "train",
    "class_samples_per_class": 128,
    "fisher_ridge": 1e-3,
    "snd_samples": 1024,
    "snd_temperature": 0.05,
    "knn_k": 15,
    "domain_c": 1.0,
    "max_iter": 2000,
    "importance_clip": 20.0,
    "importance_min_ess_fraction": 0.1,
    "joint_probe": True,
    "mmd_weights": [0.0, 0.1, 0.5, 1.0, 2.0],
}


def read_config(path, visited=()):
    path = Path(path).resolve()
    if path in visited:
        raise ValueError("Configuration inheritance cycle")
    data = yaml.safe_load(path.read_text())
    if "extends" in data:
        parent = read_config(path.parent / data.pop("extends"), (*visited, path))
        data["metrics"] = {**parent.get("metrics", {}), **data.get("metrics", {})}
        parent.update(data)
        return parent
    data["root"] = str((path.parent / data["root"]).resolve())
    return data


def load_config(path, input_override=None, reuse_override=None):
    path = Path(path).resolve()
    config = read_config(path)
    root = Path(config.pop("root"))
    source = (root / (input_override or config["input_run"])).resolve()
    config["root"], config["input_run"] = str(root), str(source)
    parent_run = read_json(source / "run.json")
    parent_manifest = read_json(source / "prepared.json")
    parent_seal = read_json(source / "predictions_manifest.json")
    if not parent_seal.get("complete") or parent_seal.get("test_labels_used_for_predictions"):
        raise ValueError("A completed, label-isolated parent prediction run is required")
    if (
        parent_run["identity"] != parent_manifest["identity"]
        or parent_run["identity"] != parent_seal["identity"]
    ):
        raise ValueError("Parent run, preparation and prediction identities disagree")
    if file_hash(source / "prepared.json") != parent_seal["prepared_sha256"]:
        raise ValueError("Parent prepared manifest changed after prediction")
    all_models = list(parent_run["config"]["models"])
    models = config.get("models") or all_models
    if len(models) < 2 or len(set(models)) != len(models) or not set(models) <= set(all_models):
        raise ValueError("Select at least two distinct models from the parent run")
    for model in models:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model):
            raise ValueError(f"Unsafe model identifier: {model}")
    config["models"] = models
    config["cohorts"] = config.get("cohorts") or list(parent_manifest["cohorts"])
    config["seeds"] = config.get("seeds") or parent_run["config"]["seeds"]
    if len(set(config["cohorts"])) != len(config["cohorts"]) or not set(config["cohorts"]) <= set(
        parent_manifest["cohorts"]
    ):
        raise ValueError("Unknown or repeated cohort")
    if len(set(config["seeds"])) != len(config["seeds"]) or not set(config["seeds"]) <= set(
        parent_run["config"]["seeds"]
    ):
        raise ValueError("Unknown or repeated split seed")
    parent_geometry = {
        k: parent_run["config"]["metrics"][k]
        for k in ("max_samples", "pca_components", "projections", "epsilon")
    }
    settings = {**DEFAULT_METRICS, **parent_geometry, **config.get("metrics", {})}
    if any(settings[k] != v for k, v in parent_geometry.items()):
        raise ValueError(
            "Keep max_samples/PCA/projections/epsilon equal to parent for reused metrics"
        )
    if settings["class_source"] not in ("train", "reference"):
        raise ValueError("class_source must be train or reference")
    for key in ("class_samples_per_class", "snd_samples", "knn_k", "max_iter"):
        if not isinstance(settings[key], int) or settings[key] < (3 if key == "snd_samples" else 2):
            raise ValueError(f"Invalid integer metric setting: {key}")
    for key in ("fisher_ridge", "snd_temperature", "domain_c"):
        if not np.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"metrics.{key} must be positive and finite")
    if settings["importance_clip"] < 1 or not np.isfinite(settings["importance_clip"]):
        raise ValueError("importance_clip must be finite and >= 1")
    if not 0 < settings["importance_min_ess_fraction"] <= 1:
        raise ValueError("importance_min_ess_fraction must be in (0,1]")
    weights = settings["mmd_weights"]
    if not weights or any(not np.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Use nonnegative, finite, fixed MMD weights")
    if len({weight_tag(w) for w in weights}) != len(weights):
        raise ValueError("MMD weights must have distinct identifiers")
    if not isinstance(settings["joint_probe"], bool):
        raise ValueError("joint_probe must be true or false")
    validate_settings(settings)
    validate_literature(settings)
    validate_advanced(settings)
    pathorob_options(settings)
    config["metrics"] = settings
    if not isinstance(config["threads"], int) or config["threads"] < 1:
        raise ValueError("threads must be a positive integer")
    evaluation = config["evaluation"]
    if (
        evaluation["bootstrap_repetitions"] < 20
        or not np.isfinite(evaluation["tie_tolerance"])
        or evaluation["tie_tolerance"] < 0
    ):
        raise ValueError("Use >=20 bootstrap repetitions and a finite nonnegative tie tolerance")
    binding = {
        "parent_identity": parent_seal["identity"],
        "parent_predictions_sha256": file_hash(source / "predictions_manifest.json"),
        "parent_prepared_sha256": file_hash(source / "prepared.json"),
    }
    if reuse_override:
        reuse = (root / reuse_override).resolve()
        previous_seal = read_json(reuse / "scores_manifest.json")
        if {k: previous_seal["binding"].get(k) for k in binding} != binding:
            raise ValueError("Reused selection scores belong to a different parent run")
        if not previous_seal.get("complete") or previous_seal.get(
            "target_labels_used_for_selection"
        ):
            raise ValueError("Reuse requires a completed label-isolated selection run")
        config["reuse_selection_run"] = str(reuse)
        binding["reuse_scores_manifest_sha256"] = file_hash(reuse / "scores_manifest.json")
    own_code = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    identity = digest(
        {
            "schema": 1,
            "config": config,
            "binding": binding,
            "code": own_code,
            "selector_signatures": signatures(settings, models),
            "parent_library_code": experiment_code_hash(),
            "environment": environment_versions(),
        }
    )
    output = root / config["output"] / f"{path.stem}-{identity[:12]}"
    return config, output, identity, binding, parent_manifest, parent_seal


def selected_episodes(config, seal):
    return [
        e
        for e in seal["episodes"]
        if e["cohort"] in config["cohorts"] and e["plan"]["seed"] in config["seeds"]
    ]


def check_source(config, binding, manifest, seal):
    source = Path(config["input_run"])
    if (
        file_hash(source / "predictions_manifest.json") != binding["parent_predictions_sha256"]
        or file_hash(source / "prepared.json") != binding["parent_prepared_sha256"]
    ):
        raise ValueError("Parent manifest changed")
    verify_prepared(source, manifest)
    verify_predictions(source, seal)
    if config.get("reuse_selection_run"):
        reuse = Path(config["reuse_selection_run"])
        if file_hash(reuse / "scores_manifest.json") != binding["reuse_scores_manifest_sha256"]:
            raise ValueError("Reused selection manifest changed")
        reused_seal = read_json(reuse / "scores_manifest.json")
        verify_scores(reuse, reused_seal, reused_seal["identity"], reused_seal["binding"])


def verify_scores(output, seal, identity, binding):
    if not seal.get("complete") or seal.get("target_labels_used_for_selection"):
        raise ValueError("Incomplete or label-contaminated selection seal")
    if seal["identity"] != identity or seal["binding"] != binding:
        raise ValueError("Selection run/input identity changed")
    for relative, checksum in seal["files"].items():
        if file_hash(output / relative) != checksum:
            raise ValueError(f"Frozen selection scores changed: {relative}")


def refresh_camelyon_ri(previous):
    """Correct the historical fixed-pair restriction without changing other scores.

    This deliberately scoped migration preserves historical signatures for every
    other metric. TCGA and other cohorts retain their original results verbatim;
    only Camelyon's panel enumeration changed in this correction.
    """
    previous = Path(previous).resolve()
    old_run = read_json(previous / "run.json")
    old = read_json(previous / "scores_manifest.json")
    verify_scores(previous, old, old_run["identity"], old_run["binding"])
    config = old_run["config"]
    source = Path(config["input_run"])
    binding = old_run["binding"]
    for filename, key in (
        ("prepared.json", "parent_prepared_sha256"),
        ("predictions_manifest.json", "parent_predictions_sha256"),
    ):
        if file_hash(source / filename) != binding[key]:
            raise ValueError(f"Parent binding changed: {filename}")
    prepared = read_json(source / "prepared.json")
    signature = signatures(config["metrics"], old["models"])["pathorob_ri"]
    correction = {
        "kind": "camelyon_all_development_pairs",
        "previous_run": str(previous),
        "previous_manifest_sha256": file_hash(previous / "scores_manifest.json"),
        "pathorob_signature": signature,
        "target_inputs_used": False,
    }
    identity = digest({"previous_identity": old["identity"], "correction": correction})
    output = previous.parent / f"camelyon_ri_corrected-{identity[:12]}"
    with stage_lock(output, "refresh-camelyon-ri"):
        write_json(output / "run.json", {**old_run, "identity": identity, "correction": correction})
        cohort = Cohort(source, "camelyon", prepared)
        # Verify the exact sealed data used for the new calculation.
        prefix = "prepared/camelyon/"
        for relative, checksum in prepared["files"].items():
            if relative.startswith(prefix) and file_hash(source / relative) != checksum:
                raise ValueError(f"Prepared artifact changed: {relative}")
        files = {}
        for number, episode in enumerate(old["episodes"], 1):
            name, plan = episode["cohort"], episode["plan"]
            relatives = [f"scores/{name}/{plan['key']}/{m}.json" for m in old["models"]]
            if all((output / relative).exists() for relative in relatives):
                for relative in relatives:
                    item = read_json(output / relative)
                    if item["binding"]["identity"] != identity:
                        raise ValueError("Correction checkpoint identity changed")
                    files[relative] = file_hash(output / relative)
                continue
            results = None
            if name == "camelyon":
                split = cohort.split(plan)
                allowed = np.sort(
                    np.concatenate(
                        [
                            split[k]
                            for k in (
                                "train",
                                "reference",
                                "validation_geometry",
                                "validation_outcome",
                            )
                        ]
                    )
                )
                labels = cohort.label_values(allowed, forbidden_centres=(plan["target"],))
                LOG.info(
                    "Refreshing Camelyon RI %d/%d: %s", number, len(old["episodes"]), plan["key"]
                )
                results = pathorob_scores(
                    {m: cohort.features(m) for m in old["models"]},
                    labels,
                    cohort.centres,
                    cohort.groups,
                    split,
                    cohort.classes,
                    config["metrics"],
                    plan["seed"],
                    cohort="camelyon",
                )
            for model, relative in zip(old["models"], relatives, strict=True):
                item = read_json(previous / relative)
                item["binding"]["identity"] = identity
                if results is not None:
                    item["result"]["unavailable"].pop("pathorob_ri", None)
                    merge_result(item["result"], results[model], {"pathorob_ri"}, "pathorob_ri")
                write_json(output / relative, item)
                files[relative] = file_hash(output / relative)
        seal = {
            **old,
            "identity": identity,
            "files": files,
            "correction": correction,
            "metric_signatures": {**old["metric_signatures"], "pathorob_ri": signature},
        }
        write_json(output / "scores_manifest.json", seal)
    return output


def score(config, output, identity, binding, manifest, parent_seal):
    seal_path = output / "scores_manifest.json"
    if seal_path.exists():
        existing = read_json(seal_path)
        verify_scores(output, existing, identity, binding)
        if existing.get("metric_signatures") != signatures(config["metrics"], config["models"]):
            raise ValueError("Completed score signatures differ from the loaded implementation")
        LOG.info("All %d score files already calculated", len(existing["files"]))
        return existing
    source = Path(config["input_run"])
    settings = config["metrics"]
    catalog = metric_catalog(settings)
    wanted = set(catalog)
    metric_signatures = signatures(settings, config["models"])
    candidates = discover(config, output, binding, metric_signatures)
    LOG.info("Found %d compatible cached runs", len(candidates))
    # Support programmatic scoring and interrupted-run discovery, too.
    write_json(
        output / "run.json",
        {
            "identity": identity,
            "binding": binding,
            "config": config,
            "versions": environment_versions(),
        },
    )
    for model in config["models"]:
        catalog[f"always_{model}"] = {
            "family": "fixed-model baseline",
            "labels": "none",
            "direction": "higher_is_better",
            "definition": f"Always choose {model}; no outcome-based tuning.",
        }
    cohorts = {}
    episodes, files = [], {}
    selected = selected_episodes(config, parent_seal)
    total_reused = total_computed = 0
    ri_reference_cache = {}
    for number, episode in enumerate(selected, 1):
        name, plan = episode["cohort"], episode["plan"]
        ri_results = None
        for model in config["models"]:
            relative = f"scores/{name}/{plan['key']}/{model}.json"
            destination = output / relative
            expected = {"identity": identity, "cohort": name, "plan": plan, "model": model}
            if destination.exists():
                existing = read_json(destination)
                if existing.get("binding") != expected or set(existing["result"]["scores"]) != set(
                    catalog
                ):
                    raise ValueError(f"Stale selection checkpoint: {destination}")
                LOG.info("Reusing completed %s", relative)
            else:
                started = time.monotonic()
                result = cached_result(candidates, relative, expected, wanted)
                missing = wanted - result["scores"].keys()
                reused = len(result["scores"])
                # New fixed-weight combinations need only existing scalar scores.
                for metric in sorted(missing):
                    if not metric.startswith("validation_mcc_minus_"):
                        continue
                    values = result["scores"]
                    weight = float(metric.rsplit("_w", 1)[1].replace("p", "."))
                    dependencies = {"validation_mcc"}
                    if weight:
                        dependencies.add("negative_mmd_st")
                        if "extra" in metric:
                            dependencies.add("negative_mmd_sv")
                    if dependencies <= values.keys() and all(
                        values[key] is not None for key in dependencies
                    ):
                        value = values["validation_mcc"]
                        if weight:
                            distance = -values["negative_mmd_st"]
                            if "extra" in metric:
                                distance += values["negative_mmd_sv"]
                            value -= weight * distance
                        values[metric] = value
                missing = wanted - result["scores"].keys()
                if missing:
                    if name not in cohorts:
                        cohorts[name] = Cohort(source, name, manifest)
                    cohort = cohorts[name]
                    split = cohort.split(plan)
                    allowed = np.sort(
                        np.concatenate(
                            [
                                split[k]
                                for k in (
                                    "train",
                                    "reference",
                                    "validation_geometry",
                                    "validation_outcome",
                                )
                            ]
                        )
                    )
                    labels = cohort.label_values(allowed, forbidden_centres=(plan["target"],))
                    check_label_budget(labels, cohort.groups, split)
                    folder = source / episode["folder"] / model
                    probe = (
                        None if missing == {"pathorob_ri"} else joblib.load(folder / "probe.joblib")
                    )
                    features = cohort.features(model)
                    if "pathorob_ri" in missing:
                        if ri_results is None:
                            reference_key = None
                            try:
                                _, grid, detail = pathorob_reference(
                                    labels,
                                    cohort.centres,
                                    cohort.groups,
                                    split,
                                    cohort.classes,
                                    settings,
                                    plan["seed"],
                                    name,
                                )
                                reference_key = digest((name, detail, grid.tolist()))
                            except ValueError:
                                pass  # The scorer records the explicit unavailable reason.
                            if reference_key is not None and reference_key in ri_reference_cache:
                                LOG.info("Reusing identical RI reference: %s/%s", name, plan["key"])
                                ri_results = ri_reference_cache[reference_key]
                            else:
                                LOG.info(
                                    "Computing balanced PathoROB panel: %s/%s", name, plan["key"]
                                )
                                ri_results = pathorob_scores(
                                    {m: cohort.features(m) for m in config["models"]},
                                    labels,
                                    cohort.centres,
                                    cohort.groups,
                                    split,
                                    cohort.classes,
                                    settings,
                                    plan["seed"],
                                    cohort=name,
                                )
                                if reference_key is not None:
                                    ri_reference_cache[reference_key] = ri_results
                        merge_result(result, ri_results[model], {"pathorob_ri"}, "pathorob_ri")
                        missing = wanted - result["scores"].keys()
                    base_missing = missing & set(base_catalog(settings))
                    if base_missing:
                        validation_missing = base_missing & set(VALIDATION_PREDICTION_METRICS)
                        if result["scores"] and base_missing == validation_missing:
                            values, detail = validation_prediction_scores(
                                features,
                                split["validation_outcome"],
                                cohort.groups,
                                probe,
                                settings,
                                plan["seed"],
                            )
                            merge_result(
                                result,
                                {"scores": values, "unavailable": {}, "diagnostics": detail},
                                validation_missing,
                                "validation",
                            )
                        else:
                            original = read_json(folder / "results.json")
                            with np.load(
                                folder / "target_predictions.npz", allow_pickle=False
                            ) as data:
                                if not np.array_equal(data["indices"], split["target_test"]):
                                    raise ValueError("Saved target rows disagree with parent split")
                                probability = data["probability"]
                            function = score_base_model if result["scores"] else score_model
                            calculated = function(
                                features,
                                labels,
                                cohort.groups,
                                split,
                                cohort.classes,
                                probe,
                                probability,
                                original,
                                settings,
                                plan["seed"],
                            )
                            merge_result(
                                result,
                                calculated,
                                base_missing if result["scores"] else missing,
                                "base",
                            )
                        missing = wanted - result["scores"].keys()
                    for key, panel, function in (
                        ("sensitivity", variant_catalog, sensitivity_scores),
                        ("literature", literature_catalog, literature_scores),
                        ("advanced", advanced_catalog, advanced_scores),
                        (
                            "biological_boundary_radial",
                            biological_radial_boundary_catalog,
                            biological_radial_boundary_scores,
                        ),
                        (
                            "biological_boundary_overlap",
                            biological_boundary_overlap_catalog,
                            biological_boundary_overlap_scores,
                        ),
                        (
                            "biological_boundary",
                            biological_boundary_catalog,
                            biological_boundary_scores,
                        ),
                        (
                            "biological_boundary_variants",
                            biological_boundary_variant_catalog,
                            biological_boundary_variant_scores,
                        ),
                        (
                            "biological_boundary_standardized",
                            biological_standardized_boundary_catalog,
                            biological_standardized_boundary_scores,
                        ),
                    ):
                        names = missing & set(panel(settings))
                        if names:
                            calculated = function(
                                features,
                                labels,
                                cohort.groups,
                                split,
                                probe,
                                settings,
                                plan["seed"],
                                names=names,
                            )
                            merge_result(result, calculated, names, key)
                if set(result["scores"]) != wanted:
                    raise ValueError("Incremental scoring did not produce the configured panel")
                for fixed in config["models"]:
                    result["scores"][f"always_{fixed}"] = float(model == fixed)
                write_json(
                    destination,
                    {"binding": expected, "result": result, "seconds": time.monotonic() - started},
                )
                total_reused += reused
                total_computed += len(wanted) - reused
                LOG.info(
                    "%d/%d %s/%s %s: reused %d, calculated %d (%.1fs)",
                    number,
                    len(selected),
                    name,
                    plan["key"],
                    model,
                    reused,
                    len(wanted) - reused,
                    time.monotonic() - started,
                )
            files[relative] = file_hash(destination)
        episodes.append({"cohort": name, "plan": plan})
    if not episodes:
        raise ValueError("No matching parent episodes")
    seal = {
        "identity": identity,
        "binding": binding,
        "complete": True,
        "target_labels_used_for_selection": False,
        "endpoint": "target_MCC_model_selection",
        "models": config["models"],
        "episodes": episodes,
        "metrics": catalog,
        "files": files,
        "metric_signatures": metric_signatures,
        "cache": {"reused_scores": total_reused, "calculated_scores": total_computed},
    }
    write_json(seal_path, seal)
    return seal


def merge_result(result, calculated, names, section):
    result["scores"].update({k: calculated["scores"][k] for k in names})
    result["unavailable"].update({k: v for k, v in calculated["unavailable"].items() if k in names})
    if section == "base":
        result["diagnostics"].update(calculated["diagnostics"])
    else:
        result["diagnostics"][section] = calculated["diagnostics"]
