"""Discover integrity-checked scores with matching inputs and metric implementations."""

import ast
import inspect
import logging
import textwrap
from pathlib import Path

from experiments.metric_prediction.artifacts import (
    digest,
    environment_versions,
    file_hash,
    read_json,
)
from experiments.metric_prediction.probes import Probe

from . import metrics

LOG = logging.getLogger(__name__)
EXTENSIONS = {"sensitivity", "literature", "advanced"}
_ENUMERATORS = {
    "metric_catalog",
    "base_catalog",
    "variant_specs",
    "literature_specs",
    "advanced_specs",
    "variant_catalog",
    "literature_catalog",
    "advanced_catalog",
    "biological_boundary_catalog",
    "biological_boundary_variant_catalog",
    "biological_standardized_boundary_catalog",
    "biological_boundary_versions",
    "biological_boundary_overlap_catalog",
    "biological_radial_boundary_catalog",
}


def implementation_hash(root):
    """Hash formula ASTs and their helper functions, excluding panel enumeration/docs."""
    seen = {}

    def visit(function):
        key = function.__module__ + "." + function.__qualname__
        if key in seen:
            return
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                    if isinstance(first.value.value, str):
                        node.body.pop(0)
        seen[key] = ast.dump(tree, include_attributes=False)
        namespace = function.__globals__
        for name in {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}:
            value = namespace.get(name)
            if name in _ENUMERATORS:
                continue
            if inspect.isfunction(value) and value.__module__.startswith("experiments."):
                visit(value)
            elif isinstance(value, (str, int, float, tuple, list, set, frozenset, dict)):
                # Only constants used by the calculation, not the display registry.
                if name.isupper():
                    seen["constant:" + name] = repr(
                        sorted(value) if isinstance(value, (set, frozenset)) else value
                    )

    visit(root)
    visit(Probe.predict)
    return digest(seen)


def signatures(settings, models=()):
    """Adding variants does not change the keys of already configured variants."""
    catalogs = metrics.metric_catalog(settings)
    hashes = {
        "base": implementation_hash(metrics.score_base_model),
        "pathorob": implementation_hash(metrics.pathorob_scores),
        "sensitivity": implementation_hash(metrics.sensitivity_scores),
        "literature": implementation_hash(metrics.literature_scores),
        "advanced": implementation_hash(metrics.advanced_scores),
        "biological_boundary": implementation_hash(metrics.biological_boundary_scores),
        "biological_boundary_variants": implementation_hash(
            metrics.biological_boundary_variant_scores
        ),
        "biological_boundary_standardized": implementation_hash(
            metrics.biological_standardized_boundary_scores
        ),
        "biological_boundary_overlap": implementation_hash(
            metrics.biological_boundary_overlap_scores
        ),
        "biological_boundary_radial": implementation_hash(
            metrics.biological_radial_boundary_scores
        ),
    }
    common = {
        k: v
        for k, v in settings.items()
        if k
        not in EXTENSIONS
        | {"mmd_weights", "pathorob", "biological_boundary", "biological_boundary_versions"}
    }
    variant_specs = metrics.variant_specs(settings)
    result = {}
    for name in catalogs:
        if name in metrics.biological_radial_boundary_catalog(settings):
            family = "biological_boundary_radial"
            options = {k: settings[k] for k in ("class_samples_per_class", "epsilon")}
        elif name in metrics.biological_boundary_overlap_catalog(settings):
            family = "biological_boundary_overlap"
            options = {k: settings[k] for k in ("class_samples_per_class", "epsilon")}
        elif name == "biological_boundary_standardized":
            family = "biological_boundary_standardized"
            options = {k: settings[k] for k in ("class_samples_per_class", "epsilon")}
        elif name in metrics.biological_boundary_variant_catalog(settings):
            family = "biological_boundary_variants"
            options = {k: settings[k] for k in ("class_samples_per_class", "epsilon")}
        elif name == "biological_boundary_margin":
            family = "biological_boundary"
            options = {k: settings[k] for k in ("class_samples_per_class", "epsilon")}
        elif name == "pathorob_ri":
            family = "pathorob"
            options = {**metrics.pathorob_options(settings), "model_panel": sorted(models)}
        elif name.startswith("literature__"):
            family = "literature"
            spec = metrics.parse_literature_name(name)
            options = {"spec": spec}
            configured = settings[family]
            if spec["calibration"] == "validation_temperature":
                options["temperature_bounds"] = configured.get("temperature_bounds", [0.1, 10.0])
            if spec["method"] in {"cot", "cott"}:
                options["transport_samples"] = configured.get("transport_samples", 1024)
            if spec["method"] == "mano":
                options.update(p=configured.get("mano_p", 4), eta=configured.get("mano_eta", 5))
        elif name.startswith("advanced__"):
            family = "advanced"
            spec = metrics.parse_advanced_name(name)
            options = {
                "spec": spec,
                **{k: v for k, v in settings[family].items() if k != "methods"},
            }
            options["max_iter"] = settings["max_iter"]
            options["epsilon"] = settings["epsilon"]
        elif name in variant_specs:
            family = "sensitivity"
            options = {
                "spec": variant_specs[name],
                **{
                    k: settings[k]
                    for k in [
                        "max_samples",
                        "epsilon",
                        "projections",
                        "snd_samples",
                        "snd_temperature",
                    ]
                },
            }
            if variant_specs[name].get("calibration") == "validation_temperature":
                options["temperature_bounds"] = settings[family].get(
                    "temperature_bounds", [0.1, 10.0]
                )
        else:
            family = "base"
            options = common
        result[name] = digest(
            {
                "metric": name,
                "options": options,
                "implementation": hashes[family],
                "environment": environment_versions(),
            }
        )
    return result


def discover(config, output, binding, expected_signatures):
    """Return candidates before reading any target outcomes; never rank by outcomes."""
    paths = set(Path(output).parent.glob("*/scores_manifest.json"))
    explicit = config.get("reuse_selection_run")
    if explicit:
        paths.add(Path(explicit) / "scores_manifest.json")
    migration_file = Path(__file__).with_name("cache_migrations.json")
    migrations = read_json(migration_file) if migration_file.exists() else {}
    candidates = []
    for path in sorted(paths):
        if path.parent.resolve() == Path(output).resolve():
            continue
        try:
            seal = read_json(path)
            if (
                not seal.get("complete")
                or seal.get("target_labels_used_for_selection") is not False
            ):
                continue
            if any(
                seal.get("binding", {}).get(k) != binding[k]
                for k in ("parent_identity", "parent_predictions_sha256", "parent_prepared_sha256")
            ):
                continue
            manifest_hash = file_hash(path)
            cached = seal.get("metric_signatures")
            audited = migrations.get("manifests", {}).get(manifest_hash)
            if audited is not None:
                # Exact-seal audits can also recover fingerprints produced by
                # an old process inspecting source files changed during its run.
                # Only metrics explicitly listed by that audit are eligible.
                cached = audited
            if cached is None:
                continue
            compatible = {
                name
                for name, signature in expected_signatures.items()
                if cached.get(name) == signature and name in seal["metrics"]
            }
            if compatible:
                candidates.append(
                    {
                        "run": path.parent,
                        "seal": seal,
                        "manifest_sha256": manifest_hash,
                        "metrics": compatible,
                    }
                )
        except (ValueError, KeyError, OSError) as exc:
            if explicit and path.parent.resolve() == Path(explicit).resolve():
                raise
            LOG.warning("Ignoring invalid cache metadata %s: %s", path, exc)
    candidates.sort(key=lambda c: (-len(c["metrics"]), str(c["run"])))
    return candidates


def cached_result(candidates, relative, context, wanted):
    """Verify each reused file and its episode/model context; retain unavailable results."""
    result = {"scores": {}, "unavailable": {}, "diagnostics": {}}
    provenance = []
    for candidate in candidates:
        missing = wanted - result["scores"].keys()
        names = missing & candidate["metrics"]
        checksum = candidate["seal"]["files"].get(relative)
        if not names or checksum is None:
            continue
        source = candidate["run"] / relative
        if file_hash(source) != checksum:
            raise ValueError(f"Frozen cached score changed: {source}")
        item = read_json(source)
        if any(item["binding"].get(k) != context[k] for k in ("cohort", "plan", "model")):
            raise ValueError(f"Cached score context changed: {source}")
        if item["binding"].get("identity") != candidate["seal"]["identity"]:
            raise ValueError(f"Cached score identity changed: {source}")
        for name in names:
            result["scores"][name] = item["result"]["scores"][name]
            if name in item["result"]["unavailable"]:
                result["unavailable"][name] = item["result"]["unavailable"][name]
        for key in ("class_geometry", "mmd_sv", "mmd_st", "class_source", "pca_components"):
            if key in item["result"]["diagnostics"]:
                result["diagnostics"].setdefault(key, item["result"]["diagnostics"][key])
        provenance.append(
            {
                "file": str(source),
                "sha256": checksum,
                "manifest_sha256": candidate["manifest_sha256"],
                "metrics": sorted(names),
            }
        )
        if not wanted - result["scores"].keys():
            break
    if provenance:
        result["diagnostics"].update(reused_score_files=provenance, target_labels_used=False)
    return result
