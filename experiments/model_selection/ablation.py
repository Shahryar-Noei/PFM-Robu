"""Controlled SBBM aggregation ablation; reuse fixed geometry and frozen outcomes.

No classifier fitting, target-label decoding or metric definitions live here.
Missing original diagnostics can be deterministically replayed with an explicit
flag. Every replay must reproduce the sealed original SBBM score.
"""

import argparse
import csv
import hashlib
import logging
from collections import defaultdict
from pathlib import Path
from time import monotonic

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from experiments.metric_prediction.artifacts import (
    digest,
    file_hash,
    read_json,
    stage_lock,
    write_csv,
    write_json,
)
from experiments.metric_prediction.data import Cohort

from .cache import implementation_hash
from .evaluation import aggregate_settings, paired_regret_interval, summarize
from .metrics import biological_boundary_aggregation_ablation, biological_boundary_scores

LOG = logging.getLogger(__name__)
METHODS = ("source_only", "validation_only", "within_mean", "within_min", "shared_min")
DEFINITIONS = {
    "source_only": "Source-reference within-domain margin; fixed source axis.",
    "validation_only": "Validation-geometry within-domain margin; same source axis.",
    "within_mean": "Mean of the two bounded within-domain margins per class pair.",
    "within_min": "Minimum of the two within-domain margins per class pair (primary control).",
    "shared_min": "Minimum of all four within/cross-domain margins (original SBBM).",
}


def sampling_weighting_panel(
    source, prepared, settings, cohort_name, model, entries, destination, signature, caps
):
    """Replay the same estimator with nested caps and paired weighting choices."""
    cohort = Cohort(source, cohort_name, prepared)
    checked = set()

    def check(path):
        relative = str(path.relative_to(source))
        if relative not in checked:
            if file_hash(path) != prepared["files"][relative]:
                raise ValueError(f"Prepared artifact changed: {path}")
            checked.add(relative)

    check(cohort.folder / "rows.csv")
    check(cohort.folder / f"{model}.npy")
    rows = []
    with threadpool_limits(limits=1):
        for entry in entries:
            plan = entry["plan"]
            context = {
                "cohort": cohort_name,
                "model": model,
                **{k: plan[k] for k in ("target", "validation", "seed")},
            }
            path = destination / "checkpoints" / cohort_name / model / f"{plan['key']}.json"
            expected = digest(
                {"experiment": signature, "context": context, "baseline": entry["baseline"]}
            )
            if path.exists():
                saved = read_json(path)
                if saved["input_signature"] != expected or saved["result_sha256"] != digest(
                    saved["result"]
                ):
                    raise ValueError(f"Invalid sampling-ablation checkpoint: {path}")
                result = saved["result"]
            else:
                started = monotonic()
                check(cohort.folder / "splits" / f"{plan['key']}.npz")
                split = cohort.split(plan)
                allowed = np.concatenate(
                    [split[k] for k in ("train", "reference", "validation_geometry")]
                )
                for centre in np.unique(cohort.centres[allowed]):
                    check(cohort.folder / cohort.spec["labels"][centre])
                labels = cohort.label_values(allowed, forbidden_centres=(plan["target"],))
                result = {"scores": {}, "diagnostics": {}}
                for cap in caps:
                    cell_hashes = None
                    for weighting in ("group", "patch"):
                        name = f"cap{cap}_{weighting}"
                        calculated = biological_boundary_scores(
                            cohort.features(model),
                            labels,
                            cohort.groups,
                            split,
                            None,
                            {**settings, "class_samples_per_class": cap},
                            plan["seed"],
                            weighting=weighting,
                        )
                        value = calculated["scores"]["biological_boundary_margin"]
                        if value is None:
                            raise ValueError(
                                f"Unavailable {context}/{name}: {calculated['unavailable']}"
                            )
                        detail = calculated["diagnostics"]
                        hashes = {k: v["sampled_rows_sha256"] for k, v in detail["cells"].items()}
                        if cell_hashes is not None and hashes != cell_hashes:
                            raise ValueError("Weighting comparison changed sampled rows")
                        cell_hashes = hashes
                        result["scores"][name] = value
                        result["diagnostics"][name] = {
                            "cells": detail["cells"],
                            "source_noise": detail["source_noise"],
                        }
                if not np.isclose(
                    result["scores"]["cap128_group"], entry["baseline"], rtol=0, atol=1e-11
                ):
                    raise ValueError(f"Original SBBM not recovered: {context}")
                write_json(
                    path,
                    {
                        "input_signature": expected,
                        "result": result,
                        "result_sha256": digest(result),
                        "seconds": monotonic() - started,
                    },
                )
            rows.append({**context, **result["scores"]})
    LOG.info("Sampling/weighting complete: %s/%s (%d episodes)", cohort_name, model, len(rows))
    return rows


def sampling_weighting_ablation(head_run, destination, caps, workers):
    """Development-only score replay, followed by frozen three-head evaluation."""
    from experiments import compare_probe_heads as heads

    if 128 not in caps or len(set(caps)) != len(caps) or min(caps) < 2:
        raise ValueError("Distinct caps >=2 must include the original 128")
    run = read_json(head_run / "run.json")
    config = run["config"]
    seal = read_json(head_run / "evaluation/manifest.json")
    outcomes_path = head_run / "evaluation/model_outcomes.csv"
    if file_hash(outcomes_path) != seal["files"]["evaluation/model_outcomes.csv"]:
        raise ValueError("Frozen head outcomes changed")
    if file_hash(head_run / "predictions_manifest.json") != seal["prediction_manifest_sha256"]:
        raise ValueError("Frozen head prediction manifest changed")
    source = Path(config["source"])
    parent_run = read_json(source / "run.json")
    prepared = read_json(source / "prepared.json")
    parent_seal = read_json(source / "predictions_manifest.json")
    if file_hash(source / "prepared.json") != parent_seal["prepared_sha256"]:
        raise ValueError("Parent prepared manifest changed")
    selection = read_json(Path(config["selection_run"]) / "run.json")
    if selection["config"].get("balancing", {}).get("mode") != "class_centre":
        raise ValueError("This sensitivity experiment requires the balanced study")
    settings = selection["config"]["metrics"]
    inputs = {
        "head_run": str(head_run),
        "outcomes_sha256": file_hash(outcomes_path),
        "parent_prepared_sha256": file_hash(source / "prepared.json"),
        "caps": caps,
        "weighting": ["group", "patch"],
        "metric_implementation_sha256": implementation_hash(biological_boundary_scores),
        "workflow_code_sha256": file_hash(__file__),
        "target_inputs_used_for_scores": False,
    }
    signature = digest({k: v for k, v in inputs.items() if k != "workflow_code_sha256"})
    write_json(destination / "run.json", {"inputs": inputs, "identity": signature})
    with outcomes_path.open() as stream:
        outcomes = list(csv.DictReader(stream))
    keys = ("cohort", "model", "target", "validation", "seed")

    def key(row):
        return tuple(str(row[k]) for k in keys)

    plans = {
        (ep["cohort"], str(ep["plan"]["seed"]), ep["plan"]["target"], ep["plan"]["validation"]): ep[
            "plan"
        ]
        for ep in config["episodes"]
    }
    entries = defaultdict(list)
    for row in outcomes:
        if row["head"] == "linear":
            plan = plans[row["cohort"], row["seed"], row["target"], row["validation"]]
            entries[row["cohort"], row["model"]].append(
                {"plan": plan, "baseline": float(row["biological_boundary_margin"])}
            )
    rows = []
    for panel in Parallel(n_jobs=workers, return_as="generator_unordered")(
        delayed(sampling_weighting_panel)(
            source, prepared, settings, cohort, model, members, destination, signature, caps
        )
        for (cohort, model), members in sorted(entries.items())
    ):
        rows.extend(panel)
    rows.sort(key=key)
    write_csv(destination / "scores.csv", rows)
    write_json(
        destination / "scores_manifest.json",
        {
            "inputs": inputs,
            "identity": signature,
            "models": config["models"],
            "episodes": len(config["episodes"]),
            "target_inputs_used_for_scores": False,
            "files": {"scores.csv": file_hash(destination / "scores.csv")},
        },
    )
    # Only now attach frozen downstream MCC endpoints.
    lookup = {key(row): row for row in rows}
    names = {
        f"cap{cap}_{w}": f"SBBM-min, cap {cap}, equal {w} weights"
        for cap in caps
        for w in ("group", "patch")
    }
    observations = [
        {
            **{k: v for k, v in row.items() if k != "scores"},
            "target_mcc": float(row["target_mcc"]),
            "scores": {name: lookup[key(row)][name] for name in names},
        }
        for row in outcomes
    ]
    panels, by_task, summary = heads.summarize(observations, config["models"], names)
    write_csv(destination / "summary.csv", summary)
    write_csv(destination / "by_task.csv", by_task)
    write_csv(destination / "by_setting.csv", panels)
    averaged = heads.average_seed_observations(observations, names)
    stability = sampling_weighting_stability(averaged, names, config["models"])
    write_csv(destination / "stability.csv", stability)
    budgets = sampling_weighting_budgets(destination, config["models"][0])
    write_csv(destination / "sampling_budgets.csv", budgets)
    combined = {r["metric"]: r for r in summary if r["head"] == "combined"}
    lines = [
        "# SBBM-min sampling and weighting sensitivity",
        "",
        "Balanced study: eight tasks, ten FMs, five seeds, all three frozen classifiers. "
        "Nested group-balanced patch samples; weighting pairs use identical rows. "
        "Source-axis fitting, covariance rule and margin formula are unchanged. "
        "Changing weights re-estimates the direction and moments under those weights. "
        "The original 128/group score is recovered within 1e-11 for every episode/FM.",
        "",
        "Seeds are averaged before ranking FMs within centre settings. Targets, tasks and "
        "classifiers receive equal weight. No fitting of downstream classifiers.",
        "",
        "| Cap/class/partition | Weights | Target MCC rank correlation | Best selected | "
        "MCC regret | Rank agreement with original | Group/patch rank agreement at same cap |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in stability:
        stats = combined[r["metric"]]
        lines.append(
            f"| {r['cap']} | {r['weighting']} | {stats['spearman']:.3f} | "
            f"{100 * stats['top1']:.1f}% | {stats['regret']:.4f} | "
            f"{r['rank_agreement']:.3f} | {r['paired_weight_rank_agreement']:.3f} |"
        )
    lines += [
        "",
        "Rank agreement compares the ten-FM ordering with original SBBM-min in each "
        "centre setting, then averages with equal target/task weights. "
        "A patch cap is a maximum: small cells use all their available patches. "
        "Equal patch weights retain the existing group-balanced sampler; this does not "
        "reproduce RI's exact centre-cell sampling or its neighbour definition.",
        "",
    ]
    lines += [
        "## Effective sampling budgets",
        "",
        "Counts below summarize class/partition cells across episodes for one FM; "
        "all FMs use the same selected rows. 'At cap' includes cells whose available "
        "size equals the cap. TV is total-variation distance between group weights "
        "and uniform patch weights; zero means identical weights.",
        "",
        "| Cap | Partition | Median patches | At cap | Median groups | Median weight TV |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in budgets:
        lines.append(
            f"| {row['cap']} | {row['partition']} | {row['median_patches']:.1f} | "
            f"{100 * row['at_cap_fraction']:.1f}% | {row['median_groups']:.1f} | "
            f"{row['median_weight_tv']:.3f} |"
        )
    (destination / "report.md").write_text("\n".join(lines))
    write_json(
        destination / "evaluation.json",
        {
            "inputs": inputs,
            "scores_manifest_sha256": file_hash(destination / "scores_manifest.json"),
            "files": {
                p.name: file_hash(p)
                for p in destination.iterdir()
                if p.name
                in {
                    "summary.csv",
                    "by_task.csv",
                    "by_setting.csv",
                    "stability.csv",
                    "sampling_budgets.csv",
                    "report.md",
                }
            },
            "parent_identity": parent_run["identity"],
        },
    )
    return destination


def sampling_weighting_stability(averaged, names, models):
    """Paired rank stability after seed averaging, with equal task/target weights."""
    panels = defaultdict(dict)
    for row in averaged:
        if row["head"] == "linear":
            panels[row["cohort"], row["target"], row["validation"]][row["model"]] = row["scores"]
    records = []
    for name in names:
        values = defaultdict(list)
        for (cohort, target, _), panel in panels.items():
            original = np.array([panel[m]["cap128_group"] for m in models])
            current = np.array([panel[m][name] for m in models])
            same_cap_group = np.array([panel[m][name.rsplit("_", 1)[0] + "_group"] for m in models])
            rho = spearmanr(original, current).statistic
            paired_rho = spearmanr(same_cap_group, current).statistic
            values[cohort, target].append(
                (float(rho), float(np.mean(np.abs(current - original))), float(paired_rho))
            )
        tasks = defaultdict(list)
        for (cohort, _), entries in values.items():
            tasks[cohort].append(np.mean(entries, axis=0))
        average = np.mean([np.mean(v, axis=0) for v in tasks.values()], axis=0)
        cap, weighting = name.split("_")
        records.append(
            {
                "metric": name,
                "cap": int(cap[3:]),
                "weighting": weighting,
                "rank_agreement": float(average[0]),
                "score_absolute_change": float(average[1]),
                "paired_weight_rank_agreement": float(average[2]),
            }
        )
    return records


def sampling_weighting_budgets(destination, model):
    """Describe actual cell sizes and whether the alternative weights differ."""
    cells = defaultdict(list)
    for path in sorted((destination / "checkpoints").glob(f"*/{model}/*.json")):
        diagnostics = read_json(path)["result"]["diagnostics"]
        for name, detail in diagnostics.items():
            cap, weighting = name.split("_")
            if weighting != "group":
                continue
            for label, cell in detail["cells"].items():
                cells[int(cap[3:]), label.split("/")[0]].append(cell)
    rows = []
    for (cap, partition), values in sorted(cells.items()):
        rows.append(
            {
                "cap": cap,
                "partition": partition,
                "cells": len(values),
                "minimum_patches": min(v["patches"] for v in values),
                "median_patches": float(np.median([v["patches"] for v in values])),
                "maximum_patches": max(v["patches"] for v in values),
                "at_cap_fraction": float(np.mean([v["patches"] == cap for v in values])),
                "median_groups": float(np.median([v["groups"] for v in values])),
                "median_weight_tv": float(np.median([v["weight_tv_from_uniform"] for v in values])),
                "p95_weight_tv": float(
                    np.quantile([v["weight_tv_from_uniform"] for v in values], 0.95)
                ),
            }
        )
    return rows


def verified_json(path, checksum):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Sealed input changed: {path}")
    import json

    return json.loads(raw)


def replay_panel(source, prepared, settings, cohort_name, model, entries, cache):
    """One memory-mapped model/task; verify inputs once and resume exact replays."""
    cohort = None
    verified = set()
    results = {}

    def check(path):
        relative = str(path.relative_to(source))
        if relative not in verified:
            if file_hash(path) != prepared["files"][relative]:
                raise ValueError(f"Prepared input changed: {path}")
            verified.add(relative)

    with threadpool_limits(limits=1):
        for relative, entry in entries:
            binding = entry["binding"]
            signature = digest(
                {
                    "binding": binding,
                    "settings": settings,
                    "prepared": digest(prepared),
                    "metrics_code": file_hash(Path(__file__).with_name("metrics.py")),
                }
            )
            destination = cache / relative
            if destination.exists():
                saved = read_json(destination)
                if saved["input_signature"] != signature or saved["sha256"] != digest(
                    saved["diagnostics"]
                ):
                    raise ValueError(f"Invalid replay cache: {destination}")
                detail = saved["diagnostics"]
            else:
                if cohort is None:
                    cohort = Cohort(source, cohort_name, prepared)
                    check(cohort.folder / "rows.csv")
                    check(cohort.folder / f"{model}.npy")
                plan = binding["plan"]
                if plan not in cohort.spec["plans"]:
                    raise ValueError("Replay plan differs from frozen prepared plan")
                check(cohort.folder / "splits" / f"{plan['key']}.npz")
                split = cohort.split(plan)
                allowed = np.concatenate(
                    [split[key] for key in ("train", "reference", "validation_geometry")]
                )
                for centre in np.unique(cohort.centres[allowed]):
                    check(cohort.folder / cohort.spec["labels"][centre])
                labels = cohort.label_values(allowed, forbidden_centres=(plan["target"],))
                calculated = biological_boundary_scores(
                    cohort.features(model),
                    labels,
                    cohort.groups,
                    split,
                    None,
                    settings,
                    plan["seed"],
                )
                actual = calculated["scores"]["biological_boundary_margin"]
                original = entry["result"]["scores"]["biological_boundary_margin"]
                if actual is None or not np.isclose(actual, original, rtol=0, atol=1e-11):
                    raise ValueError(f"Replayed SBBM differs from sealed score: {relative}")
                detail = calculated["diagnostics"]
                write_json(
                    destination,
                    {
                        "input_signature": signature,
                        "diagnostics": detail,
                        "sha256": digest(detail),
                    },
                )
            results[relative] = detail
    LOG.info("Replayed %s/%s: %d fixed geometries", cohort_name, model, len(results))
    return results


def derive_scores(run, destination, recompute_missing, workers):
    seal_path = run / "scores_manifest.json"
    seal = read_json(seal_path)
    run_meta = read_json(run / "run.json")
    if not seal.get("complete") or seal.get("target_labels_used_for_selection") is not False:
        raise ValueError("Need a complete, outcome-blind sealed score run")
    config = run_meta["config"]
    entries, details, missing = {}, {}, defaultdict(list)
    expected = {
        (episode["cohort"], episode["plan"]["key"], model)
        for episode in seal["episodes"]
        for model in seal["models"]
    }
    actual = set()
    for relative, checksum in seal["files"].items():
        entry = verified_json(run / relative, checksum)
        binding = entry["binding"]
        key = (binding["cohort"], binding["plan"]["key"], binding["model"])
        if key in actual or binding["identity"] != seal["identity"]:
            raise ValueError("Duplicate or mismatched sealed score binding")
        actual.add(key)
        entries[relative] = entry
        detail = entry["result"]["diagnostics"].get("biological_boundary")
        if detail and detail.get("class_pairs"):
            details[relative] = detail
        else:
            missing[binding["cohort"], binding["model"]].append((relative, entry))
    if actual != expected:
        raise ValueError("Incomplete frozen model/episode panel")
    inputs = {"run": str(run), "scores_manifest_sha256": file_hash(seal_path)}
    if missing:
        if not recompute_missing:
            raise ValueError("Missing SBBM diagnostics; use --recompute-missing for exact replay")
        source = Path(config["input_run"])
        prepared_path = source / "prepared.json"
        if file_hash(prepared_path) != run_meta["binding"]["parent_prepared_sha256"]:
            raise ValueError("Original prepared manifest changed")
        prepared = read_json(prepared_path)
        inputs["parent_prepared_sha256"] = file_hash(prepared_path)
        LOG.info(
            "Replaying %d missing geometries on CPU; no classifiers are fitted",
            sum(len(v) for v in missing.values()),
        )
        for panel in Parallel(n_jobs=workers, return_as="generator_unordered")(
            delayed(replay_panel)(
                source,
                prepared,
                config["metrics"],
                cohort,
                model,
                members,
                destination / "replayed_geometry",
            )
            for (cohort, model), members in sorted(missing.items())
        ):
            details.update(panel)
    rows = []
    for relative, entry in sorted(entries.items()):
        result = biological_boundary_aggregation_ablation(details[relative])
        base = entry["result"]["scores"]["biological_boundary_margin"]
        if not np.isclose(result["scores"]["shared_min"], base, rtol=0, atol=1e-11):
            raise ValueError(f"Ablation does not recover original SBBM: {relative}")
        binding = entry["binding"]
        plan = binding["plan"]
        rows.append(
            {
                "cohort": binding["cohort"],
                "model": binding["model"],
                **{key: plan[key] for key in ("target", "validation", "seed")},
                **result["scores"],
                "cross_limited_pair_fraction": result["cross_limited_pair_fraction"],
                "cross_domain_penalty": result["cross_domain_penalty"],
            }
        )
    write_csv(destination / "scores.csv", rows)
    # Seal development-only derived scores BEFORE reading saved target outcomes.
    write_json(
        destination / "scores_manifest.json",
        {
            "inputs": inputs,
            "files": {"scores.csv": file_hash(destination / "scores.csv")},
            "methods": DEFINITIONS,
            "primary_contrast": "shared_min minus within_min",
            "models": seal["models"],
            "episodes": len(seal["episodes"]),
            "target_inputs_used_for_scores": False,
            "replayed_geometries": sum(len(v) for v in missing.values()),
            "aggregation_code_sha256": file_hash(Path(__file__).with_name("metrics.py")),
            "workflow_code_sha256": file_hash(__file__),
        },
    )
    return rows, seal["models"], config


def evaluate_scores(run, destination, rows, models, config):
    evaluation = run / "evaluation"
    seal = read_json(evaluation / "evaluation_manifest.json")
    path = evaluation / "model_outcomes.csv"
    if file_hash(path) != seal["files"][path.name]:
        raise ValueError("Frozen target outcomes changed")
    keys = ("cohort", "target", "validation", "seed", "model")

    def key(row):
        return tuple(str(row[name]) for name in keys)

    with path.open() as handle:
        outcomes = list(csv.DictReader(handle))
    truth = {key(row): float(row["target_mcc"]) for row in outcomes}
    if len(truth) != len(outcomes) or set(truth) != {key(row) for row in rows}:
        raise ValueError("Frozen score and outcome panels differ")
    by_panel = defaultdict(list)
    for row in rows:
        by_panel[key(row)[:3] + (row["model"],)].append(row)
    model_rows = []
    expected_seeds = set(config["seeds"])
    for panel, members in sorted(by_panel.items()):
        if len(members) != len(expected_seeds) or {m["seed"] for m in members} != expected_seeds:
            raise ValueError("Cannot average an incomplete seed panel")
        model_rows.append(
            {
                **dict(zip(("cohort", "target", "validation", "model"), panel, strict=True)),
                "target_mcc": float(np.mean([truth[key(row)] for row in members])),
                "scores": {
                    method: float(np.mean([row[method] for row in members])) for method in METHODS
                },
            }
        )
    comparisons, rankings = summarize(
        model_rows, METHODS, models, config["evaluation"]["tie_tolerance"]
    )
    cohorts = sorted({row["cohort"] for row in comparisons})
    summary, per_task = [], []
    for method in METHODS:
        settings = [row for row in comparisons if row["metric"] == method]
        task_stats = []
        for cohort in cohorts:
            task = aggregate_settings([r for r in settings if r["cohort"] == cohort])
            task_stats.append(task)
            per_task.append({"cohort": cohort, "method": method, **task})
        summary.append(
            {
                "method": method,
                "description": DEFINITIONS[method],
                **{
                    stat: float(np.mean([task[stat] for task in task_stats]))
                    for stat in task_stats[0]
                },
            }
        )
    # Exact original recovery is also checked at the final evaluation level.
    baseline_summary = verified_json(evaluation / "summary.json", seal["files"]["summary.json"])
    baseline = next(
        r for r in baseline_summary["metrics"] if r["metric"] == "biological_boundary_margin"
    )
    recovered = next(r for r in summary if r["method"] == "shared_min")
    for stat in ("spearman", "top1", "regret", "selected_mcc"):
        if not np.isclose(recovered[stat], baseline[stat], rtol=0, atol=1e-11):
            raise ValueError(f"Original evaluation not reproduced: {stat}")
    primary = paired_regret_interval(
        [r for r in comparisons if r["metric"] == "shared_min"],
        [r for r in comparisons if r["metric"] == "within_min"],
        cohorts,
        config["evaluation"]["bootstrap_repetitions"],
        config["evaluation"]["bootstrap_seed"],
    )
    write_csv(destination / "summary.csv", summary)
    write_csv(destination / "by_task.csv", per_task)
    write_csv(destination / "by_setting.csv", comparisons)
    write_csv(destination / "rankings.csv", rankings)
    write_json(
        destination / "evaluation.json",
        {
            "summary": summary,
            "primary_contrast": primary,
            "outcomes_sha256": file_hash(path),
            "scores_manifest_sha256": file_hash(destination / "scores_manifest.json"),
            "interpretation": (
                "Exploratory frozen-benchmark ablation; no new independent validation."
            ),
            "uncertainty": (
                "Paired target-centre cluster bootstrap within each task, equal task weights; "
                "conditional on frozen scores/outcomes, not independent patient/study uncertainty."
            ),
        },
    )
    return summary, primary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", metavar="LABEL=PATH")
    parser.add_argument("--output")
    parser.add_argument("--recompute-missing", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sampling-weighting-head-run", type=Path)
    parser.add_argument("--caps", type=int, nargs="+", default=[64, 128, 256])
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.sampling_weighting_head_run:
        if args.run:
            parser.error("Choose sampling/weighting or aggregation ablation")
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        output = Path(
            args.output or "outputs/model_selection_ablation/sampling_weighting_balanced"
        ).resolve()
        with stage_lock(output, "sampling-weighting-ablation"), threadpool_limits(limits=1):
            result = sampling_weighting_ablation(
                args.sampling_weighting_head_run.resolve(), output, args.caps, args.workers
            )
        print(result / "report.md")
        return 0
    if not args.run:
        parser.error("--run or --sampling-weighting-head-run is required")
    runs = [item.split("=", 1) for item in args.run]
    if any(len(item) != 2 or not item[0].isidentifier() for item in runs):
        parser.error("each --run must be LABEL=PATH with an identifier label")
    if len({item[0] for item in runs}) != len(runs):
        parser.error("run labels must be unique")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    output = Path(args.output or "outputs/model_selection_ablation/shared_boundary").resolve()
    combined = []
    report = [
        "# Controlled SBBM aggregation ablation",
        "",
        "All controls share the exact source axis, covariance regularization, sampled patches, "
        "case weights, spread floor, bounded margin transform and equal class-pair averaging. "
        "Only domain-comparison aggregation changes. Validation-only still uses the source axis.",
        "",
        "Primary comparison: shared minimum versus within-domain minimum. "
        "Supporting controls: source-only, validation-only and within-domain mean.",
        "",
        "Scores are averaged over the five seeds before ranking FMs. Validation rotations "
        "are averaged within target centres, then target centres within tasks, then tasks equally. "
        "Target MCC is used only for evaluation of the sealed derived scores.",
        "",
        "This is exploratory evidence on already inspected outcomes. Bootstrap intervals are "
        "conditional on these frozen tasks and FMs, not evidence from independent cohorts.",
        "",
    ]
    with stage_lock(output, "aggregation-ablation"):
        for label, location in runs:
            run = Path(location).resolve()
            destination = output / label
            LOG.info("Deriving fixed-geometry controls: %s", label)
            rows, models, config = derive_scores(
                run, destination, args.recompute_missing, args.workers
            )
            summary, primary = evaluate_scores(run, destination, rows, models, config)
            combined.extend({"design": label, **row} for row in summary)
            report.extend(
                [
                    f"## {label}",
                    "",
                    f"{len(rows)} model/episode scores, {len(models)} FMs.",
                    "",
                    "| Aggregation | Rank correlation | Best model selected | MCC regret |",
                    "|---|---:|---:|---:|",
                    *[
                        f"| {r['method']} | {r['spearman']:.3f} | {100 * r['top1']:.1f}% | "
                        f"{r['regret']:.4f} |"
                        for r in summary
                    ],
                    "",
                    "Shared minus within-min regret (negative favours shared): "
                    f"{primary['paired_regret_difference']:.4f}, 95% paired target-centre "
                    f"bootstrap interval [{primary['difference_ci_low']:.4f}, "
                    f"{primary['difference_ci_high']:.4f}].",
                    "",
                ]
            )
            LOG.info("Finished %s: %s", label, primary)
        write_csv(output / "summary.csv", combined)
        (output / "report.md").write_text("\n".join(report) + "\n")
    print(output / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
