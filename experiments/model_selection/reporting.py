"""One report of all selection metrics, overall and by dataset; no fitting or labels."""

import csv
import re
from collections import defaultdict
from pathlib import Path

from experiments.metric_prediction.artifacts import file_hash, read_json, write_json

from .metrics import display_metadata, requirements

# These sealed historical scores are algebraically identical to validation MCC.
# Keep their cached values intact, but show the criterion only once in reports.
REPORT_ALIASES = {
    "validation_mcc_minus_target_mmd_w0",
    "validation_mcc_minus_extra_mmd_w0",
}


def split_rows(rows, target_available):
    return [r for r in rows if target_available or "target" not in requirements(r["metric"])]


def number(value, precision=3, multiplier=1):
    return "N/A" if value in (None, "") else f"{float(value) * multiplier:.{precision}f}"


def percent(value):
    return "N/A" if value in (None, "") else number(value, 1, 100) + "%"


def write_clean_csv(path, rows, include_dataset=False):
    """Keep A and B contiguous, with only the columns used to compare metrics."""
    fields = [
        "Setting",
        "Metric",
        "Rank correlation",
        "Best model selected (%)",
        "Brief explanation",
    ]
    if include_dataset:
        fields.insert(1, "Dataset")
    ordered = sorted(
        rows,
        key=lambda r: (
            r["setting"],
            r["dataset"],
            -float(r["spearman"]) if r["spearman"] else float("inf"),
            r["metric"],
        ),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        previous_setting = None
        for row in ordered:
            if previous_setting and previous_setting != row["setting"]:
                writer.writerow({})
            previous_setting = row["setting"]
            explanation = re.split(r"(?<=[.!?])\s+(?=[A-Z])", row["description"])[0]
            if float(row["coverage"]) < 1:
                explanation += f" Coverage: {row['available_settings']}/{row['settings']} settings."
            item = {
                "Setting": row["setting"],
                "Metric": row["name"],
                "Rank correlation": number(row["spearman"]),
                "Best model selected (%)": number(row["top1"], 1, 100),
                "Brief explanation": explanation,
            }
            if include_dataset:
                item["Dataset"] = row["dataset"]
            writer.writerow(item)
    temporary.replace(path)


def report(run, destination=None):
    run = Path(run).resolve()
    destination = Path(destination).resolve() if destination else run / "evaluation"
    seal = read_json(run / "scores_manifest.json")
    if not seal.get("complete") or seal.get("target_labels_used_for_selection") is not False:
        raise ValueError("A complete label-isolated score seal is required")
    for relative, checksum in seal["files"].items():
        if file_hash(run / relative) != checksum:
            raise ValueError(f"Frozen score changed: {relative}")
    inputs = {
        filename: file_hash(run / "evaluation" / filename)
        for filename in ("metric_comparison.csv", "selection_by_cohort.csv")
    }
    marker = destination / "report_manifest.json"
    manifest_input = {
        "scores_sha256": file_hash(run / "scores_manifest.json"),
        "evaluation_inputs": inputs,
        "report_code_sha256": file_hash(__file__),
        "metadata_code_sha256": file_hash(Path(__file__).with_name("metrics.py")),
    }
    if marker.exists():
        previous = read_json(marker)
        if previous.get("inputs") == manifest_input and all(
            (destination / name).exists() and file_hash(destination / name) == checksum
            for name, checksum in previous["files"].items()
        ):
            return destination / "report.md"
    settings = read_json(run / "run.json")["config"]["metrics"]
    summary = read_json(run / "evaluation/summary.json")
    raw = []
    for filename in inputs:
        with (run / "evaluation" / filename).open() as handle:
            raw.extend(csv.DictReader(handle))
    expected = set(seal["metrics"]) | {"random"}
    if {r["metric"] for r in raw if "cohort" not in r} != expected:
        raise ValueError("Evaluation panel does not match the sealed score panel")
    rows = []
    for r in raw:
        metric = r["metric"]
        if metric in REPORT_ALIASES:
            continue
        entry = seal["metrics"].get(metric, {})
        label, description = display_metadata(metric, entry, settings)
        data = requirements(metric)
        rows.append(
            {
                "dataset": r.get("cohort", "Overall"),
                "setting": "B" if "target" in data else "A",
                "metric": metric,
                "name": label,
                "description": description,
                "spearman": r["spearman"],
                "top1": r["top1"],
                "regret": r["regret"],
                "coverage": r["coverage"],
                "score_inputs": ", ".join(sorted(data)),
                "available_settings": r.get("available_settings", r.get("paired_settings")),
                "settings": r.get("settings", summary["settings"]),
                "target_labels_used": False,
            }
        )
    rows.sort(
        key=lambda r: (
            r["dataset"] != "Overall",
            r["dataset"],
            r["setting"],
            -float(r["spearman"]) if r["spearman"] else float("inf"),
            r["metric"],
        )
    )
    write_clean_csv(destination / "report.csv", [r for r in rows if r["dataset"] == "Overall"])
    write_clean_csv(
        destination / "report_by_dataset.csv",
        [r for r in rows if r["dataset"] != "Overall"],
        include_dataset=True,
    )
    reported = expected - REPORT_ALIASES
    eligible_a = sum("target" not in requirements(m) for m in reported)
    lines = [
        "# Model-selection results",
        "",
        f"Run: `{run.name}`. **{len(reported)} selectors**, {eligible_a} in A and "
        f"{len(reported) - eligible_a} additional in B.",
        "",
        "**A:** target unavailable; labeled source and validation allowed. "
        "**B:** additional selectors using unlabeled target embeddings/predictions. "
        "All A selectors remain eligible in B. Target labels never enter selection.",
        "",
        "Zero-weight MMD aliases of validation MCC are omitted; sealed scores and "
        "raw evaluation tables retain them for provenance.",
        "",
        "Rank correlation (Spearman ρ) and best-model selection refer to actual target MCC. "
        "Seeds are averaged within each model/setting, then target centres and datasets "
        "receive equal weight. Dataset sections average their target centres.",
        "",
        "S-cal: source-reference temperature. V-cal: temperature fitted on validation "
        "geometry, separate from validation outcome scoring. Raw: temperature 1. "
        "Sref: held-out source reference. MMD denotes biased MMD squared. "
        "PCA fits source training only on L2 embeddings. LEEP uses V geometry; other "
        "validation prediction summaries use V outcome. ATC/COT references appear in labels.",
        "",
        "Coverage is the fraction of complete model-comparison settings. Partial-coverage "
        "aggregates are not directly comparable to full-coverage results. N/A means "
        "unavailable; zero remains zero. Results are exploratory.",
        "",
    ]
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    for dataset in datasets:
        lines += [f"## {dataset}", ""]
        for setting, title in [("A", "Target unavailable"), ("B", "Unlabeled target available")]:
            lines += [
                f"### {setting}: {title}",
                "",
                (
                    "| Metric | Rank correlation | Best model selected | "
                    "MCC regret | Coverage | Calculation |"
                ),
                "|---|---:|---:|---:|---:|---|",
            ]
            for r in rows:
                if r["dataset"] != dataset or r["setting"] != setting:
                    continue
                lines.append(
                    f"| {r['name']} | {number(r['spearman'])} | "
                    f"{percent(r['top1'])} | {number(r['regret'], 5)} | "
                    f"{percent(r['coverage'])} | "
                    f"{r['description'].replace('|', '/')} |"
                )
            lines.append("")
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "report.md").write_text("\n".join(lines))
    write_json(
        marker,
        {
            "inputs": manifest_input,
            "files": {
                name: file_hash(destination / name)
                for name in ("report.md", "report.csv", "report_by_dataset.csv")
            },
            "scores_recomputed": False,
            "target_labels_accessed": False,
        },
    )
    return destination / "report.md"


def compare_runs(reference, balanced):
    """Compare completed studies without decoding labels or fitting any models."""
    reference, balanced = Path(reference).resolve(), Path(balanced).resolve()

    def load(run):
        seal = read_json(run / "scores_manifest.json")
        evaluation = read_json(run / "evaluation/evaluation_manifest.json")
        if (
            not seal.get("complete")
            or seal.get("target_labels_used_for_selection") is not False
            or evaluation["inputs"]["scores_sha256"] != file_hash(run / "scores_manifest.json")
        ):
            raise ValueError("Comparison requires completed, label-isolated evaluations")
        for name, checksum in evaluation["files"].items():
            if file_hash(run / "evaluation" / name) != checksum:
                raise ValueError(f"Evaluation changed: {run / name}")

        def table(name):
            with (run / "evaluation" / name).open() as handle:
                return list(csv.DictReader(handle))

        return (
            read_json(run / "run.json")["config"],
            seal,
            table("metric_comparison.csv"),
            table("selection_by_cohort.csv"),
            table("model_outcomes.csv"),
        )

    original, companion = load(reference), load(balanced)
    for name in ("models", "cohorts", "seeds"):
        if set(original[0][name]) != set(companion[0][name]):
            raise ValueError(f"Comparison panels differ: {name}")
    for name in ("probe", "geometry"):
        if original[0].get(name) != companion[0].get(name):
            raise ValueError(f"Comparison numerical settings differ: {name}")
    parents = [
        read_json(Path(study[0]["input_run"]) / "prepared.json") for study in (original, companion)
    ]
    for task in companion[0]["cohorts"]:
        for artifact in ("rows.csv", *(m + ".npy" for m in companion[0]["models"])):
            relative = f"prepared/{task}/{artifact}"
            if parents[0]["files"][relative] != parents[1]["files"][relative]:
                raise ValueError(f"Comparison embeddings or row identities differ: {relative}")
    if original[0]["metrics"] != companion[0]["metrics"] or original[1].get(
        "metric_signatures"
    ) != companion[1].get("metric_signatures"):
        raise ValueError("Comparison must use the same metric formulas and settings")

    def key(row):
        return tuple(row[k] for k in ("cohort", "target", "validation", "seed", "model"))

    if {key(r) for r in original[4]} != {key(r) for r in companion[4]}:
        raise ValueError("Comparison episodes differ")
    destination = balanced / "evaluation"
    comparison = []
    for index in (2, 3):
        left = {(r.get("cohort", "Overall"), r["metric"]): r for r in original[index]}
        right = {(r.get("cohort", "Overall"), r["metric"]): r for r in companion[index]}
        if left.keys() != right.keys():
            raise ValueError("Comparison metric panels differ")
        for (dataset, metric), a in left.items():
            if metric in REPORT_ALIASES:
                continue
            b = right[dataset, metric]
            label, _ = display_metadata(
                metric, companion[1]["metrics"].get(metric, {}), companion[0]["metrics"]
            )
            comparison.append(
                {
                    "Setting": "B" if "target" in requirements(metric) else "A",
                    "Dataset": dataset,
                    "Metric": label,
                    "Original rank correlation": number(a["spearman"]),
                    "Balanced rank correlation": number(b["spearman"]),
                    "Original best model selected (%)": number(a["top1"], 1, 100),
                    "Balanced best model selected (%)": number(b["top1"], 1, 100),
                    "Original coverage (%)": number(a["coverage"], 1, 100),
                    "Balanced coverage (%)": number(b["coverage"], 1, 100),
                }
            )
    comparison.sort(key=lambda r: (r["Setting"], r["Dataset"], r["Metric"]))
    for filename, overall in (("comparison.csv", True), ("comparison_by_dataset.csv", False)):
        rows = [r for r in comparison if (r["Dataset"] == "Overall") == overall]
        with (destination / filename).open("w", newline="") as handle:
            fields = [k for k in rows[0] if k != "Dataset" or not overall]
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        "# Original versus balanced benchmark",
        "",
        f"Original: `{reference.name}`. Balanced: `{balanced.name}`.",
        "",
        "Same FMs, tasks, seeds, centre rotations and metric settings. Balancing also "
        "changes sample sizes, class priors and some patient assignments; differences "
        "cannot be attributed solely to centre weighting. Equal patch counts do not "
        "guarantee equal patient counts or matched clinical characteristics.",
        "",
        "## Mean target MCC",
        "",
        "| Model | Original | Balanced |",
        "|---|---:|---:|",
    ]
    for model in companion[0]["models"]:
        values = []
        for study in (original, companion):
            targets = defaultdict(list)
            for row in study[4]:
                if row["model"] == model:
                    targets[row["cohort"], row["target"]].append(float(row["target_mcc"]))
            cohorts = defaultdict(list)
            for (cohort, _), outcomes in targets.items():
                cohorts[cohort].append(sum(outcomes) / len(outcomes))
            values.append(sum(sum(v) / len(v) for v in cohorts.values()) / len(cohorts))
        lines.append(f"| {model} | {number(values[0])} | {number(values[1])} |")
    for setting in ("A", "B"):
        lines += [
            "",
            f"## {setting}: metric selection comparison",
            "",
            "| Metric | Original ρ | Balanced ρ | Original best (%) | Balanced best (%) |",
            "|---|---:|---:|---:|---:|",
        ]
        for row in comparison:
            if row["Setting"] == setting and row["Dataset"] == "Overall":
                lines.append(
                    "| "
                    + " | ".join(
                        str(row[k])
                        for k in (
                            "Metric",
                            "Original rank correlation",
                            "Balanced rank correlation",
                            "Original best model selected (%)",
                            "Balanced best model selected (%)",
                        )
                    )
                    + " |"
                )
    lines += ["", "Partial-coverage metrics require caution; coverage appears in the CSVs."]
    path = destination / "comparison.md"
    path.write_text("\n".join(lines) + "\n")
    return path
