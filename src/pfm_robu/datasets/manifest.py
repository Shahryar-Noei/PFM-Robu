"""Normalize the existing slide CSVs without silently dropping missing images."""

import csv
import re
from collections import Counter
from pathlib import Path

CAMELYON_STAGES = {"negative": 0, "itc": 1, "micro": 2, "macro": 3}
CAMELYON_CENTRES = {"0": "CWZ", "1": "RST", "2": "UMCU", "3": "RUMC", "4": "LPON"}


def camelyon_labels(source: Path):
    """Use official slide stages, excluding patient pN-stage rows."""
    with source.open() as stream:
        original = list(csv.DictReader(stream))
    rows, seen = [], set()
    for row in original:
        filename = row["patient"]
        if filename.endswith(".zip"):
            continue
        match = re.fullmatch(r"patient_(\d{3})_node_([0-4])\.tif", filename)
        if not match or row["stage"] not in CAMELYON_STAGES:
            raise ValueError(f"Unexpected CAMELYON17 slide label: {row}")
        if filename in seen:
            raise ValueError(f"Duplicate CAMELYON17 slide label: {filename}")
        seen.add(filename)
        centre = row["center"]
        if centre not in CAMELYON_CENTRES or int(match[1]) // 20 != int(centre):
            raise ValueError(f"Invalid labelled-slide centre: {row}")
        label = CAMELYON_STAGES[row["stage"]]
        rows.append(
            {
                "filename": filename,
                "patient": str(int(match[1])),
                "binary_label": str(int(label > 0)),
                "original_label": str(label),
                "stage": row["stage"],
                "center": centre,
                "center_name": CAMELYON_CENTRES[centre],
            }
        )
    if not rows:
        raise ValueError("No CAMELYON17 slide labels found")
    return sorted(rows, key=lambda row: row["filename"])


def camelyon_balanced_selection(labels, sizes, anchor_file: Path):
    """Extend the original 200 to 250 with minimum additional bytes.

    The original 200 already cover all 100 labelled patients, so their maximum
    patient coverage is preserved by keeping them and choosing the cheapest five
    unused slides in each centre/binary-class cell.
    """
    lookup = {row["filename"]: row for row in labels}
    with anchor_file.open() as stream:
        anchor_rows = list(csv.DictReader(stream))
    anchors = {row["filename"] for row in anchor_rows}
    if len(anchor_rows) != 200 or len(anchors) != 200 or not anchors <= lookup.keys():
        raise ValueError("Need the original 200 distinct labelled anchor slides")
    anchor_labels = [lookup[name] for name in sorted(anchors)]
    counts = Counter((row["center"], row["binary_label"]) for row in anchor_labels)
    cells = {(centre, label) for centre in CAMELYON_CENTRES for label in ("0", "1")}
    if set(counts) != cells or set(counts.values()) != {20}:
        raise ValueError("The original 200 must have 20 slides in every centre/class cell")
    if {row["patient"] for row in anchor_labels} != {row["patient"] for row in labels}:
        raise ValueError("The original 200 must already cover all labelled patients")
    selected = set(anchors)
    for centre, label in sorted(cells):
        available = [
            row
            for row in labels
            if row["filename"] not in anchors
            and (row["center"], row["binary_label"]) == (centre, label)
        ]
        available.sort(key=lambda row: (sizes[row["filename"]], row["filename"]))
        if len(available) < 5:
            raise ValueError(f"Not enough unused labelled slides in centre/class {(centre, label)}")
        selected.update(row["filename"] for row in available[:5])
    return [lookup[name] for name in sorted(selected)]


def camelyon_selected_labels(base: Path):
    """Read only the current 250-slide balanced cohort, keeping missing images."""
    labels = camelyon_labels(base / "stages.csv")
    selection = base / "selected_slides_250.csv"
    if not selection.exists():
        raise FileNotFoundError(
            "Balanced CAMELYON17 selection is missing; run "
            "bash scripts/download_camelyon17.sh --prepare-only first"
        )
    with selection.open() as stream:
        selected = [row["filename"] for row in csv.DictReader(stream)]
    lookup = {row["filename"]: row for row in labels}
    if len(selected) != 250 or len(set(selected)) != 250 or not set(selected) <= lookup.keys():
        raise ValueError("Need 250 distinct, officially labelled CAMELYON17 slides")
    rows = [lookup[name] for name in sorted(selected)]
    counts = Counter((row["center"], row["binary_label"]) for row in rows)
    cells = {(centre, label) for centre in CAMELYON_CENTRES for label in ("0", "1")}
    if set(counts) != cells or set(counts.values()) != {25}:
        raise ValueError("CAMELYON17 selection must have 25 slides per centre/class cell")
    anchor_file = base / "selected_slides_200.csv"
    if anchor_file.exists():
        with anchor_file.open() as stream:
            anchors = {row["filename"] for row in csv.DictReader(stream)}
        if not anchors <= set(selected):
            raise ValueError("The 250-slide selection dropped original anchor slides")
    return rows


def build_manifest(root: Path, dataset: str, output: Path, data_dir: Path | None = None):
    if dataset == "camelyon17":
        base = data_dir or root / "Data/CAMELYON17"
        source = base / "stages.csv"
        if not source.exists():
            raise FileNotFoundError(
                "Official CAMELYON17 stages.csv is missing; run "
                "bash scripts/download_camelyon17.sh --prepare-only first"
            )
    elif dataset in {"pcabiop", "pcabiop-isup", "par"}:
        base = data_dir or root / "Data/PCaBiop"
        source = base / f"{dataset}.csv"
    else:
        raise ValueError(f"Unknown slide dataset {dataset}")
    if dataset == "camelyon17":
        original = camelyon_selected_labels(base)
    else:
        with source.open() as f:
            original = list(csv.DictReader(f))
    rows = []
    for row in original:
        cam = dataset == "camelyon17"
        path = base / (f"images/{row['filename']}" if cam else row["image"])
        rows.append(
            {
                "sample_id": Path(row["filename"]).stem if cam else row["sample_id"],
                "path": str(path.relative_to(root)) if path.is_relative_to(root) else str(path),
                "dataset": dataset,
                "patient_id": row.get("patient", ""),
                "label": row["binary_label"] if cam else row["label"],
                "original_label": row.get("original_label", row.get("label", "")),
                "center": row["center"],
                "center_name": row.get("center_name", ""),
                "mpp_x": "",
                "mpp_y": "",
                "exists": path.is_file(),
            }
        )
        if cam:
            rows[-1]["stage"] = row["stage"]
    if not rows:
        raise ValueError(f"No slide rows in {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".partial")
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    return {
        "manifest": str(output),
        "rows": len(rows),
        "present": sum(row["exists"] for row in rows),
    }
