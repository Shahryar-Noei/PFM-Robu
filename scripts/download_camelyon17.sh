#!/usr/bin/env bash
# Extend the original 200 to 250 balanced labelled CAMELYON17 slides.
# Usage: bash scripts/download_camelyon17.sh [--dry-run | --prepare-only] [--workers 3]
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$repo_root/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    python_bin=python3
fi
exec "$python_bin" - "$repo_root" "$@" <<'PY'
import argparse
import concurrent.futures
import csv
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "src"))
from pfm_robu.datasets.manifest import build_manifest, camelyon_balanced_selection, camelyon_labels

parser = argparse.ArgumentParser(description="Download 50 additional slides for a balanced 250-slide CAMELYON17 cohort.")
parser.add_argument("--dest", type=Path, default=repo / "Data/CAMELYON17")
parser.add_argument("--manifest", type=Path, default=repo / "manifests/camelyon17.csv")
parser.add_argument("--workers", type=int, default=3)
parser.add_argument("--anchors", type=Path, default=repo / "Data/CAMELYON17/selected_slides_200.csv",
                    help="Original 200-slide selection, preserved without replacement")
modes = parser.add_mutually_exclusive_group()
modes.add_argument("--dry-run", action="store_true", help="Read metadata and report sizes; write no files")
modes.add_argument("--prepare-only", action="store_true", help="Refresh metadata and manifest; download no slides")
parser.add_argument("--verify-existing", action="store_true", help="Also MD5-check existing complete-size slides")
args = parser.parse_args(sys.argv[2:])
if args.workers < 1:
    parser.error("--workers must be positive")
if not shutil.which("curl"):
    parser.error("curl is required")
dest = args.dest.expanduser().resolve()
base = "https://camelyon-dataset.s3.us-west-2.amazonaws.com"
prefix = "CAMELYON17/"
ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def fetch(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 10))


checksum_bytes = fetch(base + "/" + prefix + "checksums.md5")
checksums = {}
for line in checksum_bytes.decode().splitlines():
    checksum, name = line.split(maxsplit=1)
    checksums[name.lstrip("*")] = checksum
stages_bytes = fetch(base + "/" + prefix + "stages.csv")
if hashlib.md5(stages_bytes).hexdigest() != checksums["stages.csv"]:
    raise ValueError("Official stages.csv checksum mismatch")
label_rows = [r for r in csv.DictReader(io.StringIO(stages_bytes.decode())) if r["patient"].endswith(".tif")]
names = {row["patient"] for row in label_rows}
patients = {name.split("_node_")[0] for name in names}
if len(label_rows) != 500 or len(names) != 500 or len(patients) != 100:
    raise ValueError("Expected 500 distinct labelled slides from 100 patients")

# Follow all inventory pages; never infer the labelled subset from filename ranges.
sizes = {}
query = {"list-type": "2", "prefix": prefix + "images/", "max-keys": "1000"}
while True:
    root = ET.fromstring(fetch(base + "/?" + urllib.parse.urlencode(query)))
    for item in root.findall("s:Contents", ns):
        key = item.findtext("s:Key", namespaces=ns)
        name = key.removeprefix(prefix + "images/")
        if name in names:
            sizes[name] = int(item.findtext("s:Size", namespaces=ns))
    if root.findtext("s:IsTruncated", namespaces=ns) != "true":
        break
    token = root.findtext("s:NextContinuationToken", namespaces=ns)
    if not token or token == query.get("continuation-token"):
        raise ValueError("Incomplete S3 inventory")
    query["continuation-token"] = token
if sizes.keys() != names or any("images/" + name not in checksums for name in names):
    raise ValueError("Some labelled slides lack an official object size or MD5 checksum")

# Parse official labels before selecting; no dataset metadata is changed in dry runs.
with tempfile.TemporaryDirectory() as temporary:
    stage_file = Path(temporary) / "stages.csv"
    stage_file.write_bytes(stages_bytes)
    labels = camelyon_labels(stage_file)
selected = camelyon_balanced_selection(labels, sizes, args.anchors)
selected_names = {row["filename"] for row in selected}
with args.anchors.open() as stream:
    anchor_names = {row["filename"] for row in csv.DictReader(stream)}
selection_file = dest / "selected_slides_250.csv"
if selection_file.exists():
    with selection_file.open() as stream:
        saved_names = [row["filename"] for row in csv.DictReader(stream)]
    if len(saved_names) != 250 or set(saved_names) != selected_names:
        raise ValueError("Saved 250-slide selection differs; refusing to silently change the cohort")
objects = sorted((name, sizes[name]) for name in selected_names)
remaining = complete = 0
for name, size in objects:
    path = dest / "images" / name
    partial = path.with_name(path.name + ".part")
    if path.exists() and partial.exists():
        raise ValueError(f"Both final and partial files exist; inspect before resuming: {path}")
    if path.is_file() and path.stat().st_size == size:
        complete += 1
    else:
        stored = partial.stat().st_size if partial.is_file() else (path.stat().st_size if path.is_file() else 0)
        if stored > size:
            raise ValueError(f"Local file exceeds the official size: {path}")
        remaining += size - stored
ancestor = dest
while not ancestor.exists():
    ancestor = ancestor.parent
free = shutil.disk_usage(ancestor).free
print(f"Destination: {dest}", flush=True)
print(f"Balanced cohort: 250 slides, 100 patients, 5 centres; {sum(size for _, size in objects) / 1e9:.2f} GB", flush=True)
print("Each centre: 25 negative + 25 positive; all original 200 slides retained.", flush=True)
print(f"Present by size: {complete}; missing/incomplete: {250 - complete}", flush=True)
print(f"Additional space: {remaining / 1e9:.2f} GB; available: {free / 1e9:.2f} GB", flush=True)
if args.dry_run:
    print("Dry run complete; no files written.")
    sys.exit(0)


def atomic_bytes(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_bytes(value)
    os.replace(temporary, path)


def atomic_csv(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_bytes(path, stream.getvalue().encode())


atomic_bytes(dest / "stages.csv", stages_bytes)
if {row["filename"] for row in labels} != names:
    raise ValueError("Manifest labels differ from the planned download cohort")
atomic_bytes(dest / "checksums.md5", checksum_bytes)
atomic_csv(dest / "slide_labels.csv", [
    {"filename": row["filename"], "label": row["original_label"]} for row in labels
])
atomic_csv(dest / "labeled_slides.csv", [
    {**row, "size_bytes": sizes[row["filename"]], "md5": checksums["images/" + row["filename"]]}
    for row in labels
])
atomic_csv(selection_file, [
    {**row, "size_bytes": sizes[row["filename"]],
     "md5": checksums["images/" + row["filename"]],
     "in_original_200": row["filename"] in anchor_names}
    for row in selected
])
print(build_manifest(repo, "camelyon17", args.manifest, dest), flush=True)
if args.prepare_only:
    print("Metadata prepared; no slides downloaded.")
    sys.exit(0)
reserve = 5 * 1024 ** 3
if remaining + reserve > free:
    parser.error(
        f"Need {(remaining + reserve - free) / 1e9:.2f} GB more free space, including a 5 GiB reserve. "
        "Metadata is ready; no slides downloaded. Free space or use --dest on a larger disk."
    )


def md5(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def download(item):
    name, size = item
    path = dest / "images" / name
    checksum = checksums["images/" + name]
    if path.is_file() and path.stat().st_size == size:
        if args.verify_existing and md5(path) != checksum:
            raise ValueError(f"Existing file has a wrong MD5; preserved for inspection: {path}")
        return "skipped existing", name
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    if path.exists():
        os.replace(path, partial)
    url = base + "/" + prefix + "images/" + urllib.parse.quote(name, safe="")
    subprocess.run([
        "curl", "--fail", "--location", "--silent", "--show-error",
        "--retry", "10", "--retry-all-errors", "--connect-timeout", "30",
        "--continue-at", "-", "--output", str(partial), url,
    ], check=True)
    if partial.stat().st_size != size:
        raise ValueError(f"Incomplete file retained for resume: {partial}")
    if md5(partial) != checksum:
        raise ValueError(f"MD5 mismatch; file retained for inspection: {partial}")
    os.replace(partial, path)
    return "downloaded and MD5 verified", name


try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download, item) for item in objects]
        for number, future in enumerate(concurrent.futures.as_completed(futures), 1):
            status, name = future.result()
            print(f"[{number}/250] {status}: {name}", flush=True)
finally:
    print(build_manifest(repo, "camelyon17", args.manifest, dest), flush=True)
print("Complete: all 250 balanced labelled slides are present; every newly downloaded slide passed MD5 verification.")
PY
