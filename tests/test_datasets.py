import io

import h5py
import numpy as np
import pytest
from PIL import Image

from pfm_robu.datasets.readers import Unit, existing_tiles, prepare_existing
from pfm_robu.encoders.profiles import get_profile


def test_plism_pair_keys_and_coordinates_are_retained(tmp_path):
    for scanner in ["a", "b"]:
        with h5py.File(tmp_path / f"{scanner}.h5", "w") as f:
            f.create_dataset("tile_16_2_3", data=np.zeros((224, 224, 3), dtype="uint8"))
    a = list(existing_tiles(Unit("a", tmp_path / "a.h5"), "plism"))[0]
    b = list(existing_tiles(Unit("b", tmp_path / "b.h5"), "plism"))[0]
    assert a[1]["pair_id"] == b[1]["pair_id"] == "tile_16_2_3"
    assert a[1]["sample_id"] != b[1]["sample_id"]
    assert (a[1]["deepzoom_level"], a[1]["tile_x"], a[1]["tile_y"]) == (16, 2, 3)


def test_no_silent_invention_of_larger_field():
    image = Image.new("RGB", (224, 224))
    profile = get_profile("conch-v1.5")
    with pytest.raises(ValueError, match="cannot supply"):
        prepare_existing(image, {}, profile, 0.5, "physical")
    result, metadata = prepare_existing(image, {}, profile, None, "preserve")
    assert result.size == (224, 224)
    assert metadata["source_mpp"] is None
    with pytest.raises(ValueError, match="known positive"):
        prepare_existing(image, {}, profile, None, "physical")


def test_parquet_stream_preserves_labels(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    data = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(data, format="PNG")
    path = tmp_path / "tiles.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "image": {"bytes": data.getvalue(), "path": None},
                    "slide_id": "slide1",
                    "patch_id": "patch1",
                    "biological_class": "tumor",
                    "medical_center": "A",
                }
            ]
        ),
        path,
    )
    image, row = next(existing_tiles(Unit("test", path), "pathorob"))
    assert image.size == (16, 16)
    assert row["sample_id"] == "slide1/patch1"
    assert row["biological_class"] == "tumor"
    assert row["medical_center"] == "A"


def camelyon_stage_table():
    import csv

    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["patient", "stage", "center"])
    for patient in range(100):
        writer.writerow([f"patient_{patient:03}.zip", "pN0", patient // 20])
        for node in range(5):
            writer.writerow(
                [
                    f"patient_{patient:03}_node_{node}.tif",
                    ["negative", "itc", "micro", "macro"][node % 4],
                    patient // 20,
                ]
            )
    return stream.getvalue()


def write_camelyon_selection(base):
    """A fixed 200-slide anchor cohort and a separate balanced 250-slide choice."""
    anchors = [f"patient_{patient:03}_node_{node}.tif" for patient in range(100) for node in (0, 1)]
    additions = [
        f"patient_{centre * 20 + offset:03}_node_{node}.tif"
        for centre in range(5)
        for offset in range(5)
        for node in (4, 2 + offset % 2)
    ]
    (base / "selected_slides_200.csv").write_text("filename\n" + "\n".join(anchors) + "\n")
    (base / "selected_slides_250.csv").write_text(
        "filename\n" + "\n".join(anchors + additions) + "\n"
    )
    return anchors


def test_camelyon_manifest_uses_only_the_balanced_selection_and_patient_groups(tmp_path):
    import csv

    from pfm_robu.datasets.manifest import build_manifest

    base = tmp_path / "Data/CAMELYON17"
    (base / "images").mkdir(parents=True)
    (base / "stages.csv").write_text(camelyon_stage_table())
    write_camelyon_selection(base)
    (base / "images/patient_000_node_0.tif").touch()
    (base / "images/patient_000_node_1.tif").touch()
    output = tmp_path / "manifest.csv"
    report = build_manifest(tmp_path, "camelyon17", output)
    rows = list(csv.DictReader(output.open()))
    assert report["rows"] == len(rows) == 250
    assert report["present"] == 2
    assert len({r["patient_id"] for r in rows}) == 100
    assert len({r["center"] for r in rows}) == 5
    assert all(sum(r["center"] == str(centre) for r in rows) == 50 for centre in range(5))
    assert all(
        sum((r["center"], r["label"]) == (str(centre), label) for r in rows) == 25
        for centre in range(5)
        for label in ("0", "1")
    )
    assert {r["original_label"] for r in rows} == {"0", "1", "2", "3"}
    assert all(r["label"] == str(int(r["stage"] != "negative")) for r in rows)
    assert sum(r["exists"] == "False" for r in rows) == 248


@pytest.mark.parametrize(
    "bad_row",
    [
        "patient_000_node_0.tif,unknown,0\n",
        "patient_000_node_0.tif,negative,1\n",
        "../patient_000_node_0.tif,negative,0\n",
        "patient_000_node_0.tif,negative,0\npatient_000_node_0.tif,macro,0\n",
    ],
)
def test_camelyon_manifest_rejects_invalid_labels(tmp_path, bad_row):
    from pfm_robu.datasets.manifest import camelyon_labels

    source = tmp_path / "stages.csv"
    source.write_text("patient,stage,center\n" + bad_row)
    with pytest.raises(ValueError):
        camelyon_labels(source)


def test_manifest_supports_external_slide_storage(tmp_path):
    import csv

    from pfm_robu.datasets.manifest import build_manifest

    external = tmp_path / "external"
    external.mkdir()
    (external / "stages.csv").write_text(camelyon_stage_table())
    write_camelyon_selection(external)
    output = tmp_path / "manifest.csv"
    build_manifest(tmp_path / "project", "camelyon17", output, external)
    rows = list(csv.DictReader(output.open()))
    assert rows[0]["path"] == str(external / "images/patient_000_node_0.tif")


@pytest.mark.parametrize("enough_space", [True, False])
def test_labelled_downloader_excludes_test_slides_resumes_and_checks_space(
    tmp_path, monkeypatch, enough_space
):
    import csv
    import hashlib
    import shutil
    import subprocess
    import sys
    import urllib.parse
    import urllib.request
    import xml.etree.ElementTree as ET
    from pathlib import Path
    from types import SimpleNamespace

    repo = tmp_path / "project"
    images = repo / "Data/CAMELYON17/images"
    images.mkdir(parents=True)
    anchors = write_camelyon_selection(images.parent)
    (images.parent / "selected_slides_250.csv").unlink()
    existing = images / "patient_000_node_0.tif"
    payload = b"slide"
    for name in anchors:
        (images / name).write_bytes(payload)
    before = (existing.stat().st_mtime_ns, existing.read_bytes())
    partial = images / "patient_000_node_2.tif.part"
    partial.write_bytes(payload[:2])
    stages = camelyon_stage_table().encode()
    names = [f"patient_{patient:03}_node_{node}.tif" for patient in range(100) for node in range(5)]
    checksum = hashlib.md5(payload).hexdigest()
    checksums = (
        f"{hashlib.md5(stages).hexdigest()} *stages.csv\n"
        + "".join(f"{checksum} *images/{name}\n" for name in names)
    ).encode()

    def inventory(page):
        root = ET.Element("ListBucketResult", xmlns="http://s3.amazonaws.com/doc/2006-03-01/")
        ET.SubElement(root, "IsTruncated").text = "true" if page == 0 else "false"
        if page == 0:
            ET.SubElement(root, "NextContinuationToken").text = "next"
        # Include an unlabelled test slide and split the labelled slides across pages.
        selected = names[:250] + ["patient_100_node_0.tif"] if page == 0 else names[250:]
        for name in selected:
            item = ET.SubElement(root, "Contents")
            ET.SubElement(item, "Key").text = "CAMELYON17/images/" + name
            ET.SubElement(item, "Size").text = str(len(payload))
        return ET.tostring(root)

    pages = []

    def fake_urlopen(url, **kwargs):
        parsed = urllib.parse.urlparse(url)
        if parsed.path.endswith("checksums.md5"):
            return io.BytesIO(checksums)
        if parsed.path.endswith("stages.csv"):
            return io.BytesIO(stages)
        query = urllib.parse.parse_qs(parsed.query)
        page = int("continuation-token" in query)
        pages.append(page)
        return io.BytesIO(inventory(page))

    transfers = []

    def fake_curl(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        name = urllib.parse.urlparse(command[-1]).path.rsplit("/", 1)[-1]
        assert name in names  # Never download an unlabelled test slide.
        if output.exists():
            assert payload.startswith(output.read_bytes())
        output.write_bytes(payload)
        transfers.append(name)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(subprocess, "run", fake_curl)
    monkeypatch.setattr(
        shutil, "disk_usage", lambda _: SimpleNamespace(free=10**12 if enough_space else 1)
    )
    monkeypatch.setattr(sys, "argv", ["-", str(repo), "--workers", "1"])
    script = Path(__file__).resolve().parents[1] / "scripts/download_camelyon17.sh"
    body = script.read_text().split("<<'PY'\n", 1)[1].rsplit("\nPY", 1)[0]
    if enough_space:
        exec(compile(body, str(script), "exec"), {"__name__": "__main__"})
        assert len(transfers) == 50
        assert len(list(images.glob("*.tif"))) == 250
        assert not partial.exists()
    else:
        with pytest.raises(SystemExit) as error:
            exec(compile(body, str(script), "exec"), {"__name__": "__main__"})
        assert error.value.code == 2
        assert transfers == []
    assert pages == [0, 1]
    assert (existing.stat().st_mtime_ns, existing.read_bytes()) == before
    rows = list(csv.DictReader((repo / "manifests/camelyon17.csv").open()))
    assert len(rows) == 250
    assert sum(row["exists"] == "True" for row in rows) == (250 if enough_space else 200)


def test_camelyon_extension_retains_all_anchors_and_minimizes_additional_bytes(tmp_path):
    from collections import Counter

    from pfm_robu.datasets.manifest import camelyon_balanced_selection, camelyon_labels

    source = tmp_path / "stages.csv"
    source.write_text(camelyon_stage_table())
    anchors = set(write_camelyon_selection(tmp_path))
    labels = camelyon_labels(source)
    # Vary sizes so that the test checks the minimum-byte choice, not file ordering.
    sizes = {row["filename"]: (index * 71) % 503 + 1 for index, row in enumerate(labels)}
    saved = (tmp_path / "selected_slides_200.csv").read_bytes()
    selected = camelyon_balanced_selection(labels, sizes, tmp_path / "selected_slides_200.csv")
    names = {row["filename"] for row in selected}
    assert len(selected) == 250
    assert anchors <= names
    assert len(names - anchors) == 50
    assert len({row["patient"] for row in selected}) == 100
    assert set(Counter((r["center"], r["binary_label"]) for r in selected).values()) == {25}
    for centre in range(5):
        for label in ("0", "1"):
            candidates = [
                r
                for r in labels
                if r["filename"] not in anchors
                and (r["center"], r["binary_label"]) == (str(centre), label)
            ]
            chosen = [
                r
                for r in selected
                if r["filename"] not in anchors
                and (r["center"], r["binary_label"]) == (str(centre), label)
            ]
            assert len(chosen) == 5
            assert sum(sizes[r["filename"]] for r in chosen) == sum(
                sorted(sizes[r["filename"]] for r in candidates)[:5]
            )
    assert saved == (tmp_path / "selected_slides_200.csv").read_bytes()
    assert selected == camelyon_balanced_selection(
        labels[::-1], sizes, tmp_path / "selected_slides_200.csv"
    )


def test_camelyon_extension_rejects_unbalanced_anchors(tmp_path):
    from pfm_robu.datasets.manifest import camelyon_balanced_selection, camelyon_labels

    source = tmp_path / "stages.csv"
    source.write_text(camelyon_stage_table())
    write_camelyon_selection(tmp_path)
    anchor_file = tmp_path / "selected_slides_200.csv"
    anchor_file.write_text(
        anchor_file.read_text().replace("patient_000_node_0", "patient_000_node_2")
    )
    labels = camelyon_labels(source)
    with pytest.raises(ValueError, match="20 slides"):
        camelyon_balanced_selection(labels, {r["filename"]: 1 for r in labels}, anchor_file)


def test_camelyon_manifest_cannot_fall_back_to_all_500(tmp_path):
    from pfm_robu.datasets.manifest import build_manifest

    base = tmp_path / "Data/CAMELYON17"
    base.mkdir(parents=True)
    (base / "stages.csv").write_text(camelyon_stage_table())
    with pytest.raises(FileNotFoundError, match="selection is missing"):
        build_manifest(tmp_path, "camelyon17", tmp_path / "manifest.csv")
