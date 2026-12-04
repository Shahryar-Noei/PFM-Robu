"""Synthetic inputs and dummy encoders only; never load actual PFM weights."""

import csv
import io
import json

import numpy as np
import pytest
from PIL import Image

from experiments import benchmark_embeddings as embeddings
from pfm_robu.embeddings.storage import append_batch, atomic_h5, file_identity
from pfm_robu.encoders.profiles import get_profile


def fixture(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    folder = bundle / "prepared/toy"
    folder.mkdir(parents=True)
    rows = []
    for index, red in enumerate([20, 90, 180]):
        name = f"{index}.png"
        Image.new("RGB", (12, 12), (red, 0, 0)).save(tmp_path / name)
        rows.append(
            {
                "row": str(index),
                "sample_id": f"patch-{index}",
                "path": name,
                "storage": "image",
                "source_row": "",
            }
        )
    with (folder / "rows.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Any accidental biological-label loading must fail.
    (folder / "labels").mkdir()
    (folder / "labels/forbidden.npz").write_bytes(b"must not be decoded")
    weight = tmp_path / "weight"
    weight.write_bytes(b"dummy-checkpoint")
    monkeypatch.setattr(embeddings, "checkpoint_files", lambda *_: [weight])
    config = {
        "output": "features",
        "models_dir": "Models",
        "workers": 2,
        "chunk_size": 2,
        "models": {"kaiko-vitb8": {"precision": "fp32", "batch_size": 2}},
    }
    return bundle, rows, config


def test_resumes_chunks_skips_final_and_detects_changed_source(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    bundle, rows, config = fixture(tmp_path, monkeypatch)
    encoded = []
    software = {"source_sha256": "before-adding-h0-mini"}

    class Encoder:
        batch_size = 2
        fail = True

        def prepare_image(self, image):
            return torch.tensor(float(image.getpixel((0, 0))[0]))

        def encode_tensor(self, tensor):
            if tensor[0].item() == 180 and self.fail:
                raise RuntimeError("simulated interruption")
            encoded.extend(tensor.tolist())
            return np.repeat(tensor.numpy()[:, None], 768, axis=1)

    encoder = Encoder()

    def run(get_encoder):
        return embeddings.extract_task(
            config, tmp_path, bundle, "toy", "kaiko-vitb8", rows, "cpu", software, get_encoder
        )

    with pytest.raises(RuntimeError, match="interruption"):
        run(lambda *_: encoder)
    assert encoded == [20, 90]
    # Adding H0-mini and unrelated source/runtime changes must not discard the
    # existing encoder's completed first chunk or its completed final array.
    config["models"]["h0-mini"] = {"precision": "fp32", "batch_size": 16}
    config["models"]["kaiko-vitb8"]["batch_size"] = 1
    config["workers"] = 3
    software["source_sha256"] = "after-adding-h0-mini"
    encoder.fail = False
    run(lambda *_: encoder)
    assert encoded == [20, 90, 180]  # completed first chunk never recomputed
    destination = tmp_path / "features/prepared/toy/kaiko-vitb8.npy"
    np.testing.assert_array_equal(np.load(destination)[:, 0], [20, 90, 180])

    def forbidden(*_):
        pytest.fail("A completed extraction must not instantiate an encoder")

    software["source_sha256"] = "another-unrelated-edit"
    monkeypatch.setitem(embeddings.RECIPE_VERSIONS, "h0-mini", 2)
    assert run(forbidden)["status"] == "complete"
    Image.new("RGB", (13, 13)).save(tmp_path / "0.png")
    with pytest.raises(ValueError, match="inputs changed"):
        run(forbidden)


def test_plan_never_writes_or_loads_encoder(tmp_path, monkeypatch):
    bundle, rows, config = fixture(tmp_path, monkeypatch)

    def forbidden(*_):
        pytest.fail("Read-only plan called the encoder")

    result = embeddings.extract_task(
        config, tmp_path, bundle, "toy", "kaiko-vitb8", rows, "cpu", {}, forbidden, plan=True
    )
    assert result["to_extract"] == 3
    assert not (tmp_path / "features").exists()


def test_legacy_reuse_matches_ids_source_rows_and_precision(tmp_path):
    profile = get_profile("kaiko-vitb8")
    raw = tmp_path / "raw.parquet"
    raw.write_bytes(b"source-identity-only")
    files = [{"path": "checkpoint", "bytes": 10, "mtime_ns": 1}]
    provenance = {
        "stage": "embeddings",
        "max_tiles": None,
        "profile": profile.as_dict(),
        "dataset": {"kind": "pathorob", "tile_policy": "preserve", "source_mpp": None},
        "encoder": {"files": files, "precision": "fp32", "device": "cuda"},
        "source": {"files": [file_identity(raw)]},
        "software": {"old": "unrelated code fingerprint"},
    }
    directory = tmp_path / "cache"
    path = directory / "source.h5"
    with atomic_h5(path, provenance) as handle:
        append_batch(
            handle,
            np.array([[1] * 768, [2] * 768]),
            [{"sample_id": "first"}, {"sample_id": "second"}],
        )
    rows = [{"sample_id": "second", "path": "raw.parquet", "storage": "parquet", "source_row": "1"}]
    index = embeddings.legacy_index(directory, rows, tmp_path, profile, files, "fp32", "cuda")
    assert index == {0: (path, 1)}
    np.testing.assert_array_equal(embeddings.read_reused(index, [0], 768)[0], 2)
    assert not embeddings.legacy_index(directory, rows, tmp_path, profile, files, "fp16", "cuda")
    assert not embeddings.legacy_index(directory, rows, tmp_path, profile, [], "fp32", "cuda")
    rows[0]["source_row"] = "0"
    with pytest.raises(ValueError, match="row/sample mismatch"):
        embeddings.legacy_index(directory, rows, tmp_path, profile, files, "fp32", "cuda")


def test_reader_uses_correct_parquet_row_group(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    images = []
    for red in [12, 50, 210]:
        buffer = io.BytesIO()
        Image.new("RGB", (5, 5), (red, 0, 0)).save(buffer, format="PNG")
        images.append({"bytes": buffer.getvalue(), "path": None})
    pq.write_table(pa.table({"image": images}), tmp_path / "images.parquet", row_group_size=2)
    reader = embeddings.ImageReader(tmp_path)
    for index in [2, 0, 1, 2]:
        image = reader({"path": "images.parquet", "storage": "parquet", "source_row": index})
        assert image.getpixel((0, 0))[0] == [12, 50, 210][index]


def test_oom_retry_preserves_rows_and_precision(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class Encoder:
        batch_size = 5
        precision = "fp32"

        def encode_tensor(self, tensor):
            if len(tensor) > 2:
                raise torch.cuda.OutOfMemoryError("simulated")
            return tensor.numpy()

    encoder = Encoder()
    expected = torch.arange(15).reshape(5, 3)
    result = embeddings.encode_safe(encoder, expected)
    np.testing.assert_array_equal(result, expected.numpy())
    assert encoder.precision == "fp32" and encoder.batch_size == 2


def test_final_checksum_rejects_modified_features(tmp_path, monkeypatch):
    bundle, rows, config = fixture(tmp_path, monkeypatch)
    profile, _, _, job = embeddings.make_job(
        config, tmp_path, bundle, "toy", "kaiko-vitb8", rows, "cpu", {}
    )
    destination = tmp_path / "features.npy"
    np.save(destination, np.zeros((3, profile.dim), dtype="float32"))
    destination.with_suffix(".json").write_text(
        json.dumps(
            {
                "signature": embeddings.fingerprint(job),
                "job": job,
                "sha256": embeddings.file_hash(destination),
            }
        )
    )
    assert embeddings.valid_final(destination, job, rows, profile.dim)
    values = np.load(destination, mmap_mode="r+")
    values[1, 0] = 1
    values.flush()
    del values
    with pytest.raises(ValueError, match="modified"):
        embeddings.valid_final(destination, job, rows, profile.dim)


@pytest.mark.parametrize(
    "field",
    [
        "recipe_version",
        "precision",
        "rows_sha256",
        "raw_sources_sha256",
        "checkpoint_files",
        "profile",
    ],
)
def test_scientific_recipe_changes_cannot_reuse_cache(tmp_path, monkeypatch, field):
    bundle, rows, config = fixture(tmp_path, monkeypatch)
    profile, _, _, job = embeddings.make_job(
        config,
        tmp_path,
        bundle,
        "toy",
        "kaiko-vitb8",
        rows,
        "cpu",
        {},
    )
    destination = tmp_path / "features.npy"
    np.save(destination, np.zeros((3, profile.dim), dtype="float32"))
    destination.with_suffix(".json").write_text(
        json.dumps(
            {
                "signature": embeddings.fingerprint(embeddings.cache_identity(job)),
                "job": job,
                "sha256": embeddings.file_hash(destination),
            }
        )
    )
    changed = {**job, field: "changed"}
    with pytest.raises(ValueError, match="inputs changed"):
        embeddings.valid_final(destination, changed, rows, profile.dim)


def test_original_full_job_cache_survives_unrelated_changes(tmp_path, monkeypatch):
    bundle, rows, config = fixture(tmp_path, monkeypatch)
    profile, _, _, job = embeddings.make_job(
        config,
        tmp_path,
        bundle,
        "toy",
        "kaiko-vitb8",
        rows,
        "cpu",
        {"source_sha256": "new"},
    )
    original = {**job, "software": {"source_sha256": "old"}, "runner_sha256": "old-runner"}
    del original["recipe_version"]  # original runner had no explicit recipe version
    destination = tmp_path / "features.npy"
    np.save(destination, np.zeros((3, profile.dim), dtype="float32"))
    destination.with_suffix(".json").write_text(
        json.dumps(
            {
                "signature": embeddings.fingerprint(original),
                "job": original,
                "sha256": embeddings.file_hash(destination),
            }
        )
    )
    assert embeddings.valid_final(destination, job, rows, profile.dim)
    chunk = tmp_path / "original.h5"
    with atomic_h5(chunk, {"job": original, "start": 0, "stop": 3}) as handle:
        append_batch(
            handle, np.zeros((3, profile.dim)), [{"sample_id": r["sample_id"]} for r in rows]
        )
    assert embeddings.completed_chunk(chunk, {"job": job, "start": 0, "stop": 3})
    with pytest.raises(ValueError, match="recipe changed"):
        embeddings.completed_chunk(
            chunk, {"job": {**job, "precision": "fp16"}, "start": 0, "stop": 3}
        )


def test_cache_tracks_relevant_runtime_versions_not_unrelated_libraries():
    before = {
        "model": "h0-mini",
        "software": {
            "source_sha256": "old",
            "versions": {
                "torch": "same",
                "timm": "same",
                "transformers": "old",
            },
        },
    }
    unrelated = {
        "model": "h0-mini",
        "software": {
            "source_sha256": "new",
            "versions": {
                "torch": "same",
                "timm": "same",
                "transformers": "new",
            },
        },
    }
    assert embeddings.cache_identity(before) == embeddings.cache_identity(unrelated)
    relevant = {**unrelated, "software": {"versions": {"torch": "different", "timm": "same"}}}
    assert embeddings.cache_identity(before) != embeddings.cache_identity(relevant)
