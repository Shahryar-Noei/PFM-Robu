import json

import h5py
import numpy as np
import pytest
from PIL import Image

from pfm_robu.config import RunConfig
from pfm_robu.embeddings.pipeline import run
from pfm_robu.encoders.profiles import get_profile


class TestEncoder:
    """Test fixture only; never registered as a scientific encoder."""

    __test__ = False
    calls = 0

    def identity(self):
        return {"fixture": "image-mean"}

    def __call__(self, images):
        self.calls += 1
        return np.stack([np.asarray(im).mean((0, 1)) for im in images]).astype("float32")


def test_scanner_pairing_extraction_and_resume(tmp_path):
    for scanner in ["A", "B"]:
        for sample in ["sample_1", "sample_2"]:
            d = tmp_path / "images/slide_1" / sample
            d.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (224, 224), "pink").save(d / f"{scanner}.jpg")
    config = RunConfig(
        tmp_path,
        {"name": "test", "kind": "scorpion", "path": "images", "tile_policy": "preserve"},
        tmp_path / "outputs",
        tmp_path / "Models",
        {},
    )
    encoder = TestEncoder()
    first, _ = run(config, get_profile("virchow2"), "embed", encoder=encoder, batch_size=1)
    assert not first["failures"]
    assert len(first["results"]) == 2
    assert encoder.calls == 4
    pair_ids = []
    for result in first["results"]:
        with h5py.File(result["path"]) as f:
            assert f["features"].shape == (2, 3)
            pair_ids.append([json.loads(r)["pair_id"] for r in f["records"].asstr()[:]])
    assert pair_ids[0] == pair_ids[1]
    second, _ = run(config, get_profile("virchow2"), "embed", encoder=encoder, batch_size=1)
    assert all(row["status"] == "reused" for row in second["results"])
    assert encoder.calls == 4


def test_raw_wsi_extraction_and_mean_pooling(tmp_path, monkeypatch):
    from dataclasses import replace

    from test_preprocessing import FakeSlide

    from pfm_robu.embeddings import pipeline
    from pfm_robu.embeddings.slide import aggregate

    class Slide(FakeSlide):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    monkeypatch.setattr(pipeline, "open_slide", lambda path: Slide())
    (tmp_path / "slide.tif").write_bytes(b"fixture")
    (tmp_path / "manifest.csv").write_text(
        "sample_id,path,patient_id,center,label\ns1,slide.tif,p1,A,1\n"
    )
    config = RunConfig(
        tmp_path,
        {"name": "wsi-test", "kind": "wsi", "manifest": "manifest.csv"},
        tmp_path / "outputs",
        tmp_path / "Models",
        {"thumbnail_size": 100, "min_tissue": 0.9},
    )
    profile = replace(get_profile("phikon-v2"), dim=3)
    result, _ = run(config, profile, "embed", encoder=TestEncoder(), batch_size=1)
    assert not result["failures"]
    path = result["results"][0]["path"]
    with h5py.File(path) as f:
        assert f["features"].shape == (2, 3)
        np.testing.assert_array_equal(f["coords"][:], [[0, 0], [0, 448]])
        record = json.loads(f["records"].asstr()[0])
        assert record["patient_id"] == "p1" and record["center"] == "A"
        expected = f["features"][:].mean(0)
    from pathlib import Path

    output = aggregate(Path(path), tmp_path / "mean.h5")
    with h5py.File(output) as f:
        np.testing.assert_array_equal(f["embedding"][:], expected)


def test_shared_wsi_coordinates_are_identical_across_models_and_resume(tmp_path, monkeypatch):
    import pytest
    from test_preprocessing import FakeSlide

    from pfm_robu.datasets.readers import units
    from pfm_robu.embeddings import pipeline
    from pfm_robu.embeddings.slide import validate_slide_input
    from pfm_robu.encoders.profiles import PROFILES

    class Slide(FakeSlide):
        dimensions = (4096, 4096)
        thumbs = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get_thumbnail(self, size):
            Slide.thumbs += 1
            return super().get_thumbnail(size)

    monkeypatch.setattr(pipeline, "open_slide", lambda path: Slide())
    (tmp_path / "slide.tif").write_bytes(b"fixture")
    (tmp_path / "manifest.csv").write_text(
        "sample_id,path,patient_id,center,label\ns1,slide.tif,p1,A,1\n"
    )
    config = RunConfig(
        tmp_path,
        {
            "name": "shared-test",
            "kind": "wsi",
            "manifest": "manifest.csv",
            "read_workers": 2,
            "shared_sampling": {
                "models": list(PROFILES),
                "count": 32,
                "spacing_um": 56,
                "seed": 2026,
            },
        },
        tmp_path / "outputs",
        tmp_path / "Models",
        {"thumbnail_size": 100, "min_tissue": 0.5},
    )
    shared_paths, shared_coords, crop_sizes = [], [], []
    for name in ("phikon-v2", "conch-v1.5", "ctranspath"):
        encoder = TestEncoder()
        first, _ = run(config, get_profile(name), "embed", encoder=encoder, batch_size=8)
        assert not first["failures"]
        path = first["results"][0]["path"]
        with h5py.File(path) as f:
            assert f["features"].shape == (32, 3)
            assert f.attrs["coordinate_anchor"] == "centre"
            shared_coords.append(f["coords"][:])
            p = json.loads(f.attrs["provenance"])
            shared_paths.append(p["coord_file"]["path"])
            geometry = json.loads(f.attrs["geometry"])
            crop_sizes.append(geometry["width_lv0"])
            records = [json.loads(r) for r in f["records"].asstr()[:]]
            assert all(r["coordinate_anchor"] == "centre" for r in records)
            for coord, record in zip(shared_coords[-1], records, strict=True):
                assert (record["x"], record["y"]) == tuple(coord)
                assert record["crop_x"] == coord[0] - geometry["width_lv0"] // 2
                assert record["crop_y"] == coord[1] - geometry["height_lv0"] // 2
            if name == "conch-v1.5":
                with pytest.raises(ValueError, match="full-slide features"):
                    validate_slide_input(f, "titan")
        calls = encoder.calls
        second, _ = run(config, get_profile(name), "embed", encoder=encoder, batch_size=8)
        assert not second["failures"]
        assert second["results"][0]["status"] == "reused"
        assert calls == encoder.calls
    assert len(set(shared_paths)) == 1
    assert Slide.thumbs == 1
    assert len(set(crop_sizes)) == 3
    for coords in shared_coords[1:]:
        np.testing.assert_array_equal(coords, shared_coords[0])
    unit = next(units(config))
    with pytest.raises(ValueError, match="unmodified profile"):
        pipeline.prepare_wsi(config, unit, get_profile("phikon-v2", mpp=1.0))
    with pytest.raises(ValueError, match="not --max-tiles"):
        pipeline.extract_unit(config, unit, get_profile("phikon-v2"), TestEncoder(), max_tiles=10)


def test_cuda_oom_retry_keeps_feature_rows_and_precision(monkeypatch):
    torch = pytest.importorskip("torch")

    from pfm_robu.encoders.local import encode_safe

    class Encoder:
        batch_size = 8
        precision = "fp32"

        def encode_tensor(self, x):
            if len(x) > 2:
                raise torch.cuda.OutOfMemoryError("fixture")
            return x.numpy()

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    encoder = Encoder()
    values = torch.arange(15, dtype=torch.float32).reshape(5, 3)
    np.testing.assert_array_equal(encode_safe(encoder, values), values.numpy())
    assert encoder.batch_size == 2
    assert encoder.precision == "fp32"
