import h5py
import numpy as np
import pytest

from pfm_robu.embeddings.storage import append_batch, atomic_h5, completed, fingerprint, safe_name


def test_atomic_failure_does_not_publish_file(tmp_path):
    path = tmp_path / "features.h5"
    with pytest.raises(RuntimeError), atomic_h5(path, {"run": 1}) as f:
        f.create_dataset("features", data=[1])
        raise RuntimeError("interrupted")
    assert not path.exists()
    assert not path.with_suffix(".h5.partial").exists()


def test_resume_requires_matching_provenance(tmp_path):
    path = tmp_path / "features.h5"
    with atomic_h5(path, {"mpp": 0.5}) as f:
        append_batch(f, np.ones((2, 3)), [{"sample_id": "a"}, {"sample_id": "b"}])
    assert completed(path, fingerprint({"mpp": 0.5}))
    with pytest.raises(ValueError, match="provenance"):
        completed(path, fingerprint({"mpp": 1.0}))
    with h5py.File(path) as f:
        assert f["features"].shape == (2, 3)
        assert len(f["records"]) == 2


def test_nan_embeddings_are_rejected(tmp_path):
    path = tmp_path / "features.h5"
    with pytest.raises(ValueError, match="finite"), atomic_h5(path, {}) as f:
        append_batch(f, [[np.nan]], [{"sample_id": "x"}])
    assert not path.exists()


def test_names_cannot_traverse_or_collide():
    assert "/" not in safe_name("../../x")
    assert safe_name("a/b") != safe_name("a_b")
