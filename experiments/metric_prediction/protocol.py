"""Integrity checks and atomic serialization for frozen probe checkpoints."""

import os

import joblib

from .artifacts import file_hash, read_json


def checked_checkpoint(path, binding):
    if not path.exists():
        return None
    result = read_json(path)
    if result["binding"] != binding:
        raise ValueError(f"Checkpoint identity mismatch: {path}")
    for name, checksum in result["files"].items():
        artifact = path.parent / name
        if not artifact.is_file() or file_hash(artifact) != checksum:
            raise ValueError(f"Checkpoint artifact changed: {artifact}")
    return result


def save_probe(path, probe):
    temporary = path.with_name(path.name + ".partial")
    joblib.dump(probe, temporary)
    os.replace(temporary, path)


def verify_predictions(output, seal):
    if not seal.get("complete") or seal.get("test_labels_used_for_predictions"):
        raise ValueError("Prediction manifest is not a complete unlabeled-target run")
    for relative, checksum in seal["files"].items():
        path = output / relative
        if not path.is_file() or file_hash(path) != checksum:
            raise ValueError(f"Frozen prediction changed: {path}")
