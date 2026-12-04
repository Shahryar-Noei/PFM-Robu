"""Read sealed cohorts; expose target labels only to final evaluation."""

import csv

import numpy as np

from .artifacts import file_hash, token


def verify_prepared(output, manifest):
    """Hashes identify sealed labels without decoding their biological values."""
    for relative, checksum in manifest["files"].items():
        path = output / relative
        if not path.is_file() or file_hash(path) != checksum:
            raise ValueError(f"Prepared artifact changed or missing: {path}")


class Cohort:
    def __init__(self, output, name, manifest):
        self.folder = output / "prepared" / name
        self.spec = manifest["cohorts"][name]
        with (self.folder / "rows.csv").open() as handle:
            self.rows = list(csv.DictReader(handle))
        self.centres = np.asarray([r["centre"] for r in self.rows])
        self.groups = np.asarray([r["group"] for r in self.rows])
        self.classes = len(self.spec["classes"])
        self._features = {}

    def features(self, model):
        if model not in self._features:
            self._features[model] = np.load(self.folder / f"{model}.npy", mmap_mode="r")
        return self._features[model]

    def split(self, plan):
        with np.load(self.folder / "splits" / f"{plan['key']}.npz", allow_pickle=False) as handle:
            return {name: handle[name] for name in handle.files}

    def label_values(self, allowed_rows, forbidden_centres=()):
        """Only return labels explicitly permitted for this algorithm stage.

        Prediction calls this with the target centre forbidden and final source
        ID rows absent. The final target centre's label file is never decoded.
        """
        allowed_rows = np.asarray(allowed_rows, dtype=np.int64)
        allowed_centres = np.unique(self.centres[allowed_rows])
        if set(allowed_centres) & set(forbidden_centres):
            raise PermissionError("Attempted access to final target biological labels")
        result = np.full(len(self.rows), -1, dtype=np.int64)
        for centre in allowed_centres:
            with np.load(
                self.folder / "labels" / f"{token(centre)}.npz", allow_pickle=False
            ) as handle:
                indices, values = handle["indices"], handle["y"]
                keep = np.isin(indices, allowed_rows)
                result[indices[keep]] = values[keep]
        if np.any(result[allowed_rows] < 0):
            raise ValueError("Requested development labels are missing")
        return result
