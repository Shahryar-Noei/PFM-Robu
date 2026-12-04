"""Run configuration, rooted at the configuration's explicit project directory."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RunConfig:
    root: Path
    dataset: dict
    output: Path
    models_dir: Path
    tissue: dict

    def path(self, value: str) -> Path:
        p = Path(value).expanduser()
        return p.resolve() if p.is_absolute() else (self.root / p).resolve()


def load_config(path: str | Path) -> RunConfig:
    path = Path(path).resolve()
    with path.open() as f:
        data = yaml.safe_load(f)
    allowed = {"root", "dataset", "output", "models_dir", "tissue"}
    if not isinstance(data, dict) or set(data) - allowed:
        raise ValueError(f"Invalid configuration keys; expected {sorted(allowed)}")
    root = (path.parent / data.get("root", "..")).resolve()
    dataset = data["dataset"]
    if dataset.get("kind") not in {"wsi", "pathorob", "plism", "scorpion"}:
        raise ValueError("dataset.kind must be wsi, pathorob, plism, or scorpion")
    if not dataset.get("name"):
        raise ValueError("dataset.name is required")
    tissue = {"thumbnail_size": 2048, "min_tissue": 0.5, "min_brightness": 0}
    overrides = data.get("tissue", {})
    if set(overrides) - set(tissue):
        raise ValueError(f"Unknown tissue options: {set(overrides) - set(tissue)}")
    tissue.update(overrides)
    if not 0 < tissue["min_tissue"] <= 1 or tissue["thumbnail_size"] < 32:
        raise ValueError("min_tissue must be in (0,1]; thumbnail_size must be >=32")
    if not isinstance(tissue["min_brightness"], int) or not 0 <= tissue["min_brightness"] < 255:
        raise ValueError("min_brightness must be an integer in [0,255)")
    return RunConfig(
        root,
        dataset,
        (root / data.get("output", "outputs")).resolve(),
        (root / data.get("models_dir", "Models")).resolve(),
        tissue,
    )
