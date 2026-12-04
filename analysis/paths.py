"""Input run directories and the output directory of the statistical analysis.

Paths are read from ``configs/analysis.yaml``; set ``PFM_ANALYSIS_CONFIG`` to use another file.
Relative paths are resolved against the repository root.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ.get("PFM_ANALYSIS_CONFIG", ROOT / "configs/analysis.yaml"))


def _load():
    with open(CONFIG) as handle:
        config = yaml.safe_load(handle)
    return {key: (ROOT / value).resolve() for key, value in config.items()}


_config = _load()
PROBES = _config["probes_run"]  # source-only logistic probes (balanced splits)
HEADS = _config["heads_run"]  # logistic, RBF-SVM and MLP outcomes with all scores
AGGREGATION = _config["aggregation_ablation"]  # SBBM/WBM margin-combination controls
SAMPLING = _config["sampling_ablation"]  # SBBM sample cap and weighting
RESULTS = _config["output"]  # summary tables written by analysis.summaries
STATS = RESULTS / "stats"  # statistical results
FINAL = STATS / "final"
