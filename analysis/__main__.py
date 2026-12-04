"""Run the complete statistical analysis in dependency order: ``python -m analysis``.

Each step runs in its own process, as the modules set their output folders at import time.
"""

import subprocess
import sys

STEPS = (
    "summaries",  # summary tables and per-seed outcomes from the pipeline runs
    "endpoints",  # within-setting correlations with the drop endpoints
    "bootstrap",  # hierarchical bootstrap intervals and seed-split reliability
    "selection",  # variance components, selection intervals, Fisher-adjusted comparison
    "variance",  # variance components with a shared seed effect
    "all_scores",  # drop-endpoint intervals for all 39 scores
    "paired_comparisons",  # paired differences between scores
    "drop_checks",  # per-task, held-out-size and alternative-endpoint checks
    "encoder_level",  # encoder-level orderings and regret reduction
    "extra_intervals",  # intervals for source-reference MCC and pooled silhouette retention
    "review",  # additional analyses (validation drop, baselines, subsets, single seed)
)


def main():
    for step in STEPS:
        print(f"== analysis.{step}", flush=True)
        subprocess.run([sys.executable, "-m", f"analysis.{step}"], check=True)


if __name__ == "__main__":
    main()
