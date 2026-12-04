"""Run metric selection, evaluation, and the unified report with automatic score reuse."""

import argparse
import logging
import traceback
from pathlib import Path

from threadpoolctl import threadpool_limits

from experiments.metric_prediction.artifacts import read_json, stage_lock, write_json

from .evaluation import evaluate
from .reporting import report
from .workflow import check_source, load_config, refresh_camelyon_ri, score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["run", "score", "evaluate", "report", "refresh-camelyon-ri"]
    )
    parser.add_argument("--config", default="configs/experiments/patch_model_selection.yaml")
    parser.add_argument("--run", help="Override the completed parent embedding/probe run")
    parser.add_argument("--selection-run", help="Completed selection run to report or correct")
    parser.add_argument(
        "--reuse-selection-run", help="Optional explicit cache source; normally automatic"
    )
    args = parser.parse_args()
    if args.stage == "refresh-camelyon-ri":
        if not args.selection_run:
            parser.error("refresh-camelyon-ri requires --selection-run")
        previous = read_json(Path(args.selection_run) / "run.json")
        config = previous["config"]
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        with threadpool_limits(limits=config["threads"]):
            output = refresh_camelyon_ri(args.selection_run)
            run = read_json(output / "run.json")
            source = Path(config["input_run"])
            evaluate(
                config,
                output,
                run["identity"],
                run["binding"],
                read_json(source / "prepared.json"),
                read_json(source / "predictions_manifest.json"),
            )
        print(f"Corrected report: {output / 'evaluation/report.md'}")
        return 0
    if args.stage == "report":
        if not args.selection_run:
            parser.error("report requires --selection-run")
        print(report(Path(args.selection_run)))
        return 0
    if args.selection_run:
        parser.error("--selection-run is only used by report")
    config, output, identity, binding, manifest, parent_seal = load_config(
        args.config, args.run, args.reuse_selection_run
    )
    with stage_lock(output, args.stage), threadpool_limits(limits=config["threads"]):
        (output / "logs").mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(output / "logs" / f"{args.stage}.log"),
            ],
        )
        try:
            logging.info("Verifying frozen parent data and predictions: %s", config["input_run"])
            check_source(config, binding, manifest, parent_seal)
            if args.stage in {"run", "score"}:
                result = score(config, output, identity, binding, manifest, parent_seal)
                logging.info(
                    "Sealed %d episodes; target labels were not decoded", len(result["episodes"])
                )
            if args.stage in {"run", "evaluate"}:
                result = evaluate(config, output, identity, binding, manifest, parent_seal)
                logging.info(
                    "Evaluated %d settings, %d criteria",
                    result["settings"],
                    result["criteria_including_random"],
                )
                print(f"Report: {output / 'evaluation/report.md'}")
            failure = output / f"{args.stage}-failure.json"
            if failure.exists():
                failure.unlink()
        except Exception as exc:
            write_json(
                output / f"{args.stage}-failure.json",
                {
                    "error": str(exc),
                    "type": type(exc).__name__,
                    "traceback": traceback.format_exc(),
                },
            )
            logging.exception("Stage failed")
            return 1
        print(f"{args.stage} complete: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
