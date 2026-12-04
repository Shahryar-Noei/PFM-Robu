"""Resumable embeddings aligned exactly to the sealed patch-benchmark rows.

No label files, splits, classifier fits or metric evaluations are decoded/run.
Use --plan for a read-only checkpoint and cache audit, without loading encoders.
"""

import argparse
import csv
import gc
import io
import json
import logging
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import yaml
from PIL import Image

from experiments.benchmark_data import file_hash, verify_bundle
from experiments.metric_prediction.artifacts import stage_lock
from pfm_robu.embeddings.pipeline import software_identity
from pfm_robu.embeddings.storage import (
    append_batch,
    atomic_h5,
    canonical,
    file_identity,
    fingerprint,
)
from pfm_robu.encoders.local import checkpoint_files
from pfm_robu.encoders.profiles import get_profile

LOG = logging.getLogger(__name__)
# Bump ONLY the affected model's version if its embedding/preprocessing behavior
# changes beyond the recorded profile/checkpoint settings. Source-file hashes are
# audit information, not reasons to discard unrelated completed embeddings.
RECIPE_VERSIONS = {
    "uni2-h": 1,
    "phikon-v2": 1,
    "conch-v1.5": 1,
    "h-optimus-0": 1,
    "virchow2": 1,
    "h0-mini": 1,
    "genbio-pathfm": 1,
    "kaiko-vitb8": 1,
    "musk": 1,
    "ctranspath": 1,
}


def cache_identity(job):
    """Feature identity excludes implementation audit hashes and batch sizing.

    Version 1 is also the recipe of the original benchmark runner. This allows
    its completed files/chunks to survive this cache fix without rewriting them.
    Chunk boundaries are independently checked before resuming partial runs.
    """
    identity = {
        k: v
        for k, v in job.items()
        if k
        not in {
            "software",
            "runner_sha256",
            "chunk_size",
        }
    }
    identity.setdefault("recipe_version", 1)
    # Keep the libraries that can change pixels or model math in the identity;
    # installing an unrelated encoder's dependencies must not affect this model.
    dependencies = {"torch", "torchvision", "Pillow"}
    if job["model"] in {"phikon-v2", "genbio-pathfm"}:
        dependencies.add("transformers")
    elif job["model"] != "conch-v1.5":
        dependencies.add("timm")
    versions = job.get("software", {}).get("versions", {})
    identity["runtime_versions"] = {
        name: versions[name] for name in sorted(dependencies) if name in versions
    }
    return identity


def completed_chunk(path, provenance):
    if not path.exists():
        return False
    with h5py.File(path, "r") as handle:
        if not handle.attrs.get("complete", False):
            raise ValueError(f"Incomplete final chunk: {path}")
        saved = json.loads(handle.attrs["provenance"])
        if handle.attrs.get("signature") != fingerprint(saved):
            raise ValueError(f"Chunk provenance signature mismatch: {path}")
        if (
            saved["start"] != provenance["start"]
            or saved["stop"] != provenance["stop"]
            or canonical(cache_identity(saved["job"]))
            != canonical(cache_identity(provenance["job"]))
        ):
            raise ValueError(f"Chunk inputs or recipe changed: {path}; choose a new output")
    return True


def read_rows(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    if [int(r["row"]) for r in rows] != list(range(len(rows))):
        raise ValueError(f"Non-contiguous row indices: {path}")
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty manifest or duplicate sample IDs: {path}")
    return rows


def compatible_legacy(path, profile, files, precision, device):
    """Ignore the old whole-package hash only for explicitly configured caches.

    Source identity and row ID are checked again before reusing each feature.
    Smoke-test, partial, wrong-precision and changed-checkpoint outputs never pass.
    """
    with h5py.File(path, "r") as handle:
        if not handle.attrs.get("complete", False):
            return None
        prov = json.loads(handle.attrs["provenance"])
        if handle.attrs.get("signature") != fingerprint(prov):
            raise ValueError(f"Legacy provenance signature mismatch: {path}")
        expected_encoder = {"files": files, "precision": precision, "device": device}
        ds = prov.get("dataset", {})
        if (
            prov.get("stage") != "embeddings"
            or prov.get("max_tiles") is not None
            or canonical(prov.get("profile")) != canonical(profile.as_dict())
            or prov.get("encoder") != expected_encoder
            or ds.get("kind") != "pathorob"
            or ds.get("tile_policy") != "preserve"
            or ds.get("source_mpp") is not None
        ):
            return None
        if handle["features"].shape != (len(handle["records"]), profile.dim):
            raise ValueError(f"Malformed legacy feature array: {path}")
        sources = prov.get("source", {}).get("files", [])
        if len(sources) != 1:
            return None
        source = Path(sources[0]["path"])
        if not source.is_file() or file_identity(source) != sources[0]:
            raise ValueError(f"Legacy image source changed: {source}")
        return prov


def legacy_index(directory, rows, root, profile, files, precision, device):
    """Return only matching retained rows; biological metadata is never used."""
    locations = {}
    if directory is None:
        return locations
    selected = {r["sample_id"]: i for i, r in enumerate(rows) if r["storage"] == "parquet"}
    if not selected:
        return locations
    for path in sorted(directory.glob("*.h5")):
        prov = compatible_legacy(path, profile, files, precision, device)
        if prov is None:
            continue
        source_path = Path(prov["source"]["files"][0]["path"]).resolve()
        if not any((root / r["path"]).resolve() == source_path for r in rows):
            continue
        with h5py.File(path, "r") as handle:
            records = handle["records"].asstr()[:]
        for position, value in enumerate(records):
            sample_id = json.loads(value)["sample_id"]
            if sample_id not in selected:
                continue
            index = selected[sample_id]
            row = rows[index]
            if (root / row["path"]).resolve() != source_path:
                continue
            if int(row["source_row"]) != position:
                raise ValueError(f"Legacy source row/sample mismatch: {sample_id}")
            if index in locations:
                raise ValueError(f"Ambiguous legacy feature for {sample_id}")
            locations[index] = (path, position)
    return locations


class ImageReader:
    """Thread-local Parquet row-group cache; image files decoded on demand."""

    def __init__(self, root):
        self.root = root
        self.local = threading.local()

    def __call__(self, row):
        path = self.root / row["path"]
        if row["storage"] == "image":
            source = path
        elif row["storage"] == "parquet":
            import pyarrow.parquet as pq

            if not hasattr(self.local, "parquet"):
                self.local.parquet = {}
                self.local.groups = OrderedDict()
            if path not in self.local.parquet:
                parquet = pq.ParquetFile(path)
                ends = np.cumsum(
                    [
                        parquet.metadata.row_group(i).num_rows
                        for i in range(parquet.metadata.num_row_groups)
                    ]
                )
                self.local.parquet[path] = (parquet, ends)
            parquet, ends = self.local.parquet[path]
            position = int(row["source_row"])
            group = int(np.searchsorted(ends, position, side="right"))
            key = (path, group)
            cache = self.local.groups
            if key not in cache:
                cache[key] = parquet.read_row_group(group, columns=["image"]).column(0).to_pylist()
                if len(cache) > 4:
                    cache.popitem(last=False)
            cache.move_to_end(key)
            offset = int(ends[group - 1]) if group else 0
            raw = cache[key][position - offset]
            source = (
                io.BytesIO(raw["bytes"])
                if raw.get("bytes") is not None
                else path.parent / raw["path"]
            )
        else:
            raise ValueError(f"Unsupported storage: {row['storage']}")
        with Image.open(source) as image:
            return image.convert("RGB")


def encode_safe(encoder, tensor):
    """Retry smaller batches after CUDA OOM; never change dtype or truncate rows."""
    import torch

    failed = False
    try:
        return encoder.encode_tensor(tensor)
    except torch.cuda.OutOfMemoryError:
        if len(tensor) == 1:
            raise
        failed = True
    if failed:
        # Release the failed forward's traceback before retrying.
        torch.cuda.empty_cache()
        half = max(1, len(tensor) // 2)
        encoder.batch_size = min(encoder.batch_size, half)
        LOG.warning("GPU OOM: retrying batch size %d, precision unchanged", encoder.batch_size)
        return np.concatenate(
            [encode_safe(encoder, tensor[i : i + half]) for i in range(0, len(tensor), half)]
        )


def read_reused(locations, indices, dim):
    output = {}
    by_file = {}
    for index in indices:
        if index in locations:
            path, position = locations[index]
            by_file.setdefault(path, []).append((index, position))
    for path, pairs in by_file.items():
        pairs.sort(key=lambda pair: pair[1])
        with h5py.File(path, "r") as handle:
            values = handle["features"][[position for _, position in pairs]]
        if values.shape != (len(pairs), dim) or not np.isfinite(values).all():
            raise ValueError(f"Invalid cached embeddings: {path}")
        output.update({index: value for (index, _), value in zip(pairs, values, strict=True)})
    return output


def valid_final(destination, job, rows, dim):
    marker = destination.with_suffix(".json")
    if not marker.exists() or not destination.exists():
        return False
    info = json.loads(marker.read_text())
    saved = info["job"]
    # Accept the original full-job signature and the new feature-only signature,
    # verifying each against its own recorded metadata before compatibility checks.
    if info["signature"] not in {fingerprint(saved), fingerprint(cache_identity(saved))}:
        raise ValueError(f"Final provenance signature mismatch: {destination}")
    if canonical(cache_identity(saved)) != canonical(cache_identity(job)):
        raise ValueError(
            f"Embedding settings or inputs changed: {destination}; choose a new output"
        )
    values = np.load(destination, mmap_mode="r", allow_pickle=False)
    if values.shape != (len(rows), dim) or values.dtype != np.float32:
        raise ValueError(f"Malformed final features: {destination}")
    if info["sha256"] != file_hash(destination):
        raise ValueError(f"Final features were modified: {destination}")
    return True


def make_job(config, root, bundle, task, model, rows, device, software):
    profile = get_profile(model)
    settings = config["models"][model]
    files = [file_identity(path) for path in checkpoint_files(profile, root / config["models_dir"])]
    raw_paths = sorted({root / row["path"] for row in rows})
    job = {
        "bundle": str(bundle),
        "task": task,
        "model": model,
        "recipe_version": RECIPE_VERSIONS[model],
        "rows_sha256": file_hash(bundle / "prepared" / task / "rows.csv"),
        "raw_sources_sha256": fingerprint([file_identity(path) for path in raw_paths]),
        "profile": profile.as_dict(),
        "checkpoint_files": files,
        "precision": settings["precision"],
        "device": device,
        "tile_policy": "preserve",
        "source_mpp": None,
        "software": software,
        "runner_sha256": file_hash(Path(__file__)),
        "chunk_size": config["chunk_size"],
    }
    return profile, settings, files, job


def extract_task(
    config, root, bundle, task, model, rows, device, software, get_encoder, plan=False
):
    profile, settings, files, job = make_job(
        config, root, bundle, task, model, rows, device, software
    )
    output = root / config["output"] / "prepared" / task
    destination = output / f"{model}.npy"
    if valid_final(destination, job, rows, profile.dim):
        LOG.info("SKIP %s / %s: completed and checksum verified", task, model)
        return {"task": task, "model": model, "status": "complete", "rows": len(rows)}
    legacy = config.get("legacy_caches", {}).get(model)
    locations = legacy_index(
        root / legacy if legacy else None,
        rows,
        root,
        profile,
        files,
        settings["precision"],
        device,
    )
    chunks = []
    pending = 0
    reused = 0
    for start in range(0, len(rows), config["chunk_size"]):
        stop = min(start + config["chunk_size"], len(rows))
        path = output / f"{model}.chunks" / f"{start:08d}.h5"
        provenance = {"job": job, "start": start, "stop": stop}
        done = completed_chunk(path, provenance)
        if done:
            with h5py.File(path, "r") as handle:
                if handle["features"].shape != (stop - start, profile.dim):
                    raise ValueError(f"Chunk shape mismatch: {path}")
                expected = [
                    {"row": i, "sample_id": rows[i]["sample_id"]} for i in range(start, stop)
                ]
                if [json.loads(r) for r in handle["records"].asstr()[:]] != expected:
                    raise ValueError(f"Chunk row alignment mismatch: {path}")
        else:
            cached = sum(i in locations for i in range(start, stop))
            reused += cached
            pending += stop - start - cached
        chunks.append((start, stop, path, provenance, done))
    LOG.info(
        "%s / %s: %d rows, %d to extract, %d from legacy, %d chunks complete",
        task,
        model,
        len(rows),
        pending,
        reused,
        sum(c[-1] for c in chunks),
    )
    if plan:
        return {
            "task": task,
            "model": model,
            "status": "planned",
            "rows": len(rows),
            "to_extract": pending,
            "legacy_reused": reused,
        }
    reader = ImageReader(root)
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        for start, stop, path, provenance, done in chunks:
            if done:
                continue
            values = np.empty((stop - start, profile.dim), dtype=np.float32)
            cached = read_reused(locations, range(start, stop), profile.dim)
            for index, value in cached.items():
                values[index - start] = value
            missing = [i for i in range(start, stop) if i not in cached]
            if missing:
                encoder = get_encoder(profile, settings)

                def prepare(index, encoder=encoder):
                    return encoder.prepare_image(reader(rows[index]))

                offset = 0
                while offset < len(missing):
                    import torch

                    indices = missing[offset : offset + encoder.batch_size]
                    tensor = torch.stack(list(pool.map(prepare, indices)))
                    features = encode_safe(encoder, tensor)
                    values[np.asarray(indices) - start] = features
                    offset += len(indices)
            records = [{"row": i, "sample_id": rows[i]["sample_id"]} for i in range(start, stop)]
            with atomic_h5(path, provenance) as handle:
                append_batch(handle, values, records)
            LOG.info("%s / %s: %d/%d rows saved", task, model, stop, len(rows))
    output.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".partial.npy")
    final = np.lib.format.open_memmap(
        temporary, mode="w+", dtype="float32", shape=(len(rows), profile.dim)
    )
    for start, stop, path, _, _ in chunks:
        with h5py.File(path, "r") as handle:
            values = handle["features"][:]
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite chunk: {path}")
        final[start:stop] = values
    final.flush()
    del final
    os.replace(temporary, destination)
    marker = destination.with_suffix(".json")
    temporary_marker = marker.with_suffix(".partial.json")
    temporary_marker.write_text(
        json.dumps(
            {
                "signature": fingerprint(cache_identity(job)),
                "job": job,
                "sha256": file_hash(destination),
                "rows": len(rows),
                "dim": profile.dim,
                "manifest": str(bundle / "prepared" / task / "rows.csv"),
                "legacy_rows": len(locations),
                "legacy_files": [
                    file_identity(p) for p in sorted({p for p, _ in locations.values()})
                ],
            },
            indent=2,
        )
        + "\n"
    )
    os.replace(temporary_marker, marker)
    return {"task": task, "model": model, "status": "written", "rows": len(rows)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/experiments/patch_embeddings.yaml")
    )
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--plan", action="store_true", help="Read-only; never instantiate an encoder"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    path = args.config.resolve()
    config = yaml.safe_load(path.read_text())
    root = (path.parent / config["root"]).resolve()
    bundle = root / config["bundle"]
    manifest = verify_bundle(bundle)
    models = args.models or list(config["models"])
    tasks = args.tasks or config.get("tasks") or list(manifest["cohorts"])
    if set(models) - set(config["models"]) or set(tasks) - set(manifest["cohorts"]):
        parser.error("Unknown configured models or tasks")
    if config["workers"] < 1 or config["chunk_size"] < 1:
        parser.error("workers and chunk_size must be positive")
    for model in models:
        settings = config["models"][model]
        if settings["batch_size"] < 1 or settings["precision"] not in {"fp32", "fp16", "bf16"}:
            parser.error(f"Invalid encoder settings: {model}")
        checkpoint_files(get_profile(model), root / config["models_dir"])
    software = software_identity()
    results = []

    def run_all():
        for model in models:
            encoder = None

            def get_encoder(profile, settings):
                nonlocal encoder
                if encoder is None:
                    from pfm_robu.encoders.local import LocalEncoder

                    LOG.info("Loading %s (%s)", profile.name, settings["precision"])
                    encoder = LocalEncoder(
                        profile, root / config["models_dir"], args.device, settings["precision"]
                    )
                    encoder.batch_size = settings["batch_size"]
                return encoder

            try:
                for task in tasks:
                    rows = read_rows(bundle / "prepared" / task / "rows.csv")
                    results.append(
                        extract_task(
                            config,
                            root,
                            bundle,
                            task,
                            model,
                            rows,
                            args.device,
                            software,
                            get_encoder,
                            args.plan,
                        )
                    )
            finally:
                del encoder
                gc.collect()
                if not args.plan:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    if args.plan:
        run_all()
    else:
        with stage_lock(root / config["output"], "embedding extraction"):
            run_all()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
