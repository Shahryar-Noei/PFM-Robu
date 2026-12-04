"""Fetch and verify the pinned, unmodified MUSK architecture (never weights).

Stored under Models/MUSK/upstream, outside the tracked package. This avoids
installing upstream's training requirements over our CUDA PyTorch environment.
"""

import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path

MUSK_COMMIT = "714b666969c1911e5efe70d991140a21030f4ef3"


def musk_sources(models_dir):
    root = Path(models_dir) / "MUSK" / "upstream"
    marker = root / "source.json"
    if not marker.is_file():
        raise FileNotFoundError(
            "MUSK architecture missing; run python -m pfm_robu.encoders.sources"
        )
    identity = json.loads(marker.read_text())
    if identity.get("commit") != MUSK_COMMIT or not identity.get("files"):
        raise ValueError("Unexpected MUSK architecture revision")
    files = [marker]
    for name, checksum in identity["files"].items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"MUSK source missing or modified: {path}")
        files.append(path)
    return files


def prepare_musk(models_dir):
    root = Path(models_dir) / "MUSK" / "upstream"
    if (root / "source.json").is_file():
        musk_sources(models_dir)
        return
    url = f"https://codeload.github.com/lilab-stanford/MUSK/tar.gz/{MUSK_COMMIT}"
    with urllib.request.urlopen(url, timeout=120) as response:
        data = response.read()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            parts = Path(member.name).parts[1:]
            if not member.isfile() or not parts or ".." in parts:
                continue
            if not (parts[0] == "musk" and parts[-1].endswith(".py")):
                continue
            relative = str(Path(*parts))
            content = archive.extractfile(member).read()
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            files[relative] = hashlib.sha256(content).hexdigest()
    if "musk/modeling.py" not in files:
        raise ValueError("Official MUSK source archive is incomplete")
    marker = root / "source.json"
    marker.write_text(json.dumps({"commit": MUSK_COMMIT, "url": url, "files": files}, indent=2))
    musk_sources(models_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=Path("Models"))
    args = parser.parse_args()
    prepare_musk(args.models_dir)
    print("MUSK architecture ready; no model weights loaded or inference performed.")
