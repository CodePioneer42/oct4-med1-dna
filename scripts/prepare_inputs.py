#!/usr/bin/env python3
"""Verify the uncompressed structures, systems and figure snapshots in place."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs(root: Path = ROOT) -> dict[str, int]:
    root = root.resolve()
    manifest = json.loads((root / "simulation/input_manifest.json").read_text())
    if manifest["schema"] != "oct4-med1-direct-inputs-v2":
        raise ValueError("Unsupported input manifest")
    for record in manifest["files"]:
        path = (root / record["path"]).resolve()
        path.relative_to(root)
        if not path.is_file():
            raise RuntimeError(f"Missing input file: {record['path']}; obtain a complete checkout")
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise RuntimeError(f"Input differs from this release: {record['path']}")
    return {"verified": len(manifest["files"])}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(verify_inputs(args.root)))
