#!/usr/bin/env python3
"""Check released file hashes and every uncompressed scientific input."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from prepare_inputs import sha256, verify_inputs

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restored", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    files = 0
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, relative = line.split("  ", 1)
        path = (ROOT / relative).resolve()
        path.relative_to(ROOT)
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Release checksum mismatch: {relative}")
        files += 1
    manifest = json.loads((ROOT / "simulation/input_manifest.json").read_text())
    verified = verify_inputs(ROOT)
    tasks = list((ROOT / "simulation/tasks").glob("*/*/start.pdb"))
    dna_controls = list((ROOT / "simulation/dna_only").glob("*/D1/start.pdb"))
    if len(tasks) != 45 or len(dna_controls) != 3:
        raise RuntimeError("Expected 45 protein tasks and three DNA-only controls")
    if any("-S4" in str(path) for path in (ROOT / "simulation/tasks").glob("*/*")):
        raise RuntimeError("Removed simulation group is still present")
    references = list((ROOT / "reference_figures").rglob("*.pdf"))
    if len(references) != 13:
        raise RuntimeError("Expected all 13 FIG-10-10 reference PDFs")
    print(json.dumps({"release_files_verified": files,
                      "input_files": len(manifest["files"]), "reference_pdfs": len(references),
                      "input_files_verified": verified["verified"], "protein_tasks": len(tasks),
                      "dna_only_controls": len(dna_controls)}))


if __name__ == "__main__":
    main()
