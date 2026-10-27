#!/usr/bin/env bash
set -euo pipefail

package_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$package_root"

checksum_tmp="INPUT_SHA256SUMS.tmp"
{
  find OpenABC common env inputs scripts -type f \
    ! -name '*.pyc' ! -path '*/__pycache__/*' -print0
  find tasks dna_only -type d -name results -prune -o -type f \
    \( -name start.pdb -o -name system.xml -o -name run.sh \
       -o -name molecule_map.tsv -o -name run_metadata.json \
       -o -name trajectory_frames.json -o -name output.dcd -o -name '*.py' \) -print0
  printf '%s\0' task_manifest.tsv design_matrix.tsv production_runtime.tsv \
    input_manifest.json run_recorded.py
} | LC_ALL=C sort -z | xargs -0 sha256sum > "$checksum_tmp"
mv "$checksum_tmp" INPUT_SHA256SUMS
