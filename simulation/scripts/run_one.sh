#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 REPLICATE/SYSTEM [extra run_recorded.py arguments]" >&2
  exit 2
fi

task_id="$1"
shift
package_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "$task_id" == */D1 ]]; then
  task_dir="$package_root/dna_only/$task_id"
else
  task_dir="$package_root/tasks/$task_id"
fi

exec python "$package_root/run_recorded.py" --task-id "$task_id" \
  --output-dir "$task_dir/results" "$@"
