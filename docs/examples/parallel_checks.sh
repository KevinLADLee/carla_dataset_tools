#!/usr/bin/env bash
# Reuse a trusted S2 batch or freeze the same 100 requests without launching CARLA.
set -euo pipefail
source docs/examples/common.sh

case "${1:-}:$#" in
    architecture:[12]|compare:[123]|post-refactor:[12]) ;;
    *) echo "Usage: bash $0 {architecture|compare|post-refactor} [S2_BATCH] [SERIAL_CHECKOUT for compare only]" >&2; exit 2 ;;
esac
out=$(new_run "s2-$1")
plan=${2:-"$out/plan"}
if [[ $# == 1 ]]; then
    py - "$out" <<'PY'
from pathlib import Path
import sys

from batch import BatchOptions
from batch.runtime import exclusive
from core.batch_plan import open_plan
from tests.smoke_capture_batch import requests

root = Path(sys.argv[1])
plan = root / "plan"
plan.mkdir()
with exclusive(plan, BatchOptions(ports=(3670, 3680))):
    open_plan(plan, requests(root / "configs", 25))
PY
fi

check_mode() {
    local mode=$1
    shift
    py tests/smoke_parallel_batch.py "$mode" "$plan" "$out/$mode" --port 3670 "$@"
    py tests/validate_parallel_batch.py "$out/$mode"
}

if [[ $1 == architecture ]]; then
    py tests/smoke_capture_batch.py "$out/serial" --per-cell 2 --port 3670
elif [[ $1 == compare ]]; then
    check_mode single --code-root "${3:-.}"
fi
check_mode probe
if [[ $1 == compare ]]; then
    check_mode parallel
    py tests/compare_parallel_batch.py "$out/single" "$out/parallel"
elif [[ $1 == post-refactor ]]; then
    check_mode parallel
    py tools/town10hd_batch.py "$out/town" --port 3690 --reappearance --stage capture
    py tools/town10hd_batch.py "$out/town" --port 3690 --reappearance --stage audit
    py tools/verify_recording.py "$out/town" --batch --workers 3
    west=$(take "$out/town/west_avenue")
    py tests/check_reappearance_faults.py "$west"
fi
