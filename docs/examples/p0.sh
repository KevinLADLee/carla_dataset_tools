#!/usr/bin/env bash
# Run the P0 gates in sequence so each capture releases the GPU before the next.
set -euo pipefail
source docs/examples/common.sh

py -m unittest discover -s tests
out=$(new_run p0)
py tests/smoke_all_sensors.py --output "$out/all" --port 3760
run=$(take "$out/all")
py tests/smoke_all_sensors.py --verify-only "$run"
py tests/smoke_rt_storage.py "$out/town10" --port 3770
run=$(take "$out/town10/takes")
py tools/verify_recording.py "$run"
py tests/smoke_capture_batch.py "$out/queue" --per-cell 2 --port 3780
py tools/verify_recording.py "$out/queue/batch" --batch --workers 2
