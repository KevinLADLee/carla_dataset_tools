#!/usr/bin/env bash
# Measure the recorder process during a full simulated hour, then decode all frames.
set -euo pipefail
source docs/examples/common.sh

if [[ $# == 1 && $1 == inspect ]]; then
    read -r -p "Stopped recording directory (contains dataset_info.json): " run
    [[ -n $run ]] || exit 2
    py tools/recover_recording.py "$run"
    printf 'Read-only check: uv run tools/recover_recording.py %q\n' "$run"
    exit 0
fi
if [[ $# != 1 || $1 != record ]]; then
    echo "Usage: bash $0 record|inspect" >&2
    exit 2
fi

out=$(new_run s1)
echo "Follow progress in $out/recording.log"
py tools/capture_metrics.py --output "$out/metrics.json" --data-dir "$out/takes" \
    -- .venv/bin/python -u data_recorder.py --port 3470 --launch-server \
    --config config/examples/long_capture.yaml --output-root "$out/takes" > "$out/recording.log" 2>&1
run=$(take "$out/takes")
py tests/validate_long_capture.py "$run"
