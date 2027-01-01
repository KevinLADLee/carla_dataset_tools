#!/usr/bin/env bash
# Run the Town12 handoff, including its intentional fourth-frame timeout.
set -euo pipefail
source docs/examples/common.sh

out=$(new_run handoff)
config=config/examples/capture.yaml
py tools/config_capture.py "$out/alternate.yaml" --seed 17
capture "$config" "$out/first" 3470

expect_failure() {
    local code=0
    py "$@" || code=$?
    if [[ $code != 1 ]]; then
        echo "Expected exit 1 from $1, got $code" >&2
        exit 1
    fi
}

expect_failure tests/inject_sensor_timeout.py --config "$config" --port 3500 \
    --launch-server --output-root "$out/fault"
partial=$(take "$out/fault")
expect_failure tools/verify_recording.py "$partial" --config "$config" > "$out/fault.json"
py - "$out/fault.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as report:
    result = json.load(report)
if result["status"] != "partial" or result["verified_frame_groups"] != 3:
    raise SystemExit(f"Unexpected failure: {result['error']}")
print("Expected partial recording. Three groups verified.")
PY

capture "$config" "$out/retry" 3510
capture "$out/alternate.yaml" "$out/seed17" 3530
first=$(take "$out/first")
retry=$(take "$out/retry")
alternate=$(take "$out/seed17")
py tests/validate_traffic_seed.py "$first" "$retry" "$alternate"
