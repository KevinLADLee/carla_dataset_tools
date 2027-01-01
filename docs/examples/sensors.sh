#!/usr/bin/env bash
# Validate a new recording against the exact configuration that produced it.
set -euo pipefail
source docs/examples/common.sh

case "${1:-}" in
    all)
        out=$(new_run all-sensors)
        py tests/smoke_all_sensors.py --output "$out/capture"
        run=$(take "$out/capture")
        py tests/smoke_all_sensors.py --verify-only "$run" > "$out/replay.json"
        echo "Offline report: $out/replay.json"
        config=tests/fixtures/all_sensors.yaml
        ;;
    sample|surround)
        out=$(new_run "sensors-$1")
        config=config/examples/capture.yaml
        if [[ $1 == surround ]]; then
            config=config/profiles/surround_demo.yaml
        fi
        capture "$config" "$out" 3700
        run=$(take "$out")
        ;;
    *) echo "Usage: bash $0 {all|sample|surround}" >&2; exit 2 ;;
esac

py tests/validate_sensor_recording.py "$run" --config "$config"
if [[ $1 == surround ]]; then
    py tests/validate_surround_recording.py "$run" > "$out/surround_acceptance.json"
    echo "Surround report: $out/surround_acceptance.json"
fi
printf 'Check these files offline: uv run tests/test_sensor_data_format.py --data-dir %q -v\n' "$run"
