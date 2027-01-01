#!/usr/bin/env bash
# Run against a dedicated server on port 2940.
set -euo pipefail
source docs/examples/common.sh

check_lights() {
    local out run labels
    out=$(new_run yolo-lights)
    py tests/record_yolo_traffic_lights.py --port 2940 --output-root "$out" "$@"
    run=$(take "$out")
    py tests/validate_sensor_recording.py "$run"
    py label_tools/yolo_label.py -r "$run" -v junction -c rgb -s semantic
    labels="dataset/${run#"$PWD/raw_data/"}/junction/yolo"
    py tests/validate_yolo_traffic_lights.py "$run" "$labels" --output "$run/evaluation" "$@"
    echo "Results: $run/evaluation/acceptance.json"
}

case "${1:-}" in
    swap) check_lights ;;
    four)
        check_lights --four-state ClearNoon
        check_lights --four-state ClearNight
        ;;
    *) echo "Usage: bash $0 {swap|four}" >&2; exit 2 ;;
esac
