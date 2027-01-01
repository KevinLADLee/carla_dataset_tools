#!/usr/bin/env bash
# Submit two short requests and print commands bound to this batch.
set -euo pipefail
source docs/examples/common.sh

usage() {
    echo "Usage: bash $0 {serial|parallel} [--external]" >&2
    exit 2
}
(( $# <= 2 )) || usage
[[ $# == 1 || ${2:-} == --external ]] || usage
case "${1:-}" in
    serial) options=(--port 3650) ;;
    parallel) options=(--ports 3670 3680 --start-interval 4) ;;
    *) usage ;;
esac
if [[ ${2:-} != --external ]]; then
    options+=(--launch-server)
elif [[ $1 == serial ]]; then
    options=(--port 2000)
fi

out=$(new_run "s2-$1")
batch="$out/batch"
scene=(--from-config config/examples/long_capture.yaml --duration 0.5)
py tools/config_capture.py "$out/day.yaml" "${scene[@]}" --map Town01_Opt --weather ClearNoon > "$out/day.log"
py tools/config_capture.py "$out/night.yaml" "${scene[@]}" --map Town02_Opt --weather HardRainNight > "$out/night.log"

printf 'Check progress:\n  uv run tools/capture_batch.py %q --status\n' "$batch"
printf 'Resume after interruption:\n  uv run tools/capture_batch.py %q --wait-lock 180\n' "$batch"
printf 'Verify offline:\n  uv run tools/verify_recording.py %q --batch --workers 2\n' "$batch"
py tools/capture_batch.py "$batch" "$out/day.yaml" "$out/night.yaml" "${options[@]}" --max-attempts 2
py tools/verify_recording.py "$batch" --batch --workers 2
