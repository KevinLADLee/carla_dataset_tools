#!/usr/bin/env bash
# Record and verify one scene, then apply its specific checks and preview.
set -euo pipefail
source docs/examples/common.sh

case "${1:-}" in
    crossing|occlusion) config="config/profiles/pedestrian_$1.yaml" ;;
    lens) config=config/examples/town10hd_rt_lens.yaml ;;
    *.yaml) config=$1 ;;
    *) echo "Usage: bash docs/examples/scene.sh crossing|occlusion|lens|FILE.yaml" >&2; exit 2 ;;
esac

out=$(new_run scene)
capture "$config" "$out" 3470
run=$(take "$out")
echo "Verified recording: $run"
case "$1" in
    crossing)
        py tests/validate_pedestrian_recording.py "$run"
        py tools/preview_recording.py "$run" --crossing --full
        ;;
    occlusion)
        py tests/validate_occlusion_recording.py "$run"
        py tools/preview_recording.py "$run" --occlusion --full
        ;;
    lens)
        py tools/preview_recording.py "$run" --primary distance_front --secondary instance_front
        ;;
esac
