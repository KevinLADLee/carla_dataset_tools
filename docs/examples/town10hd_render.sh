#!/usr/bin/env bash
# Compare stock and corrected rendering on the same westbound scene.
set -euo pipefail
source docs/examples/common.sh

out=$(new_run town10-render)
py tests/validate_render_reappearance.py scene "$out/scene.yaml"
targets=(parked_target crossing_01 crossing_02 return_01 return_02 traffic_sedan traffic_suv)
declare -A runs
for mode in stock capture; do
    py tools/occlusion_qa.py record --config "$out/scene.yaml" --output-root "$out/$mode" \
        --port 3108 --launch-server "$mode" \
        --visibility-probes ego_vehicle/instance_front_left "${targets[@]}" \
        --visibility-probes ego_vehicle/instance_front "${targets[@]}"
    run=$(take "$out/$mode")
    runs[$mode]=$run
    OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2 py tests/validate_occlusion_recording.py "$run"
    py tests/validate_render_reappearance.py audit "$run"
done
py tests/check_reappearance_faults.py "${runs[capture]}"
py tests/compare_town_render.py "${runs[stock]}" "${runs[capture]}" "$out/comparison.json"
echo "Rendering comparison: $out/comparison.json"
