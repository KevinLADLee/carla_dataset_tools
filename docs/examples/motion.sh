#!/usr/bin/env bash
# Use a dedicated server on port 2000. The radar test needs a fresh, empty map.
set -euo pipefail
source docs/examples/common.sh

if [[ $# == 1 && $1 == record ]]; then
    out=$(new_run motion)
    py tools/config_capture.py "$out/three.yaml" --from-config config/profiles/default.yaml --duration 0.3
    py data_recorder.py --config "$out/three.yaml" --output-root "$out/manifest"
    py tests/smoke_motion_flow.py --output-root "$out/flow"
    py tests/smoke_dvs_stimulus.py "$out/dvs"
    py - <<'PY'
import carla

client = carla.Client("127.0.0.1", 2000)
client.set_timeout(90)
client.load_world("Town10HD_Opt")
PY
    py tests/smoke_moving_radar.py "$out/radar" --record
elif [[ $# == 2 && $1 == verify && -d $2 ]]; then
    out=$2
else
    echo "Usage: bash $0 record | verify DIRECTORY" >&2
    exit 2
fi

manifest=$(take "$out/manifest")
flow=$(take "$out/flow")
py tests/smoke_default_manifest.py "$manifest"
py tests/smoke_motion_flow.py --verify "$flow"
py tests/smoke_dvs_stimulus.py "$out/dvs" --check-only
py tests/smoke_moving_radar.py "$out/radar"
printf 'Replay offline: bash docs/examples/motion.sh verify %q\n' "$out"
