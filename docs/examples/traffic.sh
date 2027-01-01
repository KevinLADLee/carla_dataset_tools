#!/usr/bin/env bash
# Record and verify a fresh Town10HD scene with optional traffic checks.
set -euo pipefail
source docs/examples/common.sh

case "$*" in
    flow|tracks|probes) config=config/examples/town10hd_flow.yaml ;;
    population|seeds) config=config/examples/town10hd_population.yaml ;;
    *) echo "Usage: bash $0 {flow|tracks|probes|population|seeds}" >&2; exit 2 ;;
esac

py tools/config_validate.py "$config"
out=$(new_run "traffic-$1")

if [[ $1 == probes ]]; then
    py tools/occlusion_qa.py record --config "$config" --output-root "$out/main" --port 3690
    run=$(take "$out/main")
    py tools/verify_recording.py "$run" --config "$config"
    py tools/occlusion_qa.py audit "$run" --expected-frames 480
    py tests/check_reappearance_faults.py "$run"
    exit 0
fi

capture "$config" "$out/main" 3690
run=$(take "$out/main")
if [[ $1 == tracks ]]; then
    py tools/occlusion_qa.py audit "$run" --tracks-only
elif [[ $1 == seeds ]]; then
    # Change the two explicit population seeds, leaving the global seed untouched.
    py - "$config" "$out" <<'PY'
from pathlib import Path
import sys
import yaml

from config.config_manager import ConfigManager

source, output = map(Path, sys.argv[1:])
scene = yaml.safe_load(source.read_bytes())
scene["recording"]["frame_total"] = 12
manager = ConfigManager()
manager.publish(output / "repeat.yaml", scene)
scene["other_vehicles"]["seed"] = 73
scene["pedestrians"]["seed"] = 131
manager.publish(output / "other.yaml", scene)
PY
    capture "$out/repeat.yaml" "$out/repeat" 3690
    capture "$out/other.yaml" "$out/other" 3690
    repeat=$(take "$out/repeat")
    other=$(take "$out/other")
    py tests/validate_traffic_population.py "$run" "$repeat" "$other" > "$out/report.json"
    echo "Seed comparison: $out/report.json"
fi
