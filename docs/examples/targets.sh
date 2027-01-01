#!/usr/bin/env bash
# Reproduce the isolated Low-quality occlusion setup and replay the saved controls.
set -euo pipefail
source docs/examples/common.sh

if [[ $# == 1 && $1 == server ]]; then
    root=${CARLA_ROOT:-"$PWD/../CARLA_1.0/Carla-1.0-Linux-Shipping"}
    render=$(new_run targets-server)
    install -D config/rendering/visibility.ini "$render/Saved/Config/Linux/Engine.ini"
    exec "$root/CarlaUnreal.sh" -RenderOffScreen -quality-level=Low -nosound \
        -carla-rpc-port=3060 "-UserDir=$render"
elif [[ $# == 1 && $1 == record ]]; then
    out=$(new_run targets)
    py tests/smoke_color_depth.py "$out/color" --record --port 3060
    py tests/smoke_vehicle_instance_occlusion.py "$out/first" --record --port 3060
    py tests/smoke_vehicle_instance_occlusion.py "$out/repeat" --record --port 3060
    py tests/smoke_v2x_range.py "$out/35m" --record --port 3060 --inject-faults
    py tests/smoke_v2x_range.py "$out/37m" --record --port 3060 --widen-range
    printf 'Replay offline: bash docs/examples/targets.sh verify %q\n' "$out"
elif [[ $# == 2 && $1 == verify && -d $2 ]]; then
    py tests/smoke_color_depth.py "$2/color"
    py tests/smoke_vehicle_instance_occlusion.py "$2/first"
    py tests/smoke_vehicle_instance_occlusion.py "$2/repeat"
    py tests/smoke_v2x_range.py "$2/35m" --inject-faults
    py tests/smoke_v2x_range.py "$2/37m"
else
    echo "Usage: bash $0 server | record | verify DIRECTORY" >&2
    exit 2
fi
