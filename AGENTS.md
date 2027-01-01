# CARLA 1.0 development workflow

Target **CARLA 1.0 only**. Confirm APIs, maps, bindings and blueprints with the matching wheel and live server. See the [migration checklist](TODO.md).

Write instructions, skills and default docs in English. Use `_CN.md` for Chinese editions. Reply in the user's preferred language.

## Local environment

From the repository root, [install on Linux x86_64](README.md#install-once) with Python 3.12. Install AdditionalMaps once per server extraction.

```sh
source .venv/bin/activate
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
python3 "$CARLA_ROOT/Tools/carla_pack.py" inspect "$CARLA_ROOT/CarlaUnreal/Packs/AdditionalMaps" --server "$CARLA_ROOT"
```

**Managed capture.** `--launch-server` starts and stops a dedicated server and archives render settings and `Engine.ini`. Batches support it too.

```sh
python data_recorder.py --profile pedestrian_occlusion --launch-server
```

**Self-managed server.** Use a dedicated instance with isolated settings.

```sh
render_dir=$(mktemp -d)
install -D config/rendering/visibility.ini "$render_dir/Saved/Config/Linux/Engine.ini"
"$CARLA_ROOT/CarlaUnreal.sh" -RenderOffScreen -quality-level=Epic "-UserDir=$render_dir" \
  '-ExecCmds=r.PathTracing.MaxFramePassCount 64,carla.RTLens.SyncModeBlockingReadback 1'
```

Check versions and maps in another activated shell.

```sh
python - <<'PY'
import carla
client = carla.Client("127.0.0.1", 2000)
client.set_timeout(15)
print(client.get_client_version(), client.get_server_version())
print(sorted(client.get_available_maps()))
PY
```

## Development and verification with GitNexus

Confirm the indexed commit, including tests and routes. For blueprint changes, trace batch spawning through callers and upstream dependencies.

```sh
gitnexus analyze --index-only
gitnexus status
gitnexus query -r carla_dataset_tools "prepare_spawn_commands create_sensor_spawn_command"
gitnexus context -r carla_dataset_tools setting_world_and_actors -f recorder/session.py
gitnexus impact -r carla_dataset_tools create_sensor_spawn_command -f recorder/actor_factory.py --direction upstream --depth 3
```

Before committing, test and review changes. For maps, blueprints, synchronization or labels, run [live checks](TODO.md) too.

```sh
.venv/bin/python -m unittest discover -s tests
gitnexus detect-changes -r carla_dataset_tools --scope all
```

After committing, refresh and compare with `dev`.

```sh
gitnexus analyze --index-only
gitnexus detect-changes -r carla_dataset_tools --scope compare --base-ref dev
```

In a trusted workspace, [Codex](.codex/config.toml) runs `gitnexus mcp` from `PATH`. [MCP setup](https://developers.openai.com/codex/mcp)
