# CARLA 1.0 development workflow

This branch supports **CARLA 1.0 only**. Use the release package, its matching Python wheel and live server results to confirm API, map and sensor behavior. Run the commands below from the `carla_dataset_tools` repository root. See the [migration checklist](TODO.md) for current tasks and recording baselines.

Write agent instructions, skill descriptions and default project documentation in English. Use the `_CN.md` suffix for Chinese editions. Keep replies to users in their preferred language.

## Local environment

The CARLA release and this repository are separate installations in the same workspace. Activate the existing virtual environment and locate the release package.

```sh
source .venv/bin/activate
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
```

For a local capture, run `.venv/bin/python data_recorder.py --profile pedestrian_occlusion --launch-server`. The recorder starts a dedicated server, saves its render settings and `Engine.ini` in the recording directory and shuts the server down when the run ends. The batch CLI also accepts `--launch-server`.

For a server you manage yourself, install the same render settings in a separate user directory before starting it.

```sh
render_dir=$(mktemp -d)
install -D config/rendering/visibility.ini "$render_dir/Saved/Config/Linux/Engine.ini"
"$CARLA_ROOT/CarlaUnreal.sh" -RenderOffScreen -quality-level=Epic "-UserDir=$render_dir" \
  '-ExecCmds=r.PathTracing.MaxFramePassCount 64,carla.RTLens.SyncModeBlockingReadback 1'
```

In another terminal with the virtual environment active, check the client and server versions and list the available maps.

```sh
python - <<'PY'
import carla
client = carla.Client("127.0.0.1", 2000)
client.set_timeout(15)
print(client.get_client_version(), client.get_server_version())
print(sorted(client.get_available_maps()))
PY
```

### First-time setup on Linux x86_64

For a new workspace with the same directory layout, install the CPython 3.12 wheel from the release package. Install the additional maps once per freshly extracted server. Use `inspect` to check an existing installation.

```sh
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
  "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
python3 "$CARLA_ROOT/Tools/carla_pack.py" install ../AdditionalMaps_1.0.tar.gz --server "$CARLA_ROOT"
python3 "$CARLA_ROOT/Tools/carla_pack.py" inspect "$CARLA_ROOT/CarlaUnreal/Packs/AdditionalMaps" --server "$CARLA_ROOT"
```

## Development and verification with GitNexus

1. Run `gitnexus analyze` on the current branch. Use `gitnexus status` to confirm the indexed commit. The local index includes tests and route examples.
2. Use `query` to find entry points, `context` to inspect callers and `impact` to identify affected upstream paths. For sensor blueprint changes, start with the batch spawn path.

   ```sh
   gitnexus query -r carla_dataset_tools "prepare_spawn_commands create_sensor_spawn_command"
   gitnexus context -r carla_dataset_tools setting_world_and_actors -f recorder/session.py
   gitnexus impact -r carla_dataset_tools create_sensor_spawn_command -f recorder/actor_factory.py --direction upstream --depth 3
   ```

3. Run the unit tests. For changes to maps, blueprints, synchronization or labels, also run the corresponding live checks in [TODO.md](TODO.md). Verify C++ bindings and runtime blueprints with the installed wheel and a running server.
4. Before committing, use `detect-changes` to review the affected paths. After committing, refresh the index and compare the migration branch with `dev`.

   ```sh
   .venv/bin/python -m unittest discover -s tests
   gitnexus detect-changes -r carla_dataset_tools --scope all
   # After the local commit
   gitnexus analyze
   gitnexus detect-changes -r carla_dataset_tools --scope compare --base-ref dev
   ```

The [project configuration](.codex/config.toml) runs `gitnexus mcp` from the local `PATH` when Codex opens this repository as a trusted project. You can also use the CLI directly. See the [Codex MCP configuration guide](https://developers.openai.com/codex/mcp).
