# CARLA 1.0 迁移开发流程

本分支只支持 CARLA 1.0。API、地图和传感器行为以 1.0 发行包、配套 wheel 和实机结果为准。从 `carla_dataset_tools` 仓库根目录运行以下命令。当前迁移任务和录制基线见 [TODO](TODO.md)。

## 本地环境

本工作区的 CARLA 发行包和数据集工具是同级目录下的独立安装。打开终端后，激活现有环境并定位发行包。

```sh
source .venv/bin/activate
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
```

本机正式采集可直接运行 `.venv/bin/python data_recorder.py --profile pedestrian_occlusion --launch-server`。CLI 将独占服务的渲染参数与 Engine.ini 归档到每个录制目录，结束后关闭服务。批次 CLI 支持相同的 `--launch-server` 选项。手工管理服务时，先在独立用户目录安装同一份配置。

```sh
render_dir=$(mktemp -d)
install -D config/rendering/visibility.ini "$render_dir/Saved/Config/Linux/Engine.ini"
"$CARLA_ROOT/CarlaUnreal.sh" -RenderOffScreen -quality-level=Epic "-UserDir=$render_dir" \
  '-ExecCmds=r.PathTracing.MaxFramePassCount 64,carla.RTLens.SyncModeBlockingReadback 1'
```

```sh
python - <<'PY'
import carla
client = carla.Client("127.0.0.1", 2000)
client.set_timeout(15)
print(client.get_client_version(), client.get_server_version())
print(sorted(client.get_available_maps()))
PY
```

首次在相同布局的 Linux x86_64 工作区重建环境时，使用发行包中的 CPython 3.12 wheel。地图包只需在新解压的服务端上安装一次。已安装的地图包可用 `inspect` 检查。

```sh
export CARLA_ROOT="$(realpath ../CARLA_1.0/Carla-1.0-Linux-Shipping)"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt \
  "$CARLA_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
python3 "$CARLA_ROOT/Tools/carla_pack.py" install ../AdditionalMaps_1.0.tar.gz --server "$CARLA_ROOT"
python3 "$CARLA_ROOT/Tools/carla_pack.py" inspect "$CARLA_ROOT/CarlaUnreal/Packs/AdditionalMaps" --server "$CARLA_ROOT"
```

## 用 GitNexus 开发和验证

1. 在当前分支运行 `gitnexus analyze`，再用 `gitnexus status` 核对提交。项目配置使用本地索引模式。测试目录和路线示例纳入索引。
2. 用 `query` 找入口，`context` 查调用方，`impact` 查改动会影响哪些上游路径。例如，修改传感器蓝图构造时，从批量生成路径开始查。

   ```sh
   gitnexus query -r carla_dataset_tools "prepare_spawn_commands create_sensor_spawn_command"
   gitnexus context -r carla_dataset_tools setting_world_and_actors -f data_recorder.py
   gitnexus impact -r carla_dataset_tools create_sensor_spawn_command -f recorder/actor_factory.py --direction upstream --depth 3
   ```

3. 运行现有单元测试。改动涉及地图、蓝图、同步时序或标签时，按 TODO 中对应任务的验收条件跑真实服务。CARLA 的 C++ 绑定及运行时蓝图需要用安装的 wheel 和服务端核实。
4. 提交前用 `detect-changes` 核对影响范围。提交后刷新索引，比较迁移分支和 `dev`。

   ```sh
   .venv/bin/python -m unittest discover -s tests
   gitnexus detect-changes -r carla_dataset_tools --scope all
   # 本地提交后
   gitnexus analyze
   gitnexus detect-changes -r carla_dataset_tools --scope compare --base-ref dev
   ```

Codex 的项目级配置使用本机 PATH 中的 `gitnexus mcp`。以此仓库作为受信任项目打开时可加载该配置。CLI 命令也可直接运行。[Codex MCP 配置说明](https://developers.openai.com/codex/mcp)
