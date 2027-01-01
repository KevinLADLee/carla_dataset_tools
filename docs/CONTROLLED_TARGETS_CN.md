# CARLA 1.0 色板、平面、双车遮挡与通信距离验收

[English version](CONTROLLED_TARGETS.md)

## 录制前约定

使用 CARLA 1.0 服务端与配套 wheel，固定仿真步长。逐帧保留世界帧号、仿真时间、传感器原始载荷、有效配置、独立真值和测量结果。密集相机须逐帧到齐，测量与世界时钟之差 ≤1 µs。每项都要能从落盘文件独立重算。以下门槛沿用[相机专表](SENSOR_CAMERAS_CN.md)和[通信专表](SENSOR_LIDAR_NAV_V2X_CN.md)。

| 项目 | 独立参考与通过条件 | 错误对照 |
| --- | --- | --- |
| RGB 色板 | 使用已知红、绿、蓝三块漫反射色板及其几何位置，固定天气、曝光与机位。每块取预先指定、避开边缘的 20×20 像素。预热后至少连续 3 帧，每帧每块的目标通道中位数比另外两个通道的中位数均高 ≥20 个 8 位色阶。 | 交换 R/B 后每帧红板和蓝板均须失败。 |
| 深度平面 | 平面正对光轴，独立几何真值分别为 5 m 和 15 m。每个距离预热后至少连续 3 帧，解码原始 24 位 PNG。中心 20×20 像素的中位深度与光心到平面的距离之差每帧 ≤0.10 m。保存每帧位姿、参考距离和误差。 | 交换 R/B 后两个距离的判定均须失败。 |
| 同类双车遮挡 | 两辆同类小汽车有不同的世界 actor ID。用已知相机和车辆几何独立指定内部 ROI。至少连续 3 帧双车可见、3 帧目标完全遮挡、3 帧重新可见。可见时每辆车的 ROI ≥100 个像素，其中 ≥99% 须为车辆类别 14 和该车实例码，两车实例码不同。完全遮挡期间目标仍在世界快照内，实例图中目标可见像素为 0。前后同一世界 actor 应接回同一实例码，记录所有过渡帧。 | 将另一辆车的码复制给目标，或在重现时交换身份，验收须失败。 |
| V2X 超距 | 分别验证原生 CAM 与自定义协议。固定并导出两端实际生效的距离阈值和无线配置，逐帧用两端世界位姿计算距离。近距 → 超距 → 返回近距，每段至少 20 个同步 tick，每段留足协议发送周期。超距段每帧距离须大于阈值。两次近距均要求双向收到可确认来自对端的消息，超距稳定段应为零。自定义端持续发送含发送方、序号及发送帧的可识别负载，CAM 核对站号。保存跨界首帧、收发日志、回调状态与排空证据，并单列跨界在途包。 | 在超距数据副本中加入一个看似来自对端的有效包必须失败。接收器需要能判别近距未收、跨距漏包与跨界在途，不能只依据空输出文件判定通过。 |

深度解码按红、绿、蓝从低到高组合 24 位整数，再缩放到米。实例码使用 G 低字节、B 高字节，通过几何投影与 Python 世界中的 actor 对应。无线实验验证 `filter_distance` 的距离上限，范围内能否收到报文还取决于接收灵敏度、传播模型与 CAM 发送周期。[官方深度编码](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#depth-camera) · [官方实例编码](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#instance-segmentation-camera) · [官方 V2X 参数](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#v2x-sensors-blueprint-attributes)

## 实录结果

### 色板与深度平面

Town10HD_Opt 中使用三块平坦纸箱面，分别通过 CARLA Python API 赋予纯红、纯绿、纯蓝的漫反射纹理。固定相机从上方拍摄，以几何中心投影选取区域。两台深度相机沿同一光轴正对立方体平面，另用五条世界射线核对参考平面。三台相机均使用本项目的生产写入器。在世界帧 817199–817206 逐帧解码 8 张 RGB 和 16 张深度 PNG。[逐帧颜色、投影位置、深度和通道反例](#evidence-1) · [交换三个原始 PNG 的 R/B 后复核](#evidence-2)

| 测量 | 结果 |
| --- | --- |
| 红、绿、蓝目标通道相对于其余通道的最小优势 | 分别为 87.5、91、85 个色阶，8 帧均达标。红蓝通道互换后，红板与蓝板在每帧均失败。 |
| 5 m 参考平面 | 中心区域中位数 4.999698 m，最大误差 0.303 mm。交换 R/B 后误读为 661.240 m。 |
| 15 m 参考平面 | 中心区域中位数 14.999689 m，最大误差 0.312 mm。交换 R/B 后误读为 22.812 m。 |

### 同类双车遮挡

固定实例相机拍摄两辆 Tesla Model 3，近车横移并完全挡住远车，然后从另一侧移开。每帧保留两车世界快照、相机位姿、预先指定的车身内部区域和世界射线。每轮 17 帧依次覆盖双车可见 4 帧、进入遮挡 2 帧、完全遮挡 5 帧、开始露出 2 帧和两车重新可见 4 帧。实例码在本轮首个可见帧按几何关联，此后用同一码核对。

默认 Low 渲染在第 467101 帧漏画了远车。几何上已露出的 10×10 区域中，中心与四角的射线均命中远车，但整幅实例图中该车为 0 像素，下一帧才出现 1,800 像素。另一次仅通过启动参数 `-ExecCmds` 传入渲染配置，在第 62385 帧重现同样问题。[默认渲染失配](#evidence-3) · [启动参数对照](#evidence-4) · [两种渲染的原始实例掩码对照图](#evidence-5)

在独立 Unreal 用户目录载入三项遮挡剔除配置后，同一轨迹两轮均通过，所有过渡帧参加验收。下表的世界 ID 和实例码按“远车 / 近车”排列。两轮的可见内部区域纯度均为 100%，相机与世界时钟最大差均为 0。将重现首帧 PNG 中的两车实例码互换，或把近车码复制给远车，验收均在该帧失败。此结果覆盖本机 Linux Shipping、Low 及该双车机位，三项设置作为组合验证。[配置模板](../config/rendering/visibility.ini) · [原始 PNG 错误注入](#evidence-6)

| 世界帧 | 世界 ID | 同一轮遮挡前后的实例码 | 完全遮挡 | 再现首帧 |
| --- | --- | --- | --- | --- |
| [78373–78389](#evidence-7) | 25 / 26 | 1606 / 1689 | 连续 5 帧，远车 0 像素 | 78384，远车 1,278 像素 |
| [187987–188003](#evidence-8) | 28 / 29 | 1790 / 1873 | 连续 5 帧，远车 0 像素 | 187998，远车 1,278 像素 |

### V2X 通信距离

Town10HD_Opt 两辆车在同一高度，双方各装一台原生 CAM 和一台自定义收发器。使用 WINNER 传播模型、固定 CAM 周期和零衰落，世界步长 0.1 s。按快照还原双端距离，每段 24 帧。自定义端每帧发送，交替使用文本和含 `0xff,0x00` 的二进制；逐条按站号、发送序号、仿真帧和原始字节核对。下表为每一端收到对方的消息数，两个方向分别核验且计数相同。[逐帧距离与接收账本](#evidence-9)

| 原生距离阈值 | 站间距离 | 每端 CAM | 每端自定义 |
| --- | --- | ---: | ---: |
| 35 m | 34 m，初始近距 | 14 | 24 |
| 35 m | 36 m，超距 | 0 | 0 |
| 35 m | 34 m，返回近距 | 15 | 24 |
| 37 m | 36 m，同一位置阳性对照 | 14 | 24 |

35 m 实录覆盖 1857703–1857774。第 1857727 帧首次超距，此后连续 24 帧四个接收端均无对端消息。回到近距后双向通信恢复。四条原生有序流均收到末帧之后的回调，封闭了接收窗口。自定义包的最大投递延迟为 1 tick，两个跨界点均无前一阶段的自定义包。把一条有效对端 CAM 或一条与发送账本匹配的自定义消息注入超距帧，验收均检出。此前同高、几何传播模型的先导实验未建立近距阳性，距离结论取自有双向阳性的 WINNER 实录。[35 m 主实录](#evidence-10) · [37 m 阳性对照](#evidence-11) · [两类超距错误注入](#evidence-12)

## 复跑

从仓库根目录使用配套虚拟环境。以下命令可在服务端关闭后，对本次完整原始数据重算结果。

```sh
audit=raw_data/audits/controlled-targets-ujoaPu
.venv/bin/python tests/smoke_color_depth.py "$audit/color-depth/take03"
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py "$audit/occlusion/take03"
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py "$audit/occlusion/take04"
.venv/bin/python tests/smoke_v2x_range.py "$audit/v2x/record02" --inject-faults
.venv/bin/python tests/smoke_v2x_range.py "$audit/v2x/widen37"
```

重新实录双车时，从独立用户目录启动带渲染的服务。把版本库中的模板作为启动输入保留，Unreal 退出时可能重写生成目录内的配置。

```sh
render_dir=$(mktemp -d)
install -D config/rendering/visibility.ini "$render_dir/Saved/Config/Linux/Engine.ini"
../CARLA_1.0/Carla-1.0-Linux-Shipping/CarlaUnreal.sh -RenderOffScreen -quality-level=Low -nosound -carla-rpc-port=3060 "-UserDir=$render_dir"
```

在另一个终端运行下列命令。每个输出目录须为新目录。`--port` 指向实验独占的服务，按顺序复跑时可共用同一端口。相机需要启用渲染，V2X 可用独立无渲染服务。

```sh
.venv/bin/python tests/smoke_vehicle_instance_occlusion.py raw_data/repeat-occlusion --record --port 3060
.venv/bin/python tests/smoke_color_depth.py raw_data/repeat-color-depth --record --port 3040
.venv/bin/python tests/smoke_v2x_range.py raw_data/repeat-v2x-35 --record --inject-faults --port 3080
.venv/bin/python tests/smoke_v2x_range.py raw_data/repeat-v2x-37 --record --widen-range --port 3080
```

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>逐帧颜色、投影位置、深度和通道反例 — `raw_data/audits/controlled-targets-ujoaPu/color-depth/take03/acceptance.json`
- <a name="evidence-2"></a>交换三个原始 PNG 的 R/B 后复核 — `raw_data/audits/controlled-targets-ujoaPu/color-depth/negative_png_controls.json`
- <a name="evidence-3"></a>默认渲染失配 — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take01/failure.json`
- <a name="evidence-4"></a>启动参数对照 — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take02/failure.json`
- <a name="evidence-5"></a>两种渲染的原始实例掩码对照图 — `raw_data/audits/controlled-targets-ujoaPu/occlusion/reappearance-comparison.png`
- <a name="evidence-6"></a>原始 PNG 错误注入 — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take03/raw_negative_controls.json`
- <a name="evidence-7"></a>78373–78389 — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take03/acceptance.json`
- <a name="evidence-8"></a>187987–188003 — `raw_data/audits/controlled-targets-ujoaPu/occlusion/take04/acceptance.json`
- <a name="evidence-9"></a>逐帧距离与接收账本 — `raw_data/audits/controlled-targets-ujoaPu/v2x/record02/measurements.csv`
- <a name="evidence-10"></a>35 m 主实录 — `raw_data/audits/controlled-targets-ujoaPu/v2x/record02/acceptance.json`
- <a name="evidence-11"></a>37 m 阳性对照 — `raw_data/audits/controlled-targets-ujoaPu/v2x/widen37/acceptance.json`
- <a name="evidence-12"></a>两类超距错误注入 — `raw_data/audits/controlled-targets-ujoaPu/v2x/record02/negative_controls.json`
