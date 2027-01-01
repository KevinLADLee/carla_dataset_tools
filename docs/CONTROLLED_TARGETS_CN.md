# CARLA 1.0 受控目标验收

[English version](CONTROLLED_TARGETS.md)

配套服务和 wheel 固定步长，存世界帧、时间、原始载荷、配置、独立真值与测量供离线复算。相机不得缺帧，时差 ≤1 µs。[相机](SENSOR_CAMERAS_CN.md) · [通信](SENSOR_LIDAR_NAV_V2X_CN.md)

## 色板与深度平面

固定曝光、天气、机位。预热后各预设 20×20 像素内区须连续 ≥3 帧达标。漫反射板目标通道中位数比其余两路均高 ≥20 级（8 位）。[24 位深度](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#depth-camera)按 RGB 低位在前换算为米。正对平面中心区域深度中位数与真值之差 ≤0.10 m。交换红蓝须拒红蓝板及两平面。

[Town10HD_Opt 817199–817206](#evidence-1)，正式写入 8 张 RGB 和 16 张深度 PNG。俯拍投影三箱中心，两同轴相机对准立方体面，五射线复核。[PNG 反例](#evidence-2)

| 参考 | 实测 | 红蓝互换 |
| --- | --- | --- |
| 红/绿/蓝 | 最小优势 87.5 / 91 / 85 | 红蓝逐帧失败 |
| 5 m | 4.999698 m，最大误差 0.303 mm | 661.240 m |
| 15 m | 14.999689 m，最大误差 0.312 mm | 22.812 m |

## 同类双车遮挡

固定相机拍两辆 Tesla Model 3。用首帧几何将世界 ID 分别关联到不同[实例码](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#instance-segmentation-camera)（G + 256 × B）。近车横移，双车可见、远车全遮、同码重现各须连续 ≥3 帧。可见内区 ≥100 像素，其中 ≥99% 为类别 14 且码正确。全遮时快照仍有车，图中零像素。存位姿、区域、射线及所有过渡帧。

[默认 Low 第 467101 帧](#evidence-3)露出 10×10 区域中心及四角五射线均命中，远车却从零像素到下帧才有 1,800。仅用 [`-ExecCmds`](#evidence-4) 在 62385 复现。[掩码](#evidence-5)

Linux Shipping Low 独立用户目录载入[三项配置](../config/rendering/visibility.ini)。两轮各 17 帧，可见、入遮、全遮、露出、可见依次 4、2、5、2、4 帧。纯度 100%，零时差。重现首帧[换码或复制](#evidence-6)均被拒。下表按远/近排序。仅验证该机位与组合设置。

| 帧段 | 世界 ID | 稳定实例码 | 重现帧及像素 |
| --- | --- | --- | --- |
| [78373–78389](#evidence-7) | 25 / 26 | 1606 / 1689 | 78384 · 1,278 |
| [187987–188003](#evidence-8) | 28 / 29 | 1790 / 1873 | 187998 · 1,278 |

## V2X 距离

[`filter_distance`](https://carla-ue5.readthedocs.io/en/latest/ref_sensors/#v2x-sensors-blueprint-attributes) 仅设上限，接收还看灵敏度、传播和 CAM 周期。存两端参数，逐帧由位姿算距离。近、远、近每段同步 ≥20 步，覆盖发送周期。两次近距 CAM 和自定义均须双向有包，超限稳定段零包。记跨界帧、在途包、回调及排空，空文件不足为证。

[Town10HD_Opt 逐帧记录](#evidence-9)。等高，WINNER，固定 CAM 周期，零衰落，每段 24 帧，步长 0.1 s。CAM 核对站号，自定义消息逐帧交替文本与二进制（`0xff,0x00`），核发送方、序号、帧及字节。双向计数一致。

| 上限（米） | 间距（米） | 每端 CAM | 每端自定义 |
| --- | --- | ---: | ---: |
| 35 | 34 | 14 | 24 |
| 35 | 36 | 0 | 0 |
| 35 | 34 | 15 | 24 |
| 37 | 36 | 14 | 24 |

[35 m 实录](#evidence-10)覆盖 1857703–1857774，1857727 帧起连续超距 24 帧。四路末帧后均有回调。自定义延迟 ≤1 步，无跨界残包。[37 m 对照](#evidence-11)在 36 m 恢复接收。[超距注入](#evidence-12)的有效 CAM 或与账本匹配的自定义包均检出。几何模型近距无阳性，结论仅据 WINNER。

## 复跑

**终端 1。** 在仓库根目录启动 Low 画质独占服务，预留端口 3060–3062。启动脚本将[可见性设置](../config/rendering/visibility.ini)复制到新的 Unreal 用户目录，保留原始模板。等待地图加载完成。

```sh
bash docs/examples/targets.sh server
```

**终端 2。** 在同一目录依次录制色板和深度目标、两次遮挡场景以及两种 V2X 距离上限。相机需要开启渲染。35 米测试还会在临时副本中注入故障。

```sh
bash docs/examples/targets.sh record
```

每次录制都会在 `raw_data/` 下新建目录，并在 `Replay offline` 后打印对应命令。回到终端 1 按 Ctrl+C 关闭服务，复制该命令即可离线复验全部五项测试。

## 本地证据

采集机目录 `raw_data/audits/controlled-targets-ujoaPu/`，数据和报告均未入库。

- <a name="evidence-1"></a>`color-depth/take03/acceptance.json`
- <a name="evidence-2"></a>`color-depth/negative_png_controls.json`
- <a name="evidence-3"></a>`occlusion/take01/failure.json`
- <a name="evidence-4"></a>`occlusion/take02/failure.json`
- <a name="evidence-5"></a>`occlusion/reappearance-comparison.png`
- <a name="evidence-6"></a>`occlusion/take03/raw_negative_controls.json`
- <a name="evidence-7"></a>`occlusion/take03/acceptance.json`
- <a name="evidence-8"></a>`occlusion/take04/acceptance.json`
- <a name="evidence-9"></a>`v2x/record02/measurements.csv`
- <a name="evidence-10"></a>`v2x/record02/acceptance.json`
- <a name="evidence-11"></a>`v2x/widen37/acceptance.json`
- <a name="evidence-12"></a>`v2x/record02/negative_controls.json`
