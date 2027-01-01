# Town10HD 正式采集的遮挡再现实验

[English version](TOWN10HD_RENDER_AB.md)

## 录制前的验收标准

1. 两次均经独立质检工具复用正式录制会话，启动独占的 CARLA 1.0 服务，使用相同的 Town10HD_Opt YAML、随机种子、路线、天气、Epic 画质、阻塞鱼眼回读和 64 次采样。对照使用引擎原有遮挡设置，实验组用独立用户目录加载已验证的三项修正。每次保存启动参数和渲染设置的原文与哈希供追溯。
2. 每段 480 个连续世界帧，固定步长 0.05 秒。自车移动至少 10 米，至少一台背景车移动 5 米，两名行人使用官方控制器过街。逐帧解码六路鱼眼、六路共机位实例相机、HSS，复核世界对象、车辆状态及行人轨迹。每路应有 480 条，缺帧、重复帧、错配均为零，测量与主时钟最大误差 ≤1 微秒。
3. 每段至少有一个车辆和一个行人再现事件。在同一实例机位用动态 actor 的世界位姿和独立视线采样确定可见、连续遮挡至少三帧、再次可见的次序。逐帧保存独立参考、原始实例码与像素数，报告首次重新命中目标的帧和图中同一实例首次出现的帧。参考射线针对目标内部的预定采样点；视场外和几何不能确定的帧另计。图像边缘可能早于有限数量的参考射线露出。
4. 仅用遮挡前的独立几何对应建立 actor 与实例码的关联。修正组在几何已确认可见的再现首帧必须已画出同一实例，禁止用之后的帧补配。两轮按相对帧、目标和机位对照，分别报告失败和成功；默认组出现零延迟也按实报告。交换再现后的实例码或错开单路时间戳，验收应能检出。

在车体左前共机位以及正前方机位，对具名目标内部取固定的九个采样点。以最近像素中心发射物理射线，至少两条命中目标的同类表面且命中点在该 actor 当帧包围盒中，记为几何确认可见。至少三条有效射线均先命中其他车辆才记为几何遮挡；同时输出实例图中是否仍有可见边缘。再现时在投影框内核对旧实例码，并要求至少一条确认命中的射线像素带有该实例码。以遮挡后的第一帧几何确认可见直接判定，不设置延迟宽限。

## 复跑

从仓库根目录运行。此处使用西向移动自车、停靠厢式车、远端 Tesla、背景交通以及两组方向相反的过街行人。反向过街使同一行人在进入遮挡前已有可核对的正面观测。每次使用新的输出目录，两轮依次独占同一张 GPU。

```bash
audit=$(mktemp -d -p raw_data town10-render-XXXXXX)
py=.venv/bin/python
"$py" tests/validate_render_reappearance.py scene "$audit/scene.yaml"
targets=(parked_target crossing_01 crossing_02 return_01 return_02 traffic_sedan traffic_suv)
for mode in stock capture; do
    "$py" tools/occlusion_qa.py record --config "$audit/scene.yaml" --output-root "$audit/$mode" \
        --port 3108 --launch-server "$mode" \
        --visibility-probes ego_vehicle/instance_front_left "${targets[@]}" \
        --visibility-probes ego_vehicle/instance_front "${targets[@]}"
    OPENBLAS_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=2 "$py" tests/validate_occlusion_recording.py "$audit/$mode"/record_*
    "$py" tests/validate_render_reappearance.py audit "$audit/$mode"/record_*
done
"$py" tests/check_reappearance_faults.py "$audit/capture"/record_*
"$py" tests/compare_town_render.py "$audit/stock"/record_* "$audit/capture"/record_* "$audit/comparison.json"
```

`--launch-server` 单独使用时默认采用修正配置。显式传入 `stock` 可以复现对照。服务启动前写入独立用户目录的 `Saved/Config/Linux/Engine.ini`，录制目录保留该文件、启动参数和 SHA-256。连接已运行服务时，清单记为 `external`，其渲染设置由该服务的启动方负责。批次入口的 `--launch-server` 会为每段启动修正服务，并用渲染配置的哈希约束断点续录。

`visibility_rays.jsonl` 逐帧记录 65 米以内选定目标的采样像素、命中语义、命中坐标及是否处在目标包围盒内。`reappearance_frames.csv` 保留未判定帧和视野外的帧。绑定实例时，命中像素须多数同意同一语义和实例码，同时至少 5 个像素及该实例至少 80% 的像素应在当帧投影框内，累计 3 帧后锁定。完整遮挡还要求全图连续至少 3 帧没有此前绑定的实例码。像素首现和几何首现按绝对帧以及相对于录制首帧的 tick（从 0 开始）分别记录。HSS 的目标框点数取当帧 PLY 转到世界坐标后的包围盒计数，排除底部 18 厘米；该值受视场及遮挡影响，零点数可与完整、准时的点云同时出现。

## 本机实录

2026-12-06，CARLA 1.0 Linux Shipping、RTX 4090、Town10HD_Opt、ClearNoon、种子 42。两轮使用同一份采集 YAML，SHA-256 为 `cfc164c2f8c83b3ae1ed73fa8c0479c58223b012f2919b55ca6fe32d5dacf8a4`。世界 actor ID 与 16 位图像实例码分别记录，每轮独立建立对应关系。[采集 YAML](#evidence-1)

机位预检时，原有两名行人在已经被车辆挡住的情况下进入参考机位，无法建立遮挡前的身份。匹配的两组增加了两名逆向过街行人，四人均使用官方控制器。车辆再现目标是厢式车后方的停放 Tesla，背景轿车和 SUV 同时行驶。预检录制单独保留。[原场景预检](#evidence-2)

默认组为 7104–7583，修正组为 7514–7993。各 480 帧，首末时间戳相距 23.95 秒。各解码 2,880 张鱼眼 RGB、2,880 张实例参考和 480 帧 HSS，共 12,480 条原始观测。13 路时钟缺帧、重复、乱序均为 0，传感器和世界轨迹相对主时钟最大误差为 0 秒。六路鱼眼各有 480 帧完成与同机位实例图的语义边界重投影，实际 RGB 边缘距离的中位数均为 0.955 像素，3 像素内的平均比例默认组为 91.37%–96.53%，修正组为 91.35%–96.55%。[默认组完整数据验收](#evidence-3) · [修正组完整数据验收](#evidence-4)

两轮自车各行驶 52.17 米，背景轿车和 SUV 分别行驶 89.26 米和 124.83 米，四名行人全部抵达对侧。按相对 tick 比较，两轮五辆具名车辆和四名行人的世界轨迹最大位置差为 0 米，各轮车辆状态与世界对象的位置误差也为 0 米。[两组对照总表](#evidence-5)

| 目标与实例参考机位 | 世界 ID / 图像实例码 | 最长连续全遮挡帧 | 首次几何确认的绝对帧（默认 / 修正） | 图像首现 tick / 几何首现 tick（两组相同） | 确认帧目标像素 / HSS 框内点（两组相同） |
| --- | --- | ---: | --- | --- | --- |
| Tesla，左前 | 53 / 1931 | 62 | 7327 / 7737 | 218 / 223 | 4,533 / 412 |
| 反向行人 return_02，左前 | 75 / 2241 | 92 | 7321 / 7731 | 217 / 217 | 176 / 78 |
| 同一行人，正前 | 75 / 2241 | 52 | 7297 / 7707 | 191 / 193 | 243 / 0 |

三次再现中，命中目标且图像仍为原实例的参考像素分别为 2、8、5，两组一致。左前行人是最直接的首帧对照，消失 92 帧后，几何和图像在相同的 tick 恢复。其他两次是轮廓边缘先露出。正前行人的首帧 HSS 目标框内没有回波，该帧的完整点云正常到达。[默认逐目标逐帧 CSV](#evidence-6) · [修正逐目标逐帧 CSV](#evidence-7)

本段 Epic 移动场景两组均在几何首帧恢复原实例，三个镜头级事件覆盖两个真实目标。此前的 Low 固定机位双车对照曾复现默认设置延迟一帧，加载本次沿用的配置后通过两轮实录。[Low 受控场景的原始反例与复测](CONTROLLED_TARGETS_CN.md#同类双车遮挡)

两组分别在实录副本中交换再现首帧的两辆车实例码（1931、1844），再交换两名行人实例码（2241、2227）。两次身份错误均定位到对应的相机和绝对帧。另将 HSS 一帧的时间戳增加 0.05 秒，保持帧号及样本总数，时钟检查仍检出异常。原始 PNG 和位姿表的 SHA-256 经复核一致。[默认组错误注入](#evidence-8) · [修正组错误注入](#evidence-9)

正式入口会在物理射线取样后复核世界帧号。使用默认的独占启动选项另录 8080–8082 三帧，三组参考均与主索引对齐，39 条观测全部解码。该回归单独计数。[三帧实录结果](#evidence-10)

## 本地验证资料

以下路径相对于采集机上的仓库根目录。实录数据和生成的报告未纳入 Git。

- <a name="evidence-1"></a>采集 YAML — `raw_data/audits/town10-render-LaDZDJ/matched-scene.yaml`
- <a name="evidence-2"></a>原场景预检 — `raw_data/audits/town10-render-LaDZDJ/stock/record_2026_1206_0022/reappearance.json`
- <a name="evidence-3"></a>默认组完整数据验收 — `raw_data/audits/town10-render-LaDZDJ/matched-stock/record_2026_1206_0033/occlusion_acceptance.json`
- <a name="evidence-4"></a>修正组完整数据验收 — `raw_data/audits/town10-render-LaDZDJ/matched-capture/record_2026_1206_0045/occlusion_acceptance.json`
- <a name="evidence-5"></a>两组对照总表 — `raw_data/audits/town10-render-LaDZDJ/comparison.json`
- <a name="evidence-6"></a>默认逐目标逐帧 CSV — `raw_data/audits/town10-render-LaDZDJ/matched-stock/record_2026_1206_0033/reappearance_frames.csv`
- <a name="evidence-7"></a>修正逐目标逐帧 CSV — `raw_data/audits/town10-render-LaDZDJ/matched-capture/record_2026_1206_0045/reappearance_frames.csv`
- <a name="evidence-8"></a>默认组错误注入 — `raw_data/audits/town10-render-LaDZDJ/matched-stock/record_2026_1206_0033/negative_controls.json`
- <a name="evidence-9"></a>修正组错误注入 — `raw_data/audits/town10-render-LaDZDJ/matched-capture/record_2026_1206_0045/negative_controls.json`
- <a name="evidence-10"></a>三帧实录结果 — `raw_data/audits/town10-render-LaDZDJ/guard-smoke.json`
