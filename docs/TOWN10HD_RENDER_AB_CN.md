# Town10HD 遮挡渲染对照

[English version](TOWN10HD_RENDER_AB.md)

## 复跑

仓库根目录确保 `raw_data/` 存在，用同一GPU顺序运行两次正式质检。每次用新目录和独占服务。固定Town10HD_Opt西向场景、主体、路线、种子、天气、Epic画质、每像素64次采样和鱼眼阻塞回读。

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

`--launch-server` 默认加载三项修正，对照用 `stock`。保存独立目录的 `Saved/Config/Linux/Engine.ini`、启动参数和SHA-256。`external` 由启动者管理。批次续录校验渲染哈希。

## 判据

- 各段六对鱼眼及实例相机和HSS连续解码480帧，步长0.05 s。核主体、车况、轨迹及世界对象。逐帧唯一匹配，偏差≤1 µs。自车≥10 m，一辆背景车≥5 m，两名受控行人过街。
- 前和左前各目标取九点，按最近像素中心发射。`visibility_rays.jsonl` 存65 m内采样像素、类别、命中坐标及是否在框内。当前目标框内同类命中≥2条算可见。
- 遮挡前锁码。命中像素多数同类同码，≥5像素且≥80%在投影框内，累计三帧。全遮须连续≥3帧，≥3条有效射线均被车挡，全图无原码。
- 同机位几何重现首帧框内≥1命中像素带原码，无宽限。每段车、人事件各至少一起，按目标、机位和从零开始的步号对照，成败均报。`reappearance_frames.csv` 分记绝对帧、轮廓、几何、不确定及视野外。HSS转世界系计框内点，去底部18 cm，允许零点。

## 2026-12-06 实录

CARLA 1.0 Linux Shipping，RTX 4090，ClearNoon，种子42。[配置SHA-256](#evidence-1) `cfc164c2f8c83b3ae1ed73fa8c0479c58223b012f2919b55ca6fe32d5dacf8a4`。

[预检](#evidence-2)两人入镜已被挡，增加两人逆向过街以便遮挡前锁码。Tesla停在厢车后。世界ID与16位实例码逐段独立绑定。

| 核验 | [默认](#evidence-3) | [修正](#evidence-4) |
| --- | --- | --- |
| 帧（跨23.95 s） | 7104–7583 | 7514–7993 |
| 边界3像素内均值 | 91.37%–96.53% | 91.35%–96.55% |

[两组](#evidence-5)各解码鱼眼2880、实例2880、HSS 480，共12,480条。13路对齐，偏差0 s，各机位边界误差中位数0.955 px。自车、轿车、SUV走52.17/89.26/124.83 m。四人过街。五辆具名车和四人跨段轨迹、车况与世界位置误差均0 m。

| 目标/机位 | ID/码 | 全遮帧 | 几何首帧[默认](#evidence-6)/[修正](#evidence-7) | 轮廓/几何步号 | 像素/HSS | 同码命中 |
| --- | --- | ---: | --- | --- | --- | ---: |
| Tesla左前 | 53/1931 | 62 | 7327/7737 | 218/223 | 4533/412 | 2 |
| return_02左前 | 75/2241 | 92 | 7321/7731 | 217/217 | 176/78 | 8 |
| return_02前 | 75/2241 | 52 | 7297/7707 | 191/193 | 243/0 | 5 |

Epic两组均首帧同码，两次轮廓先现，前视HSS文件完整。[Low固定机位](CONTROLLED_TARGETS_CN.md#同类双车遮挡)默认曾延迟一帧，修正后两次通过。

- [默认](#evidence-8)及[修正](#evidence-9)副本均检出车1931↔1844、人2241↔2227和帧数帧号不变时HSS偏移+0.05 s。原件哈希不变。
- [另测](#evidence-10)射线后复核世界帧，8080–8082三组参考对齐，39条全解码。

## 本地证据

本地目录 `raw_data/audits/town10-render-LaDZDJ/`，不入库。

- <a name="evidence-1"></a>配置 — `matched-scene.yaml`
- <a name="evidence-2"></a>预检 — `stock/record_2026_1206_0022/reappearance.json`
- <a name="evidence-3"></a>默认 — `matched-stock/record_2026_1206_0033/occlusion_acceptance.json`
- <a name="evidence-4"></a>修正 — `matched-capture/record_2026_1206_0045/occlusion_acceptance.json`
- <a name="evidence-5"></a>对比 — `comparison.json`
- <a name="evidence-6"></a>默认事件 — `matched-stock/record_2026_1206_0033/reappearance_frames.csv`
- <a name="evidence-7"></a>修正事件 — `matched-capture/record_2026_1206_0045/reappearance_frames.csv`
- <a name="evidence-8"></a>默认故障 — `matched-stock/record_2026_1206_0033/negative_controls.json`
- <a name="evidence-9"></a>修正故障 — `matched-capture/record_2026_1206_0045/negative_controls.json`
- <a name="evidence-10"></a>帧检查 — `guard-smoke.json`
