---
name: openrig2d
description: 使用 OpenRig2D 纯开源引擎（零 Live2D 依赖、GPLv3）运行两条虚拟形象生产路径：（1）纯 2D 分层立绘自动质检、三角剖分、4096 图集打包、LBS 绑骨并导出 WebGL2 实时面捕模型（.op2d，支持 OBS 透明源与 AI 首尾帧过渡）及 Inochi2D（.inx/.inp）；（2）Euclid-3D 混合路径，将 2D 高清五官（--face-only）实时投射到无脸 3D 绑骨素体（.glb），支持 360° 视角畸变补偿、3D 刘海投影与标准/星铁风格光影切换。当用户需要自动绑骨 2D 立绘、排查毛边/眨眼/换装、搭建 3D 素体 + 2D 五官混合形象或渲染展示视频时触发。
---

# OpenRig2D 自动绑骨与 2D/3D 混合驱动技能

## 两大实现路径选型
1. **路径一（纯 2D 伪 3D 骨架）**：用户提供完整分层立绘，追求 100% 还原原画笔触、多套换装或导出 Inochi2D → 使用 `build` + `serve`（`index.html`）+ 可选 `export-inx` / `import-transition`。
2. **路径二（Euclid-3D 混合：3D 无脸素体 + 2D 五官投影）**：用户提供 3D 绑骨素体（`.glb`）与五官分层图，追求真 360° 自由视角、全身 3D 动作与手绘 2D 表情兼得 → 使用 `build --face-only` + 可选 `strip-face-3d` + `serve --model3d`（`euclid3d.html`）。

## 核心原则
1. **先质检再编译**：默认严格执行 Gate 0..7 像素与 manifest 校验，禁止绕过报错强行出包。
2. **数据与引擎解耦**：角色坐标、头骨枢轴、换装、配饰与混合模式全部通过轻量化 `character_rig_config.json` 配置（参考 `configs/humanoid_104_default.json`），不硬编码角色私有路径。
3. **增量与原子发布**：纯换色优先 `--mode textures`（Alpha 轮廓指纹未变自动复用网格，轮廓改动自动升级全量）；改表情/动作使用 `--mode expressions`；任意画布倍率（如 2× 高清五官）均由编译器自动校准眨眼锚点。

## 标准命令清单

### 路径一：纯 2D 工作流
```bash
# 1. 一键验证环境（生成内置测试角色 -> .op2d + .inx + 诊断图）
python -m openrig2d.cli demo --out builds/demo

# 2. 编译分层立绘（支持 --mode qa | expressions | textures | full）
python -m openrig2d.cli build \
  --layers <分层目录> \
  --config <character_rig_config.json> \
  --out builds/<角色名> \
  --atlas-size 4096

# 3. 导出 Inochi2D (.inx / .inp)
python -m openrig2d.cli export-inx --model builds/<角色名> --out outputs/<角色名>.inx

# 4. 渲染 8 格视觉诊断图（闭眼、转头、全身、换装）
python -m openrig2d.cli diagnose --model builds/<角色名> --out outputs/diagnostic.png

# 5. 启动本地 WebGL2 工作台（含 MediaPipe 摄像头面捕 + OBS ?obs=1 透明源）
python -m openrig2d.cli serve --model builds/<角色名> --port 8765

# 6. 渲染 1080p 60fps 展示视频（需本机安装 ffmpeg + moderngl）
python -m openrig2d.cli render-video \
  --model builds/<角色名> \
  --out outputs/showcase_1080p60.mp4 \
  --gif outputs/preview.gif

# 7. 混合 AI 首尾帧过渡（导出绿幕首尾帧 -> AI 视频导入抠像打包为 WebP 精灵图；或离线预览合成）
python -m openrig2d.cli export-keyframes  --model builds/<角色名> --param ParamArmPose --from-val 0 --to-val 1 --out outputs/kfs
python -m openrig2d.cli import-transition --model builds/<角色名> --video <ai_clip.mp4> --name ArmRaiseR --param ParamArmPose --from-val 0 --to-val 1
python -m openrig2d.cli synth-transition  --model builds/<角色名> --name ArmRaiseR --param ParamArmPose --from-val 0 --to-val 1
```

### 路径二：Euclid-3D 混合工作流（3D 无脸素体 + 2D 五官投影）
```bash
# 1. 仅编译 2D 五官层（自动写入 face_projection 裁剪与对齐元数据）
python -m openrig2d.cli build \
  --layers <五官分层目录> \
  --config <character_rig_config.json> \
  --out builds/<角色名>_face \
  --face-only

# 2. （可选）剥离已有 3D 模型的旧五官并生成 .meta.json 校准文件
python -m openrig2d.cli strip-face-3d \
  --glb <源素体.glb> \
  --out builds/<角色名>_3d/char_faceless.glb

# 3. 启动 Euclid-3D 工作台（URL 支持 &style=starrail | standard 与 &obs=1 透明源）
python -m openrig2d.cli serve \
  --model builds/<角色名>_face \
  --model3d builds/<角色名>_3d/char_faceless.glb \
  --port 8790
```

## 输入目录契约
`<分层目录>/manifest.json` 需包含 `canvas: {width, height}` 及 `layers` 数组，每项字段：`id`, `name`, `path`, `draw_order`, `pixel_size: [w, h]`, `rect: {left, top, width, height}`，可选 `clip_to`（遮罩图层 ID）。

## 修改代码后的强制验收
每次改动引擎代码后，必须运行全套回归与净室测试并全部通过：
```bash
python -m compileall -q openrig2d tests
python tests/test_openrig2d.py
```
