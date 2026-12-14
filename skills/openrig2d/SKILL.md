---
name: openrig2d
description: 使用 OpenRig2D 纯开源引擎（零 Live2D 依赖、GPLv3）将分层 2D 角色 PNG 自动质检、三角剖分、打包 4096 图集并绑骨编译为 WebGL2 实时驱动模型（.op2d，含 MediaPipe 面捕与 OBS 透明源）及 Inochi2D（.inx/.inp）。当用户需要自动绑骨 2D 虚拟主播立绘、排查图层毛边/断层、配置多套换装与 2D 骨骼蒙皮（LBS）、或渲染展示视频时触发。
---

# OpenRig2D 自动绑骨与实时驱动技能

## 核心原则
1. **先质检再编译**：默认严格执行 Gate 0..7 像素与 manifest 校验，禁止绕过报错强行出包。
2. **数据与引擎解耦**：角色坐标、头骨枢轴、换装、配饰与混合模式全部通过轻量化 `character_rig_config.json` 配置（参考 `configs/humanoid_104_default.json`），不硬编码角色私有路径。
3. **增量与原子发布**：纯换色优先 `--mode textures`（Alpha 轮廓指纹未变自动复用网格，轮廓改动自动升级全量）；改表情/动作使用 `--mode expressions`。

## 标准命令清单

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

## 输入目录契约
`<分层目录>/manifest.json` 需包含 `canvas: {width, height}` 及 `layers` 数组，每项字段：`id`, `name`, `path`, `draw_order`, `pixel_size: [w, h]`, `rect: {left, top, width, height}`，可选 `clip_to`（遮罩图层 ID）。

## 修改代码后的强制验收
每次改动引擎代码后，必须运行全套回归与净室测试并全部通过：
```bash
python tests/test_openrig2d.py
```
