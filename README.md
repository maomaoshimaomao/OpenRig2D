# OpenRig2D

> **纯开源（GPL v3）· 零 Live2D 依赖 · 全平台（Windows / macOS / Linux）二次元角色自动绑骨与 2D / 3D 混合实时驱动引擎**

[![CI](https://img.shields.io/badge/CI-Windows%20%7C%20macOS%20%7C%20Linux-2563eb)](#测试与验证)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-10b981.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](#快速安装与上手)
[![Agent Ready](https://img.shields.io/badge/AI%20Agent-SKILL.md%20Ready-7c3aed)](#ai-agent-接入与安装)

![OpenRig2D 实机渲染效果展示](assets/showcase_preview.jpg)

OpenRig2D 提供**三大完全开源、零闭源 SDK 依赖的实现路径**，覆盖从传统 2D 立绘皮套、3D 无脸素体 + 2D 五官投影到原生程序化 3D 二次元角色（形态键 + 实时物理骨）的全部虚拟形象场景，且均原生支持 **MediaPipe 60fps 摄像头面捕** 与 **OBS / B站直播姬透明浏览器源（`obs=1` 无需绿幕）**：

| 实现路径 | 输入资产 | 运行形态与核心优势 | 适用场景 |
|---|---|---|---|
| **路径一：纯 2D 伪 3D 骨架路径**<br>（Pure-2D Procedural Rig） | 分层角色立绘<br>（`manifest.json` + RGBA PNG） | `.op2d` WebGL2 工作台（`index.html`）+ Inochi2D `.inx/.inp`；3 秒编译、100% 还原原画笔触、多套换装、支持 AI 首尾帧过渡精灵图 | 传统 2D 虚拟主播、强原画质感、轻量低算力直播 |
| **路径二：Euclid-3D 混合路径**<br>（3D 无脸素体 + 2D 五官实时投影） | 无脸绑骨 3D 素体（`.glb`）+<br>`--face-only` 2D 五官层 | `euclid3d.html` 3D/2D 融合工作台；**真 360° 自由旋转与全身骨骼动画** + 手绘 2D 眼嘴表情、双轴视角畸变校正、3D 刘海实时投影与**标准 / 星铁风格一键切换** | 360° 大幅动作演出、3D 全身互动、兼得二次元手绘表情与 3D 立体结构 |
| **路径三：Native 3D 二次元原生路径**<br>（Blender 程序化 3D + 形态键 + 实时物理骨） | 含 Blendshapes 与物理骨链的 3D 二次元模型（`.glb`） | `euclid3d.html?mode=native3d`；**原生 3D 形态键表情 + 3D 眼球视线 + 8 组阻尼弹簧物理骨（双马尾/兽耳/长尾/刘海）**、浅蓝白棚景/深色/透明三态背景、五官分区克制描边与错峰转头演出 | 高精度全 3D 二次元偶像、原生 3D 立体五官与真物理摆动直播 |

---

## 两大路径核心特性

### 路径一：纯 2D 自动绑骨与实时驱动
- **3 秒全自动编译**：Gate 0..7 像素质检 + Alpha 轮廓指纹增量构建 + 自适应三角剖分 + 4096 去白边图集打包。
- **2D 骨骼线性混合蒙皮（LBS）+ 5×5（25 态）体积头骨**：手臂关节 C² 平滑弯曲、刚性圆柱颈部防拉伸、5 层发壳物理、双丘软体胸部果冻与防抖归一化阻尼摆。
- **双格式开源输出**：`.op2d`（免安装 WebGL2 工作台）与 **Inochi2D（`.inx` / `.inp`）** 二进制烘焙导出。
- **混合 AI 首尾帧过渡（Hybrid Transition Clips）**：跨透视/大幅换姿（如垂手 ↔ 举手、换装）支持导出对齐绿幕首尾帧、导入 Veo / Pollo / Kling 生成的过渡视频并自动去背打包为轻量 WebP 精灵图，在 WebGL2 中正/倒播无缝衔接实时面捕。

### 路径二：Euclid-3D（3D 无脸素体 + 2D 五官实时投影）
- **无脸 3D 素体管线**：支持直接载入原生无脸四视图生成的绑骨 `.glb`，或通过 `strip-face-3d` 自动剥离现有 3D 模型面部并生成 `.meta.json` 校准锚点。
- **高清 2D 五官实时投影（`--face-only`）**：仅编译眼/眉/嘴/腮红与二次元解剖结构层（支持 2× 高清五官画布与自动眨眼锚点校准），以 **`1536²` + 16× 各向异性过滤** 零接缝投射到 3D 脸壳，并内置 **Yaw + Pitch 双轴视角畸变补偿**（抬头/俯拍/侧脸不扁不裂）。
- **双渲染管线实时 A/B 对比（`&style=starrail` / `&style=standard`）**：
  - **标准柔和版**：3D 刘海实时投影（`PCFSoftShadowMap 2048²`）+ 暖桃柔和赛璐璐。
  - **星铁风格优化版**：512² 程序化面部 SDF 二次元切影（随主光角度实时扫过鼻影与脸颊明暗）、暖珊瑚次表面过渡带、发丝天使环丝绸高光、柔化菲涅尔边缘光与贴图染色彩色描边，附带主光角度实时滑块。
- **3D 骨骼动作与实时面捕融合**：原生播放 GLB 内置 `AnimationMixer` 骨骼动作库，也支持手动调骨与 MediaPipe 摄像头 60fps 实时驱动 3D 头身 + 2D 五官。

---

## 快速安装与上手

```bash
git clone https://github.com/maomaoshimaomao/OpenRig2D.git
cd OpenRig2D
pip install -r requirements.txt
```

### 路径一：纯 2D 模型编译与启动
```bash
# 1. 生成内置测试角色并跑通完整链路（.op2d + .inx + 诊断图，耗时 < 1 秒）
python -m openrig2d.cli demo --out builds/demo

# 2. 启动本地 WebGL2 工作台（含摄像头面捕、中文控制面板与 OBS 透明模式）
python -m openrig2d.cli serve --model builds/demo/model --port 8765

# 3. 编译自己的分层立绘（支持 --mode qa | textures | expressions | full）
python -m openrig2d.cli build --layers 你的分层目录 --config configs/humanoid_104_default.json --out builds/my_char

# 4. 导出 Inochi2D (.inx) / 渲染诊断图 / 渲染 1080p60 视频（视频需 ffmpeg + moderngl）
python -m openrig2d.cli export-inx   --model builds/my_char --out outputs/my_char.inx
python -m openrig2d.cli diagnose     --model builds/my_char --out outputs/diagnostic.png
python -m openrig2d.cli render-video --model builds/my_char --out outputs/showcase_1080p60.mp4

# 5. 混合 AI 首尾帧过渡动画（导出绿幕首尾帧 -> AI 视频去背导入为 WebP 精灵图）
python -m openrig2d.cli export-keyframes  --model builds/my_char --param ParamArmPose --from-val 0 --to-val 1 --out outputs/kfs
python -m openrig2d.cli import-transition --model builds/my_char --video outputs/ai_clip.mp4 --name ArmRaiseR --param ParamArmPose --from-val 0 --to-val 1
```

### 路径二：Euclid-3D 混合模型编译与启动
```bash
# 1. 仅编译 2D 五官层（支持 2x 高清画布，自动生成 face_projection 校准参数）
python -m openrig2d.cli build --layers 你的五官分层目录 --config 你的配置.json --out builds/my_face --face-only

# 2. （可选）如果 3D 素体自带旧五官，可自动剥离生成无脸素体与 .meta.json 校准文件
python -m openrig2d.cli strip-face-3d --glb source_char.glb --out builds/my_3d/char_faceless.glb

# 3. 启动 Euclid-3D 融合工作台（支持 &style=starrail 或 &style=standard，以及 &obs=1 透明推流）
python -m openrig2d.cli serve --model builds/my_face --model3d builds/my_3d/char_faceless.glb --port 8790
```

### 路径三：Native 3D 二次元原生模型启动（无需 2D 五官层）
```bash
# 直接载入含 3D 形态键与物理骨链的 .glb（自动启用浅蓝白棚景、阻尼物理骨与五官克制描边）
python -m openrig2d.cli serve --model3d builds/my_3d/character_native3d.glb --port 8791
```

### OBS / B站直播姬透明直播接入
在 OBS 或直播姬中添加 **浏览器源**，填入以下任一地址即可透明背景推流（无需绿幕）：
```text
# 路径一（纯 2D）
http://127.0.0.1:8765/?model=/model/puppet.json&obs=1

# 路径二（Euclid-3D 混合，可追加 &style=starrail 或 &style=standard）
http://127.0.0.1:8790/euclid3d.html?face=/model/puppet.json&glb=/model3d/char_faceless.glb&meta=/model3d/char_faceless.meta.json&style=starrail&obs=1

# 路径三（Native 3D 原生形态键 + 实时物理骨）
http://127.0.0.1:8791/euclid3d.html?glb=/model3d/character_native3d.glb&mode=native3d&obs=1
```

---

## 🤖 AI Agent 接入与安装

本仓库原生提供跨平台 Agent 技能文件 [`skills/openrig2d/SKILL.md`](skills/openrig2d/SKILL.md) 与根目录 [`AGENTS.md`](AGENTS.md)，可直接让 **Antigravity / Claude Code / Codex / Cursor / OpenCode** 接管两条路径的全套质检、绑骨、3D 投影校准、导出与渲染工作流。

### 安装为 Agent Skill（任选一种方式）

```bash
# 方式 1：一行命令自动安装（兼容主流 Agent Skill 目录）
npx skills add maomaoshimaomao/OpenRig2D
```

```bash
# 方式 2：手动复制到对应 Agent 的全局 skills 目录
# 通用（Codex / OpenCode / Antigravity 等）
cp -r skills/openrig2d ~/.agents/skills/openrig2d

# Claude Code
cp -r skills/openrig2d ~/.claude/skills/openrig2d
```

```powershell
# Windows PowerShell 手动安装示例
Copy-Item -Recurse -Force skills\openrig2d "$env:USERPROFILE\.agents\skills\openrig2d"
```

安装后直接在对话中对 Agent 说即可，例如：
- 路径一（纯 2D）：> 「用 openrig2d 技能检查我这个文件夹的分层立绘，修掉毛边后编译成 WebGL2 和 Inochi2D 模型，并启动本地预览。」
- 路径二（Euclid-3D）：> 「用 openrig2d 技能把这份五官层按 `--face-only` 编译，对接我这个无脸 GLB 素体启动 Euclid-3D 星铁光影预览。」

---

## 🧪 测试与验证

项目在 GitHub Actions 上配置了 **Windows / macOS / Linux 三端持续集成矩阵**（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)），每次提交自动执行语法检查与 7 组核心回归测试：

```bash
python -m compileall -q openrig2d tests
python tests/test_openrig2d.py
```

| 测试项 | 覆盖与验证内容 |
|---|---|
| `test_end_to_end_synthetic_and_inochi2d` | 完整链路编译 → 变形位移数值断言 → 离屏渲染非空断言 → `.inx` 二进制头/`TEX_SECT`/PNG 校验 |
| `test_p0_1_strict_qa_gate` | 缺失 PNG、损坏文件、尺寸不匹配、重复 ID 全部严格拦截失败（Fail-Closed） |
| `test_p0_2_atomic_zero_clobber_and_p0_3_alpha_fingerprint` | 失败构建原子回滚零破坏；纯换色自动复用网格，Alpha 轮廓改动自动升级全量重建 |
| `test_anti_jitter_physics_and_webcam_safe_idle` | 校验所有物理链输入权重和 `≤ 100%`、加速度上限与默认待机不抢占摄像头面捕参数 |
| `test_skeletal_skinning_lbs` | 校验 2D 骨骼蒙皮（`SkinDeformer`）顶点权重归一化（和 = `1.0`）与有限值平滑变形 |
| `test_hybrid_transition_pipeline` | 校验首尾帧绿幕导出、AI 视频抠像去溢色导入 WebP 精灵图及离线状态机过渡注册 |
| `test_clean_room_repo_hygiene` | 全仓库自动化扫描，确保零闭源第三方标识、零私人路径与零越权资产 |

---

## 开源协议

本项目基于 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** 开源——允许自由使用、学习与修改，二次分发或衍生作品须同样以 GPL v3 开源。本仓库不含任何第三方闭源组件或私人角色分层/3D 源文件。
