# OpenRig2D

> **纯开源（GPL v3）· 零 Live2D 依赖 · 全平台（Windows / macOS / Linux）2D 自动绑骨与实时驱动引擎**

[![CI](https://img.shields.io/badge/CI-Windows%20%7C%20macOS%20%7C%20Linux-2563eb)](#测试与验证)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-10b981.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](#快速安装与上手)
[![Agent Ready](https://img.shields.io/badge/AI%20Agent-SKILL.md%20Ready-7c3aed)](#ai-agent-接入与安装)

![OpenRig2D 实机渲染效果展示](assets/showcase_preview.jpg)

将分层角色立绘（`manifest.json` + RGBA PNG）在 **3 秒内**自动完成像素质检、三角剖分、4096 图集打包与全身绑骨，一步输出两套完全开源的运行形态（**零闭源 SDK、零 Java/JVM、零平台锁死**）：

- **输出 A — `.op2d` 开放格式 + 免安装 WebGL2 工作台**：支持离屏裁剪遮罩、`Normal/Multiply/Add` 混合、**MediaPipe 60fps 摄像头面捕**，以及 **OBS / B站直播姬透明浏览器源**（`?obs=1` 无需绿幕）。
- **输出 B — Inochi2D（`.inx` / `.inp`）标准导出**：直接烘焙网格、遮罩与 2D/1D 参数变形，可用开源 Inochi Creator / Inochi Session 打开或 Spout 推流。
- **核心绑骨技术**：
  - **2D 骨骼线性混合蒙皮（LBS）**：手臂关节 C² 平滑弯曲（零纸片台阶、肩腋锁死不裂、手掌 1:1 刚性零拉伸）。
  - **5×5（25 态）体积头骨 + 刚性圆柱颈部**：中间转角圆润自然、脖子不拉变形，配合 5 层发壳物理、双丘软体胸部果冻与防抖归一化阻尼摆。
  - **内置空间 3×3 自动去白边 + 透明色外扩**：深色与透明直播背景下边缘干净无白雾毛边。
  - **混合 AI 首尾帧过渡（Hybrid Transition Clips）**：大姿态/跨透视切换（如垂手 ↔ 举手、换装）支持导入 Pollo / Veo / Kling 等 AI 首尾帧视频，自动去背打包为单张轻量 WebP 精灵图，在 WebGL2 中正/倒播无缝衔接实时面捕。

---

## 快速安装与上手

```bash
git clone https://github.com/wuyinxslzzsl/OpenRig2D.git
cd OpenRig2D
pip install -r requirements.txt

# 1. 生成内置测试角色并跑通完整链路（.op2d + .inx + 诊断图，耗时 < 1 秒）
python -m openrig2d.cli demo --out builds/demo

# 2. 启动本地 WebGL2 工作台（含摄像头面捕、中文控制面板与 OBS 透明模式）
python -m openrig2d.cli serve --model builds/demo/model --port 8765
```

### 编译自己的分层角色
```bash
# 全量编译（支持增量模式 --mode qa | textures | expressions | full）
python -m openrig2d.cli build --layers 你的分层目录 --config configs/humanoid_104_default.json --out builds/my_char

# 导出 Inochi2D (.inx) / 渲染诊断图 / 渲染 1080p60 展示视频（视频需安装 ffmpeg + moderngl）
python -m openrig2d.cli export-inx   --model builds/my_char --out outputs/my_char.inx
python -m openrig2d.cli diagnose     --model builds/my_char --out outputs/diagnostic.png
python -m openrig2d.cli render-video --model builds/my_char --out outputs/showcase_1080p60.mp4

# 混合 AI 首尾帧过渡动画（先导出像素对齐的绿幕首尾帧 -> 丢进 Veo/Pollo/Kling 生成视频 -> 一键抠像导入 WebP 精灵图）
python -m openrig2d.cli export-keyframes  --model builds/my_char --param ParamArmPose --from-val 0 --to-val 1 --out outputs/kfs
python -m openrig2d.cli import-transition --model builds/my_char --video outputs/ai_clip.mp4 --name ArmRaiseR --param ParamArmPose --from-val 0 --to-val 1
```

### OBS / B站直播姬透明直播接入
1. 启动服务：`python -m openrig2d.cli serve --model builds/my_char --port 8765`
2. 在 OBS 或直播姬中添加 **浏览器源**，填入地址即可透明背景直播（无需绿幕）：
   ```text
   http://127.0.0.1:8765/?model=/model/puppet.json&obs=1
   ```

---

## 🤖 AI Agent 接入与安装

本仓库原生提供跨平台 Agent 技能文件 [`skills/openrig2d/SKILL.md`](skills/openrig2d/SKILL.md) 与根目录 [`AGENTS.md`](AGENTS.md)，可直接让 **Antigravity / Claude Code / Codex / Cursor / OpenCode** 接管全套质检、绑骨、调参、导出与视频渲染工作流。

### 安装为 Agent Skill（任选一种方式）

```bash
# 方式 1：一行命令自动安装（兼容主流 Agent Skill 目录）
npx skills add wuyinxslzzsl/OpenRig2D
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
> 「用 openrig2d 技能检查我这个文件夹的分层立绘，修掉毛边后编译成 WebGL2 和 Inochi2D 模型，并启动本地预览。」

---

## 🧪 测试与验证

项目在 GitHub Actions 上配置了 **Windows / macOS / Linux 三端持续集成矩阵**（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)），每次提交自动执行语法检查与 6 组核心回归测试：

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

本项目基于 **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** 开源——允许自由使用、学习与修改，二次分发或衍生作品须同样以 GPL v3 开源。本仓库不含任何第三方闭源组件或私人角色分层源文件。
