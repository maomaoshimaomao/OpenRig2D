# OpenRig2D

> **100% Open-Source, Zero-Live2D, Cross-Platform 2D Auto-Rigging & Real-Time Puppet Engine**  
> **纯开源 · 零商业闭源依赖 · 全平台（Windows / macOS / Linux）2D 自动绑骨与实时驱动引擎**

[![CI](https://img.shields.io/badge/CI-Windows%20%7C%20macOS%20%7C%20Linux-2563eb)](#)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-10b981.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](#)
[![WebGL2](https://img.shields.io/badge/Runtime-WebGL2%20%2B%20Inochi2D-7c3aed.svg)](#)

**OpenRig2D** compiles layered character PNGs (`manifest.json` + RGBA layers + a lightweight `character_rig_config.json`) into **two completely open, royalty-free runtime targets** in **~1.6 seconds** — with **ZERO proprietary SDKs, ZERO Java/JVM, ZERO closed DLLs, and ZERO platform lock-in**:

1. **Output A — `.op2d` Open Puppet + Zero-Install WebGL2 Studio (`web_player/`)**
   - Built-in **60fps WebGL2 renderer** (offscreen clipping masks, Normal / Multiply / Add blend modes, hierarchical Rotation + Bilinear Warp Deformers).
   - Built-in **MediaPipe 60fps webcam face tracking** with EMA anti-jitter filtering.
   - Native **OBS Studio / Bilibili LiveHime transparent Browser Source mode** (`?obs=1`).
   - Deployable directly to GitHub Pages.
2. **Output B — Inochi2D (`.inx` / `.inp`) Exporter**
   - Exports spec-compliant Big-Endian `TRNSRTS\0` + `TEX_SECT` binaries with triangulated `Part` meshes, UVs, zsort, clipping `masks`, blend modes, and **pre-baked 2D/1D parameter deformation & wardrobe bindings** ready to open in **Inochi Creator** or stream in **Inochi Session**.

---

## ✨ Key Technical Highlights / 核心特性

| Module | Capability |
|---|---|
| **Strict Layer QA Gate (`layer_qa.py`)** | Gate 0 (manifest schema, unique IDs, file integrity, exact `pixel_size`) + 7 automated pixel gates (detached slivers, pinholes, jaw notches, collar hair-stubs, thigh hem continuity, dark-hair white halos, rest silhouette gaps). |
| **Pure-Python Mesher & Packer (`mesh_builder.py`)** | Alpha-masked adaptive checkerboard triangulation + 4096×4096 shelf texture atlas packer with **4px edge gutter bleed + spatial 3×3 RGB defringe/color-bleed** (eliminates white/dark halos on dark & OBS transparent backgrounds). Compiles 104 layers in **~2.6s**. |
| **2D Skeletal Skinning + 5×5 Head Dome (`rig_ir.py` / `rig_math.py`)** | **True 2D Skeletal Linear Blend Skinning (`SkinDeformer` / LBS)** for C²-smooth seamless limb joints (zero 2px paper-doll steps, zero shoulder wedge tears, 100% rigid 1:1 hands) + **5×5 (25-state) `VolumetricSkull3D`** spherical head turns with rigid cylindrical neck, 5-shell hair parallax, S-wave physics, and dual-mound chest jelly with Jacobian guard. |
| **Anti-Jitter Normalized Physics (`rig_ir.py`)** | All pendulum chains enforce `sum(|input_weights|) <= 100%` and critically-damped 2nd-order integration; default `Idle_BreathBlink` never writes `AngleX/Y/Z` so webcam tracking never fights idle motion. |
| **Incremental Atomic Builds (`rig_compiler.py`)** | Supports `--mode qa | expressions | textures | full`. Pure RGB edits reuse mesh topology via **alpha-silhouette SHA-256 fingerprinting**; any contour/alpha edit auto-escalates safely. Isolated `_staging/` + atomic swap guarantees zero-clobber on failure. |
| **Headless GPU Renderer (`runtime_eval.py`)** | Headless ModernGL GPU renderer (with pure-NumPy/OpenCV fallback for headless CI) for fail-closed 2×4 QA contact sheets and 1080p 60fps showcase MP4 / GIF rendering. |

---

## 🏗️ Architecture / 架构总览

```text
Layered RGBA PNGs + manifest.json + character_rig_config.json
        │
        ▼
  [1] layer_qa.py          Strict Gate 0..7 Pixel & Manifest QA (Fail-Closed)
        │
        ▼
  [2] mesh_builder.py      Alpha-Masked Triangulation + 4096 Gutter-Bleed Atlas (~1.5s)
        │
        ▼
  [3] rig_compiler.py      VolumetricSkull3D + 56 Deformers + Normalized Physics
        │                  + 22 Expressions + 15 Motions (Atomic Staging -> Publish)
        ├───────────────────────────────────────────┐
        ▼                                           ▼
  [Output A] .op2d Bundle                    [Output B] inochi_exporter.py
  (puppet.json + atlas_0.png)                (Standard Inochi2D .inx / .inp)
        │                                           │
        ▼                                           ▼
  web_player/ (Zero-Install WebGL2)          Inochi Creator / Inochi Session
  • 60fps MediaPipe Webcam Face Tracking     • Open BSD-2-Clause Ecosystem
  • OBS / LiveHime Transparent (?obs=1)      • Spout / Syphon / Virtual Cam
```

---

## 🚀 Quickstart (Runs in < 2 Seconds!) / 快速上手

```bash
git clone https://github.com/YOUR_USERNAME/OpenRig2D.git
cd OpenRig2D
pip install -r requirements.txt

# 1. Generate the built-in GPLv3 synthetic demo character, compile .op2d + .inx + QA sheet
python -m openrig2d.cli demo --out builds/demo

# 2. Launch the WebGL2 Studio + MediaPipe Webcam Tracker in your browser
python -m openrig2d.cli serve --model builds/demo/model --port 8765
```

### Use Your Own Layered Character / 编译自己的分层立绘

```bash
# Full build (QA -> Triangulate -> 4096 Atlas -> Deformers -> Physics -> Expressions/Motions)
python -m openrig2d.cli build \
  --layers path/to/your_layers \
  --config configs/humanoid_104_default.json \
  --out builds/my_character

# Fast incremental rebuilds
python -m openrig2d.cli build --layers path/to/your_layers --out builds/my_character --mode qa
python -m openrig2d.cli build --layers path/to/your_layers --out builds/my_character --mode textures
python -m openrig2d.cli build --layers path/to/your_layers --out builds/my_character --mode expressions

# Export to Inochi2D (.inx)
python -m openrig2d.cli export-inx --model builds/my_character --out outputs/my_character.inx

# Render 2x4 fail-closed diagnostic sheet
python -m openrig2d.cli diagnose --model builds/my_character --out outputs/diagnostic.png

# Render 1080p 60fps showcase MP4 (+ optional README GIF, requires ffmpeg + moderngl)
python -m openrig2d.cli render-video --model builds/my_character --out outputs/showcase_1080p60.mp4 --gif outputs/preview.gif
```

---

## 📺 OBS Studio / Bilibili LiveHime Transparent Streaming / 直播透明背景接入

1. Start the local server:
   ```bash
   python -m openrig2d.cli serve --model builds/my_character --port 8765
   ```
2. In **OBS Studio** or **Bilibili LiveHime**, add a **Browser Source (浏览器源)**:
   - **URL**: `http://127.0.0.1:8765/?model=/model/puppet.json&obs=1`
   - **Width / Height**: `1080 × 1080` (or `1920 × 1080`)
   - Transparent alpha background is enabled automatically by `&obs=1` (no green screen / chroma key needed!).

---

## 🧪 Built-In Synthetic Demo Preview & Tests / 测试与验证

![OpenRig2D Synthetic Demo Diagnostic Sheet](assets/demo_diagnostic.png)

Run the full cross-platform regression & clean-room hygiene test suite:

```bash
python tests/test_openrig2d.py
```

---

## 📜 License & Clean-Room Statement / 开源协议与净室声明

- Released under the **[GNU General Public License v3.0 (GPL-3.0)](LICENSE)** — free to use, study, modify, and share; derivative distributions must remain open-source under GPL v3.
- **100% Clean-Room Implementation**: OpenRig2D contains **zero** third-party proprietary runtimes, SDKs, libraries, or private character artwork.
- Built-in demo art is generated procedurally by [`openrig2d/synthetic_sample.py`](openrig2d/synthetic_sample.py) under GPL v3.
- Inochi2D `.inx` export writes to the open community binary container specification for interoperability with the BSD-2-Clause [Inochi2D](https://github.com/Inochi2D) ecosystem.
