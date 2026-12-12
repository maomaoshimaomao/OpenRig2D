# OpenRig2D — Agent 协作契约

- **定位**：100% 开源（GNU GPL v3.0）、零闭源依赖、跨 Windows/macOS/Linux 的 2D 自动绑骨与实时驱动引擎。
- **核心入口**：
  - CLI：`python -m openrig2d.cli {demo,build,export-inx,diagnose,render-video,serve}`
  - 技能说明：`skills/openrig2d/SKILL.md`
- **关键架构**：
  - `openrig2d/layer_qa.py`：Gate 0..7 像素/结构门禁 + Alpha 轮廓指纹
  - `openrig2d/mesh_builder.py`：自适应三角剖分 + 4096 打包 + 空间 3×3 去白边外扩
  - `openrig2d/rig_ir.py` & `rig_compiler.py`：2D 骨骼蒙皮（`SkinDeformer` / LBS）、5×5 体积头骨、防抖归一化物理、原子发布
  - `openrig2d/runtime_eval.py` & `web_player/engine.js`：Python/ModernGL 与 WebGL2 严格同构求值引擎
  - `openrig2d/inochi_exporter.py`：Inochi2D `.inx/.inp` 二进制导出与参数烘焙
- **提交前必跑验证**：
  ```bash
  python -m compileall -q openrig2d tests
  python tests/test_openrig2d.py
  ```
- **仓库纪律**：禁止提交任何私人立绘 PNG、`.inx`、`.mp4`、个人绝对路径或闭源第三方标识（`test_clean_room_repo_hygiene` 自动拦截）。
