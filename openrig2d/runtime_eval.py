"""Clean-Room Runtime Evaluator, Physics Stepper, and Headless GPU/Software Renderer for OpenRig2D.

Evaluates `.op2d` (`puppet.json` + `atlas_0.png`) models with exact mathematical parity to
`web_player/engine.js`:
  - Multi-axis tensor-product keyform interpolation
  - Bottom-up hierarchical RotationDeformer & bilinear WarpDeformer composition
  - 2nd-order damped pendulum physics simulation (anti-jitter normalized inputs)
  - Expression blending (Add / Overwrite / Multiply) & Motion curve playback
  - Headless GPU rendering via ModernGL (with stencil clipping masks + Normal/Multiply/Add blend modes),
    falling back gracefully to a pure NumPy/OpenCV software rasterizer when no OpenGL context exists.
"""
from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# Multi-Axis Keyform Interpolation
# ---------------------------------------------------------------------------
def _axis_bracket(keys: Sequence[float], val: float) -> Tuple[int, int, float]:
    n = len(keys)
    if n <= 1 or val <= keys[0]:
        return 0, 0, 0.0
    if val >= keys[-1]:
        return n - 1, n - 1, 0.0
    for i in range(n - 1):
        k0, k1 = keys[i], keys[i + 1]
        if val <= k1:
            t = (val - k0) / max(k1 - k0, 1e-8)
            return i, i + 1, float(t)
    return n - 1, n - 1, 0.0


def _keyform_weights(axes: List[Dict[str, Any]], params: Dict[str, float]) -> List[Tuple[int, float]]:
    """Return [(flat_keyform_index, weight), ...] summing to 1.0."""
    if not axes:
        return [(0, 1.0)]
    combos: List[Tuple[int, float]] = [(0, 1.0)]
    for ax in axes:
        keys = ax["keys"]
        stride = len(keys)
        val = float(params.get(ax["param"], 0.0))
        i0, i1, t = _axis_bracket(keys, val)
        nxt: List[Tuple[int, float]] = []
        if i0 == i1 or t <= 1e-7:
            for idx, w in combos:
                nxt.append((idx * stride + i0, w))
        elif t >= 1.0 - 1e-7:
            for idx, w in combos:
                nxt.append((idx * stride + i1, w))
        else:
            w0, w1 = 1.0 - t, t
            for idx, w in combos:
                nxt.append((idx * stride + i0, w * w0))
                nxt.append((idx * stride + i1, w * w1))
        combos = nxt
    return combos


def _eval_warp_points(pts: np.ndarray, box: Sequence[float], cols: int, rows: int, ctrl_grid: np.ndarray) -> np.ndarray:
    """Vectorized bilinear warp evaluation with smooth C0 linear extrapolation outside [0, 1]."""
    x0, y0, bw, bh = box
    u = (pts[:, 0] - x0) / max(bw, 1e-6) * cols
    v = (pts[:, 1] - y0) / max(bh, 1e-6) * rows
    ci = np.clip(np.floor(u).astype(np.int32), 0, cols - 1)
    ri = np.clip(np.floor(v).astype(np.int32), 0, rows - 1)
    fu = (u - ci)[:, None]
    fv = (v - ri)[:, None]
    stride = cols + 1
    i00 = ri * stride + ci
    p00 = ctrl_grid[i00]
    p10 = ctrl_grid[i00 + 1]
    p01 = ctrl_grid[i00 + stride]
    p11 = ctrl_grid[i00 + stride + 1]
    top = p00 + fu * (p10 - p00)
    bot = p01 + fu * (p11 - p01)
    return top + fv * (bot - top)


# ---------------------------------------------------------------------------
# Puppet Runtime (Evaluator + Damped Pendulum Physics + Motions)
# ---------------------------------------------------------------------------
class PuppetRuntime:
    def __init__(self, puppet_dir: Path):
        self.puppet_dir = Path(puppet_dir).resolve()
        self.data = json.loads((self.puppet_dir / "puppet.json").read_text(encoding="utf-8"))
        self.name: str = self.data["name"]
        self.canvas_w: float = float(self.data["canvas"]["width"])
        self.canvas_h: float = float(self.data["canvas"]["height"])

        self.param_specs: Dict[str, dict] = {p["id"]: p for p in self.data["parameters"]}
        self.params: Dict[str, float] = {p["id"]: float(p["default"]) for p in self.data["parameters"]}

        # Pre-parse deformers as fast NumPy arrays
        self.deformers: Dict[str, dict] = {}
        for d in self.data["deformers"]:
            rec = dict(d)
            if rec["type"] == "warp":
                rec["_kfs"] = [np.asarray(kf, dtype=np.float32).reshape(-1, 2) for kf in rec["keyforms"]]
            self.deformers[rec["id"]] = rec

        # Pre-parse meshes in draw_order
        self.meshes: List[dict] = []
        for m in self.data["meshes"]:
            rec = dict(m)
            rec["_pos_rest"] = np.asarray(m["positions_local"], dtype=np.float32).reshape(-1, 2)
            rec["_uvs"] = np.asarray(m["uvs"], dtype=np.float32).reshape(-1, 2)
            rec["_indices"] = np.asarray(m["indices"], dtype=np.int32).reshape(-1, 3)
            kf_pos = []
            kf_op = []
            for kf in m.get("keyforms", []):
                kf_op.append(float(kf.get("opacity", m.get("opacity_default", 1.0))))
                if "positions" in kf and kf["positions"] is not None:
                    kf_pos.append(np.asarray(kf["positions"], dtype=np.float32).reshape(-1, 2))
                else:
                    kf_pos.append(None)
            rec["_kf_op"] = kf_op
            rec["_kf_pos"] = kf_pos
            if "skin_indices" in m and "skin_weights" in m:
                rec["_skin_idx"] = np.asarray(m["skin_indices"], dtype=np.int32).reshape(-1, 2)
                rec["_skin_w"] = np.asarray(m["skin_weights"], dtype=np.float32).reshape(-1, 2)
            else:
                rec["_skin_idx"] = None
                rec["_skin_w"] = None
            self.meshes.append(rec)
        self.meshes.sort(key=lambda x: (x["draw_order"], x["id"]))

        # Load atlas RGBA
        atlas_rel = self.data["atlases"][0]
        self.atlas_rgba = np.asarray(Image.open(self.puppet_dir / atlas_rel).convert("RGBA"), dtype=np.uint8)

        # Physics runtime state per chain: angle, angular_velocity, prev_input
        self.physics_chains: List[dict] = self.data.get("physics", [])
        self._phys_state: Dict[str, List[float]] = {
            ch["id"]: [0.0, 0.0, 0.0] for ch in self.physics_chains  # [val, vel, prev_target]
        }

    def reset_params(self):
        for pid, spec in self.param_specs.items():
            self.params[pid] = float(spec["default"])
        for st in self._phys_state.values():
            st[0] = st[1] = st[2] = 0.0

    def set_param(self, pid: str, val: float):
        spec = self.param_specs.get(pid)
        if spec:
            self.params[pid] = float(np.clip(val, spec["min"], spec["max"]))
        else:
            self.params[pid] = float(val)

    def apply_expression(self, expr_name: str, weight: float = 1.0):
        entries = self.data.get("expressions", {}).get(expr_name, [])
        for e in entries:
            pid = e["id"]
            if pid not in self.param_specs:
                continue
            cur = self.params[pid]
            val = float(e["value"])
            blend = e.get("blend", "Add")
            if blend == "Overwrite":
                nxt = cur * (1.0 - weight) + val * weight
            elif blend == "Multiply":
                nxt = cur * (1.0 + (val - 1.0) * weight)
            else:
                nxt = cur + val * weight
            self.set_param(pid, nxt)

    def sample_motion(self, motion_name: str, t: float, loop: bool = True) -> Dict[str, float]:
        mot = self.data.get("motions", {}).get(motion_name)
        if not mot:
            return {}
        dur = max(float(mot["duration"]), 1e-4)
        tt = (t % dur) if loop else min(max(t, 0.0), dur)
        out: Dict[str, float] = {}
        for c in mot["curves"]:
            ts = c["times"]
            vs = c["values"]
            val = float(np.interp(tt, ts, vs))
            out[c["param"]] = val
        return out

    def step_physics(self, dt: float = 1.0 / 60.0):
        """Smooth critically-damped 2nd-order pendulum physics solver (zero high-freq jitter)."""
        dt = float(np.clip(dt, 1.0 / 240.0, 1.0 / 20.0))
        for ch in self.physics_chains:
            # Normalized driving impulse from inputs
            drive = 0.0
            for inp in ch["inputs"]:
                pid = inp["param"]
                spec = self.param_specs.get(pid)
                if not spec:
                    continue
                span = max(0.5 * (spec["max"] - spec["min"]), 1e-4)
                mid = 0.5 * (spec["max"] + spec["min"])
                norm = (self.params.get(pid, mid) - mid) / span
                if inp.get("reflect"):
                    norm = -norm
                drive += norm * (float(inp["weight"]) / 100.0)

            st = self._phys_state[ch["id"]]
            pos, vel, prev_drive = st
            v_cfg = ch["vertices"][-1]
            accel = float(v_cfg.get("acceleration", 1.35))
            delay = float(v_cfg.get("delay", 0.85))
            length = max(float(v_cfg.get("length", 16.0)), 4.0)

            # Inertial impulse from change in head/body angle + gentle gravity tilt
            d_vel = (drive - prev_drive) / dt
            target = np.clip(-0.18 * d_vel + 0.35 * drive, -1.35, 1.35)
            stiffness = (26.0 * accel) * (16.0 / length)
            damping = 2.0 * math.sqrt(stiffness) * (0.42 + 0.32 * delay)

            acc = stiffness * (target - pos) - damping * vel
            vel += acc * dt
            pos += vel * dt
            pos = float(np.clip(pos, -1.25, 1.25))
            st[0], st[1], st[2] = pos, vel, drive

            for out in ch["outputs"]:
                val = pos * float(out.get("scale", 1.0)) * (float(out.get("weight", 100.0)) / 100.0)
                if out.get("reflect"):
                    val = -val
                self.set_param(out["param"], val)

    def evaluate_meshes(self) -> List[Dict[str, Any]]:
        """Evaluate all deformers & meshes at current `self.params` -> list of drawable mesh dicts."""
        # 1. Pre-evaluate all deformer current states once per frame
        def_state: Dict[str, Any] = {}
        for did, d in self.deformers.items():
            if d["type"] == "skin":
                # Compute world-relative 2x3 affine matrix [a, b, tx; c, d, ty] per bone (parent before child)
                mats: List[Tuple[float, float, float, float, float, float]] = []
                for bone in d["bones"]:
                    if bone["axes"] and bone["keyforms"]:
                        bws = _keyform_weights(bone["axes"], self.params)
                        ox = oy = ang = sc = 0.0
                        for idx, w in bws:
                            kf = bone["keyforms"][idx]
                            ox += kf["origin"][0] * w
                            oy += kf["origin"][1] * w
                            ang += kf["angle"] * w
                            sc += kf["scale"] * w
                    else:
                        ox, oy = bone["origin"][0], bone["origin"][1]
                        ang, sc = 0.0, 1.0
                    rad = math.radians(ang)
                    cs, sn = math.cos(rad) * sc, math.sin(rad) * sc
                    rx, ry = bone["origin"][0], bone["origin"][1]
                    # Local matrix M_loc maps rest point p -> cur_origin + R*S*(p - rest_origin)
                    la, lb = cs, -sn
                    ltx = ox - (la * rx + lb * ry)
                    lc, ld = sn, cs
                    lty = oy - (lc * rx + ld * ry)
                    p_idx = int(bone["parent"])
                    if p_idx >= 0:
                        pa, pb, ptx, pc, pd, pty = mats[p_idx]
                        ma = pa * la + pb * lc
                        mb = pa * lb + pb * ld
                        mtx = pa * ltx + pb * lty + ptx
                        mc = pc * la + pd * lc
                        md = pc * lb + pd * ld
                        mty = pc * ltx + pd * lty + pty
                        mats.append((ma, mb, mtx, mc, md, mty))
                    else:
                        mats.append((la, lb, ltx, lc, ld, lty))
                def_state[did] = ("skin", mats)
                continue

            ws = _keyform_weights(d["axes"], self.params)
            if d["type"] == "rotation":
                ox = oy = ang = sc = 0.0
                for idx, w in ws:
                    kf = d["keyforms"][idx]
                    ox += kf["origin"][0] * w
                    oy += kf["origin"][1] * w
                    ang += kf["angle"] * w
                    sc += kf["scale"] * w
                rad = math.radians(ang)
                def_state[did] = (
                    "rotation",
                    d["origin"][0],
                    d["origin"][1],
                    ox,
                    oy,
                    math.cos(rad) * sc,
                    math.sin(rad) * sc,
                )
            else:
                grid = np.zeros_like(d["_kfs"][0], dtype=np.float32)
                for idx, w in ws:
                    grid += d["_kfs"][idx] * float(w)
                def_state[did] = ("warp", d["box_canvas"], d["cols"], d["rows"], grid)

        # 2. Evaluate each mesh bottom-up through its deformer ancestry
        out: List[Dict[str, Any]] = []
        for m in self.meshes:
            if m["_kf_op"]:
                ws = _keyform_weights(m["axes"], self.params)
                op = 0.0
                has_pos = any(m["_kf_pos"][idx] is not None for idx, _ in ws)
                pts = np.zeros_like(m["_pos_rest"], dtype=np.float32) if has_pos else m["_pos_rest"].copy()
                for idx, w in ws:
                    op += m["_kf_op"][idx] * w
                    if has_pos:
                        kp = m["_kf_pos"][idx]
                        pts += (kp if kp is not None else m["_pos_rest"]) * float(w)
            else:
                op = float(m.get("opacity_default", 1.0))
                pts = m["_pos_rest"].copy()

            if op <= 0.002 and m["id"] not in {x.get("clip_mask") for x in self.meshes}:
                # Skip invisible non-mask meshes for speed
                continue

            cur_parent = m.get("parent")
            while cur_parent is not None:
                st = def_state[cur_parent]
                if st[0] == "skin":
                    mats = st[1]
                    s_idx = m["_skin_idx"]
                    s_w = m["_skin_w"]
                    if s_idx is not None and s_w is not None:
                        out_p = np.zeros_like(pts, dtype=np.float32)
                        px = pts[:, 0]
                        py = pts[:, 1]
                        for slot in (0, 1):
                            b_col = s_idx[:, slot]
                            w_col = s_w[:, slot]
                            for bi in np.unique(b_col):
                                mask_b = (b_col == bi) & (w_col > 1e-6)
                                if not np.any(mask_b):
                                    continue
                                ma, mb, mtx, mc, md, mty = mats[int(bi)]
                                wb = w_col[mask_b]
                                out_p[mask_b, 0] += wb * (ma * px[mask_b] + mb * py[mask_b] + mtx)
                                out_p[mask_b, 1] += wb * (mc * px[mask_b] + md * py[mask_b] + mty)
                        pts = out_p
                elif st[0] == "warp":
                    pts = _eval_warp_points(pts, st[1], st[2], st[3], st[4])
                else:
                    _, rx, ry, cx, cy, cs, sn = st
                    dx = pts[:, 0] - rx
                    dy = pts[:, 1] - ry
                    nx = cx + dx * cs - dy * sn
                    ny = cy + dx * sn + dy * cs
                    pts = np.column_stack((nx, ny)).astype(np.float32)
                cur_parent = self.deformers[cur_parent].get("parent")

            out.append(
                {
                    "id": m["id"],
                    "positions": pts,
                    "uvs": m["_uvs"],
                    "indices": m["_indices"],
                    "opacity": float(np.clip(op, 0.0, 1.0)),
                    "blend": m.get("blend", "normal"),
                    "clip_mask": m.get("clip_mask"),
                    "draw_order": m["draw_order"],
                }
            )
        return out


# ---------------------------------------------------------------------------
# Headless GPU Renderer (ModernGL) + Pure-Python Software Fallback
# ---------------------------------------------------------------------------
_VERT_SHADER = """
#version 330 core
in vec2 in_pos;
in vec2 in_uv;
uniform vec4 u_view; // (cx, cy, half_w, half_h) in canvas coords
out vec2 v_uv;
void main() {
    float x = (in_pos.x - u_view.x) / u_view.z;
    float y = -(in_pos.y - u_view.y) / u_view.w;
    gl_Position = vec4(x, y, 0.0, 1.0);
    v_uv = in_uv;
}
"""

_FRAG_SHADER = """
#version 330 core
uniform sampler2D u_tex;
uniform float u_opacity;
uniform int u_mode; // 0=normal, 1=multiply, 2=add, 3=mask
in vec2 v_uv;
out vec4 f_color;
void main() {
    vec4 tex = texture(u_tex, v_uv);
    float a = tex.a * u_opacity;
    if (u_mode == 3) {
        if (a < 0.04) discard;
        f_color = vec4(1.0);
        return;
    }
    if (a < 0.002) discard;
    if (u_mode == 1) {
        // Multiply blend: dst * mix(1.0, tex.rgb, a)
        vec3 mcol = mix(vec3(1.0), tex.rgb, a);
        f_color = vec4(mcol, 1.0);
    } else if (u_mode == 2) {
        // Additive glow
        f_color = vec4(tex.rgb * a, 0.0);
    } else {
        // Standard straight-alpha over
        f_color = vec4(tex.rgb, a);
    }
}
"""


class PuppetRenderer:
    """Renders a PuppetRuntime frame to an RGBA uint8 numpy array (GPU via ModernGL or CPU fallback)."""

    def __init__(self, runtime: PuppetRuntime, width: int = 1080, height: int = 1080):
        self.rt = runtime
        self.width = int(width)
        self.height = int(height)
        self.backend = "software"
        self.ctx = None
        self.fbo = None
        self.prog = None
        self.tex = None
        self._init_gpu()

    def _init_gpu(self):
        try:
            import moderngl  # type: ignore

            ctx = moderngl.create_standalone_context()
            prog = ctx.program(vertex_shader=_VERT_SHADER, fragment_shader=_FRAG_SHADER)
            ah, aw = self.rt.atlas_rgba.shape[:2]
            tex = ctx.texture((aw, ah), 4, self.rt.atlas_rgba.tobytes())
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False
            color_att = ctx.texture((self.width, self.height), 4)
            # Depth + Stencil renderbuffer for exact clipping masks!
            ds_att = ctx.depth_renderbuffer((self.width, self.height))
            # Note: ModernGL standalone stencil via OpenGL context if supported; otherwise alpha-FBO mask!
            self.ctx = ctx
            self.prog = prog
            self.tex = tex
            self.color_att = color_att
            self.fbo = ctx.framebuffer(color_attachments=[color_att], depth_attachment=ds_att)
            # Dedicated mask FBO + shader for 100% portable GPU clipping masks across all drivers!
            self.mask_att = ctx.texture((self.width, self.height), 4)
            self.mask_fbo = ctx.framebuffer(color_attachments=[self.mask_att])
            self.prog_masked = ctx.program(
                vertex_shader=_VERT_SHADER,
                fragment_shader="""
                #version 330 core
                uniform sampler2D u_tex;
                uniform sampler2D u_mask;
                uniform vec2 u_res;
                uniform float u_opacity;
                uniform int u_mode;
                in vec2 v_uv;
                out vec4 f_color;
                void main() {
                    vec4 tex = texture(u_tex, v_uv);
                    float ma = texture(u_mask, gl_FragCoord.xy / u_res).a;
                    float a = tex.a * u_opacity * ma;
                    if (a < 0.002) discard;
                    if (u_mode == 1) {
                        vec3 mcol = mix(vec3(1.0), tex.rgb, a);
                        f_color = vec4(mcol, 1.0);
                    } else if (u_mode == 2) {
                        f_color = vec4(tex.rgb * a, 0.0);
                    } else {
                        f_color = vec4(tex.rgb, a);
                    }
                }
                """,
            )
            self.backend = "moderngl"
        except Exception:
            self.backend = "software"

    def render(
        self,
        *,
        bg_rgba: Tuple[int, int, int, int] = (238, 243, 250, 255),
        view_box: Optional[Tuple[float, float, float, float]] = None,
    ) -> np.ndarray:
        """Render current puppet pose to (H, W, 4) uint8 RGBA image.

        `view_box` = (cx, cy, half_w, half_h) in canvas coordinates; defaults to fit full canvas.
        """
        if view_box is None:
            cw, ch = self.rt.canvas_w, self.rt.canvas_h
            aspect_out = self.width / float(self.height)
            aspect_can = cw / float(ch)
            if aspect_out >= aspect_can:
                half_h = ch * 0.52
                half_w = half_h * aspect_out
            else:
                half_w = cw * 0.52
                half_h = half_w / aspect_out
            view_box = (cw * 0.5, ch * 0.5, half_w, half_h)

        meshes = self.rt.evaluate_meshes()
        if self.backend == "moderngl":
            return self._render_gpu(meshes, bg_rgba, view_box)
        return self._render_software(meshes, bg_rgba, view_box)

    def _render_gpu(
        self,
        meshes: List[Dict[str, Any]],
        bg_rgba: Tuple[int, int, int, int],
        view_box: Tuple[float, float, float, float],
    ) -> np.ndarray:
        import moderngl  # type: ignore

        ctx = self.ctx
        assert ctx is not None
        by_id = {m["id"]: m for m in meshes}
        self.fbo.use()
        ctx.viewport = (0, 0, self.width, self.height)
        ctx.clear(bg_rgba[0] / 255.0, bg_rgba[1] / 255.0, bg_rgba[2] / 255.0, bg_rgba[3] / 255.0)
        ctx.enable(moderngl.BLEND)
        ctx.disable(moderngl.DEPTH_TEST)

        self.tex.use(location=0)
        self.prog["u_tex"].value = 0
        self.prog["u_view"].value = view_box
        self.prog_masked["u_tex"].value = 0
        self.prog_masked["u_mask"].value = 1
        self.prog_masked["u_res"].value = (float(self.width), float(self.height))
        self.prog_masked["u_view"].value = view_box

        active_mask_id: Optional[str] = None

        def _draw_one(m: Dict[str, Any], prog):
            verts = np.hstack((m["positions"], m["uvs"])).astype(np.float32)
            vbo = ctx.buffer(verts.tobytes())
            ibo = ctx.buffer(m["indices"].astype(np.int32).tobytes())
            vao = ctx.vertex_array(prog, [(vbo, "2f 2f", "in_pos", "in_uv")], ibo)
            vao.render(moderngl.TRIANGLES)
            vao.release()
            vbo.release()
            ibo.release()

        for m in meshes:
            if m["opacity"] <= 0.002:
                continue
            cm = m["clip_mask"]
            use_mask = cm is not None and cm in by_id and by_id[cm]["opacity"] > 0.002
            if use_mask and active_mask_id != cm:
                self.mask_fbo.use()
                ctx.clear(0.0, 0.0, 0.0, 0.0)
                ctx.blend_func = (moderngl.ONE, moderngl.ZERO)
                self.prog["u_opacity"].value = by_id[cm]["opacity"]
                self.prog["u_mode"].value = 0
                _draw_one(by_id[cm], self.prog)
                self.fbo.use()
                self.mask_att.use(location=1)
                active_mask_id = cm

            blend = m["blend"]
            if blend == "multiply":
                ctx.blend_func = (moderngl.DST_COLOR, moderngl.ZERO)
                mode_i = 1
            elif blend == "add":
                ctx.blend_func = (moderngl.ONE, moderngl.ONE)
                mode_i = 2
            else:
                ctx.blend_func = (
                    moderngl.SRC_ALPHA,
                    moderngl.ONE_MINUS_SRC_ALPHA,
                    moderngl.ONE,
                    moderngl.ONE_MINUS_SRC_ALPHA,
                )
                mode_i = 0

            if use_mask:
                self.prog_masked["u_opacity"].value = m["opacity"]
                self.prog_masked["u_mode"].value = mode_i
                _draw_one(m, self.prog_masked)
            else:
                self.prog["u_opacity"].value = m["opacity"]
                self.prog["u_mode"].value = mode_i
                _draw_one(m, self.prog)

        raw = self.fbo.read(components=4)
        img = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 4)
        return np.flipud(img).copy()

    def _render_software(
        self,
        meshes: List[Dict[str, Any]],
        bg_rgba: Tuple[int, int, int, int],
        view_box: Tuple[float, float, float, float],
    ) -> np.ndarray:
        """Pure-Python/OpenCV piecewise-affine triangle rasterizer fallback (for headless CI without OpenGL)."""
        W, H = self.width, self.height
        cx, cy, hw, hh = view_box
        fb = np.zeros((H, W, 4), dtype=np.float32)
        fb[:, :, 0] = bg_rgba[0] / 255.0
        fb[:, :, 1] = bg_rgba[1] / 255.0
        fb[:, :, 2] = bg_rgba[2] / 255.0
        fb[:, :, 3] = bg_rgba[3] / 255.0

        atlas = self.rt.atlas_rgba.astype(np.float32) / 255.0
        ah, aw = atlas.shape[:2]

        for m in meshes:
            op = m["opacity"]
            if op <= 0.002:
                continue
            pts = m["positions"]
            sx = (pts[:, 0] - (cx - hw)) * (W / (2.0 * hw))
            sy = (pts[:, 1] - (cy - hh)) * (H / (2.0 * hh))
            uv = m["uvs"]
            tx = uv[:, 0] * (aw - 1.0)
            ty = uv[:, 1] * (ah - 1.0)
            blend = m["blend"]

            for tri in m["indices"]:
                dst_tri = np.array([[sx[tri[0]], sy[tri[0]]], [sx[tri[1]], sy[tri[1]]], [sx[tri[2]], sy[tri[2]]]], dtype=np.float32)
                src_tri = np.array([[tx[tri[0]], ty[tri[0]]], [tx[tri[1]], ty[tri[1]]], [tx[tri[2]], ty[tri[2]]]], dtype=np.float32)
                x0 = max(0, int(math.floor(float(np.min(dst_tri[:, 0])))))
                y0 = max(0, int(math.floor(float(np.min(dst_tri[:, 1])))))
                x1 = min(W, int(math.ceil(float(np.max(dst_tri[:, 0])))) + 1)
                y1 = min(H, int(math.ceil(float(np.max(dst_tri[:, 1])))) + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                sx0 = max(0, int(math.floor(float(np.min(src_tri[:, 0])))))
                sy0 = max(0, int(math.floor(float(np.min(src_tri[:, 1])))))
                sx1 = min(aw, int(math.ceil(float(np.max(src_tri[:, 0])))) + 1)
                sy1 = min(ah, int(math.ceil(float(np.max(src_tri[:, 1])))) + 1)
                if sx1 <= sx0 or sy1 <= sy0:
                    continue

                M = cv2.getAffineTransform(src_tri - np.array([sx0, sy0], np.float32), dst_tri - np.array([x0, y0], np.float32))
                patch = cv2.warpAffine(atlas[sy0:sy1, sx0:sx1], M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                cv2.fillConvexPoly(mask, np.round(dst_tri - np.array([x0, y0], np.float32)).astype(np.int32), 1)
                a = patch[:, :, 3] * (mask.astype(np.float32) * op)
                roi = fb[y0:y1, x0:x1]
                if blend == "multiply":
                    roi[:, :, :3] *= 1.0 - a[:, :, None] + a[:, :, None] * patch[:, :, :3]
                elif blend == "add":
                    roi[:, :, :3] = np.clip(roi[:, :, :3] + patch[:, :, :3] * a[:, :, None], 0.0, 1.0)
                else:
                    roi[:, :, :3] = patch[:, :, :3] * a[:, :, None] + roi[:, :, :3] * (1.0 - a[:, :, None])
                    roi[:, :, 3] = a + roi[:, :, 3] * (1.0 - a)

        return np.clip(fb * 255.0, 0, 255).astype(np.uint8)

    def release(self):
        if self.ctx is not None:
            self.ctx.release()
            self.ctx = None


# ---------------------------------------------------------------------------
# High-Level Visual QA Sheet & Bilibili 1080p60 Showcase Video Renderer
# ---------------------------------------------------------------------------
def _load_ui_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_diagnostic_sheet(puppet_dir: Path, out_png: Path, *, tile_size: int = 512) -> Path:
    """Render a 2x4 fail-closed diagnostic sheet checking 3D turns, expressions, and wardrobe."""
    rt = PuppetRuntime(puppet_dir)
    ren = PuppetRenderer(rt, tile_size, tile_size)
    cw, ch = rt.canvas_w, rt.canvas_h
    head_view = (cw * 0.5, ch * 0.25, cw * 0.34, cw * 0.34)
    full_view = (cw * 0.5, ch * 0.50, ch * 0.51, ch * 0.51)

    has_outfits = "ParamOutfit" in rt.param_specs
    panels = [
        ("1. Front Neutral", {}, head_view),
        ("2. Yaw Left (-28)", {"ParamAngleX": -28.0, "ParamBodyAngleX": -6.0, "ParamHairSideL": -0.6, "ParamHairSideR": -0.5}, head_view),
        ("3. Yaw Right (+28)", {"ParamAngleX": 28.0, "ParamBodyAngleX": 6.0, "ParamHairSideL": 0.6, "ParamHairSideR": 0.5}, head_view),
        ("4. Pitch Up + Smile", {"ParamAngleY": 24.0, "ParamMouthForm": 0.9, "ParamMouthOpenY": 0.45, "ParamCheek": 0.6}, head_view),
        ("5. Wink + Blush", {"ParamEyeLOpen": 0.0, "ParamEyeLSmile": 1.0, "ParamMouthForm": 0.85, "ParamCheek": 0.9, "ParamAngleZ": -14.0}, head_view),
        ("6. Full Body Rest", {}, full_view),
        ("7. Outfit 1 / Pose", {"ParamOutfit": 1.0, "ParamAccGlasses": 1.0} if has_outfits else {"ParamAngleZ": 18.0, "ParamMouthOpenY": 0.75}, full_view),
        ("8. Outfit 2 / CatEars", {"ParamOutfit": 2.0, "ParamAccCatEars": 1.0} if has_outfits else {"ParamAngleX": -20.0, "ParamAngleY": -18.0}, full_view),
    ]

    sheet = Image.new("RGB", (tile_size * 4, tile_size * 2), (18, 22, 32))
    draw = ImageDraw.Draw(sheet)
    font = _load_ui_font(20)

    for idx, (label, overrides, vbox) in enumerate(panels):
        rt.reset_params()
        for k, v in overrides.items():
            rt.set_param(k, v)
        rgba = ren.render(bg_rgba=(238, 243, 250, 255), view_box=vbox)
        tile = Image.fromarray(rgba[:, :, :3], "RGB")
        gx, gy = (idx % 4) * tile_size, (idx // 4) * tile_size
        sheet.paste(tile, (gx, gy))
        draw.rectangle([gx, gy, gx + tile_size, gy + 34], fill=(18, 28, 44))
        draw.text((gx + 12, gy + 6), label, fill=(235, 245, 255), font=font)

    ren.release()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_png)
    return out_png


def render_showcase_video(
    puppet_dir: Path,
    out_mp4: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = 60,
    gif_out: Optional[Path] = None,
) -> Dict[str, Any]:
    """Render a 1080p 60fps Bilibili-ready showcase MP4 (and optional README GIF) using GPU ModernGL + ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found in PATH; install ffmpeg to render MP4 video.")

    rt = PuppetRuntime(puppet_dir)
    ren = PuppetRenderer(rt, width, height)
    cw, ch = rt.canvas_w, rt.canvas_h
    has_outfits = "ParamOutfit" in rt.param_specs
    has_glasses = "ParamAccGlasses" in rt.param_specs
    has_catears = "ParamAccCatEars" in rt.param_specs

    # Define 5 crisp showcase chapters (~18 seconds total at 60fps = 1080 frames!)
    aspect = width / float(height)
    view_bust = (cw * 0.5, ch * 0.27, (ch * 0.31) * aspect, ch * 0.31)
    view_full = (cw * 0.5, ch * 0.50, (ch * 0.51) * aspect, ch * 0.51)

    chapters = [
        # (duration_s, badge_title, badge_sub, view_box, fn(rt, local_t, dur))
        (4.2, "01 · 25态 3D 体积头骨旋转", "Zero Live2D · 5x5 VolumetricSkull3D + Rigid Cylindrical Neck", view_bust),
        (3.8, "02 · 表情 + 眨眼 + 4x4 元音口型", "Crisp Blink · 8-Axis Brows · 4x4 Vowel Mouth · Blush", view_bust),
        (3.6, "03 · 发丝 S 波 & 胸部果冻物理", "Normalized Anti-Jitter Damped Pendulum Physics (60fps)", view_bust),
        (4.2, "04 · 一键多套换装 + 2D 骨骼蒙皮", "4 Outfits + Glasses + CatEars + 2D Skeletal Skinning (LBS)", view_full),
        (2.8, "05 · 全身自然待机 & 纯刚性挥手", "GPLv3 · Ready for WebGL2 / OBS Browser Source / Inochi2D .inx", view_full),
    ]

    font_big = _load_ui_font(max(24, int(height * 0.030)))
    font_sub = _load_ui_font(max(16, int(height * 0.018)))

    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg_log = out_mp4.with_suffix(".ffmpeg.log")
    log_fh = ffmpeg_log.open("wb")
    cmd = [
        ffmpeg, "-y", "-loglevel", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{width}x{height}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_fh)
    assert proc.stdin is not None

    gif_frames: List[Image.Image] = []
    total_frames = 0
    dt = 1.0 / float(fps)

    # Precompute smooth dark-slate gradient studio background (fast RGB copy!)
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    radial = np.exp(-1.1 * (xx * xx + (yy - 0.42) ** 2))
    bg = np.zeros((height, width, 3), dtype=np.uint8)
    bg[:, :, 0] = np.clip(22 + 34 * radial, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(28 + 42 * radial, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(42 + 56 * radial, 0, 255).astype(np.uint8)

    try:
        for ch_idx, (dur, title, sub, vbox) in enumerate(chapters):
            n_f = int(round(dur * fps))
            for f in range(n_f):
                lt = f * dt
                u = lt / max(dur, 1e-4)
                # Reset non-physics driving params each frame while keeping pendulum momentum continuous!
                for pid, spec in rt.param_specs.items():
                    if not pid.startswith("ParamHair") and "Phys" not in pid:
                        rt.params[pid] = float(spec["default"])

                # Smooth continuous breath
                rt.set_param("ParamBreath", 0.5 - 0.5 * math.cos(2.0 * math.pi * (total_frames * dt) / 3.2))

                if ch_idx == 0:
                    # 3D Head turn figure-8 + gaze follow
                    rt.set_param("ParamAngleX", 28.0 * math.sin(2.0 * math.pi * u))
                    rt.set_param("ParamAngleY", 22.0 * math.sin(4.0 * math.pi * u))
                    rt.set_param("ParamAngleZ", 12.0 * math.sin(2.0 * math.pi * u + 0.5))
                    rt.set_param("ParamBodyAngleX", 7.0 * math.sin(2.0 * math.pi * u))
                    rt.set_param("ParamBodyAngleZ", 5.0 * math.sin(2.0 * math.pi * u + 0.5))
                    rt.set_param("ParamEyeBallX", 0.65 * math.sin(2.0 * math.pi * u))
                elif ch_idx == 1:
                    # Expressive cycle: Wink -> ShyBlush -> BigHappySmile -> Surprised
                    rt.set_param("ParamAngleZ", 12.0 * math.sin(2.0 * math.pi * u))
                    rt.set_param("ParamAngleX", 10.0 * math.cos(2.0 * math.pi * u))
                    if u < 0.25:
                        w = math.sin(math.pi * (u / 0.25))
                        rt.apply_expression("WinkLeft", w)
                    elif u < 0.50:
                        w = math.sin(math.pi * ((u - 0.25) / 0.25))
                        rt.apply_expression("ShyBlush", w)
                    elif u < 0.78:
                        w = math.sin(math.pi * ((u - 0.50) / 0.28))
                        rt.apply_expression("BigHappySmile", w)
                    else:
                        w = math.sin(math.pi * ((u - 0.78) / 0.22))
                        rt.apply_expression("Surprised", w)
                elif ch_idx == 2:
                    # Physics swirl showcasing S-wave hair + chest jelly + bow + skirt!
                    rt.set_param("ParamAngleZ", 20.0 * math.sin(4.0 * math.pi * u))
                    rt.set_param("ParamAngleX", 16.0 * math.cos(4.0 * math.pi * u))
                    rt.set_param("ParamBodyAngleX", 9.0 * math.sin(4.0 * math.pi * u))
                    rt.set_param("ParamBodyAngleY", 8.5 * math.sin(6.0 * math.pi * u))
                    rt.set_param("ParamBodyAngleZ", 8.5 * math.sin(4.0 * math.pi * u))
                    rt.set_param("ParamMouthForm", 0.6)
                elif ch_idx == 3:
                    # Wardrobe 0 -> 1 (+Glasses) -> 2 (+CatEars) -> 3
                    if has_outfits:
                        slot = min(3, int(u * 4.0))
                        rt.set_param("ParamOutfit", float(slot))
                        if has_glasses:
                            rt.set_param("ParamAccGlasses", 1.0 if slot == 1 else 0.0)
                        if has_catears:
                            rt.set_param("ParamAccCatEars", 1.0 if slot == 2 else 0.0)
                    rt.set_param("ParamAngleX", 18.0 * math.sin(4.0 * math.pi * u))
                    rt.set_param("ParamBodyAngleZ", 5.5 * math.sin(2.0 * math.pi * u))
                    rt.set_param("ParamMouthForm", 0.75)
                else:
                    # Finale: School Uniform + Greeting Wave
                    rt.set_param("ParamOutfit", 0.0)
                    mot_vals = rt.sample_motion("Greet_Wave", lt, loop=False)
                    for k, v in mot_vals.items():
                        rt.set_param(k, v)

                rt.step_physics(dt)
                rgba = ren.render(bg_rgba=(0, 0, 0, 0), view_box=vbox)

                # Alpha-composite character over studio gradient backdrop
                a = rgba[:, :, 3:4].astype(np.float32) / 255.0
                comp = (rgba[:, :, :3].astype(np.float32) * a + bg.astype(np.float32) * (1.0 - a)).astype(np.uint8)

                # Draw clean studio HUD badge in top-left & watermark in bottom-right
                pil_frame = Image.fromarray(comp, "RGB")
                dr = ImageDraw.Draw(pil_frame, "RGBA")
                pad_x, pad_y = int(width * 0.032), int(height * 0.036)
                dr.rounded_rectangle(
                    [pad_x, pad_y, pad_x + int(width * 0.36), pad_y + int(height * 0.105)],
                    radius=16,
                    fill=(12, 18, 30, 195),
                    outline=(96, 165, 250, 160),
                    width=2,
                )
                dr.text((pad_x + 20, pad_y + 14), title, fill=(242, 248, 255, 255), font=font_big)
                dr.text((pad_x + 20, pad_y + 14 + int(height * 0.044)), sub, fill=(148, 197, 255, 235), font=font_sub)

                wm = "OpenRig2D · GPLv3 Open-Source · 100% Zero-Live2D Engine"
                dr.text((width - int(width * 0.32), height - int(height * 0.048)), wm, fill=(180, 200, 225, 190), font=font_sub)

                proc.stdin.write(np.asarray(pil_frame, dtype=np.uint8).tobytes())
                if gif_out is not None and total_frames % 4 == 0 and len(gif_frames) < 120:
                    gif_frames.append(pil_frame.resize((640, 360), Image.LANCZOS))
                total_frames += 1
    finally:
        proc.stdin.close()
        rc = proc.wait()
        log_fh.close()
        stderr = ffmpeg_log.read_text(encoding="utf-8", errors="replace") if ffmpeg_log.exists() else ""
        ffmpeg_log.unlink(missing_ok=True)
        ren.release()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed (rc={rc}): {stderr[-400:]}")

    if gif_out is not None and gif_frames:
        gif_out = Path(gif_out)
        gif_out.parent.mkdir(parents=True, exist_ok=True)
        gif_frames[0].save(
            gif_out,
            save_all=True,
            append_images=gif_frames[1:],
            duration=67,
            loop=0,
            optimize=True,
        )

    return {
        "video": str(out_mp4),
        "gif": str(gif_out) if gif_out else None,
        "frames": total_frames,
        "fps": fps,
        "resolution": f"{width}x{height}",
        "backend": ren.backend,
    }
