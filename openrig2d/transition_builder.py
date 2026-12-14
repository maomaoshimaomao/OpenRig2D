"""Hybrid Start-End Frame Transition Clip Compiler for OpenRig2D (GNU GPL v3).

Combines 60fps real-time 2D rigging with AI Start-End Frame transition videos (Veo / Flow / Pollo / Kling):
  1. `export_transition_keyframes`: Renders pixel-aligned Start (A) and End (B) PNGs on chroma-key
     green (`#00FF00`) or clean solid background so any I2V model produces zero-jump-cut transitions.
  2. `import_transition_video`: Extracts frames from any MP4/MOV/WebM, trims frozen head/tail frames,
     keys out chroma/solid background with automatic spill suppression + spatial 3x3 defringe, packs
     into a single compact GPU WebP Sprite Sheet (avoiding 700MB PNG-sequence VRAM blowups!), and
     atomically registers the transition into `puppet.json`.
  3. `synthesize_preview_transition`: Offline zero-API transition sheet generator for instant CI &
     state-machine testing before dropping in an AI-generated video.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .mesh_builder import defringe_and_bleed_tile
from .runtime_eval import PuppetRenderer, PuppetRuntime


def _parse_params_dict(raw: Optional[Dict[str, float]]) -> Dict[str, float]:
    return {str(k): float(v) for k, v in (raw or {}).items()}


def export_transition_keyframes(
    puppet_dir: Path,
    out_dir: Path,
    *,
    param_id: str,
    from_val: float,
    to_val: float,
    width: int = 768,
    height: int = 1228,
    bg_mode: str = "green",  # "green" (#00FF00) | "white" | "dark"
    extra_params: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Render pixel-aligned Start (A) and End (B) keyframes for Start-End Frame AI video tools."""
    rt = PuppetRuntime(puppet_dir)
    cw, ch = rt.canvas_w, rt.canvas_h
    # Fit exact canvas aspect into (width, height)
    aspect_out = width / float(height)
    aspect_can = cw / float(ch)
    if aspect_out >= aspect_can:
        half_h = ch * 0.5
        half_w = half_h * aspect_out
    else:
        half_w = cw * 0.5
        half_h = half_w / aspect_out
    view_box = (cw * 0.5, ch * 0.5, half_w, half_h)

    bg_map = {
        "green": (0, 255, 0, 255),
        "white": (248, 250, 252, 255),
        "dark": (20, 26, 40, 255),
    }
    bg_rgba = bg_map.get(bg_mode, (0, 255, 0, 255))

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ren = PuppetRenderer(rt, width, height)
    try:
        paths = {}
        for tag, val in (("start", from_val), ("end", to_val)):
            rt.reset_params()
            for k, v in _parse_params_dict(extra_params).items():
                rt.set_param(k, v)
            rt.set_param(param_id, float(val))
            rgba = ren.render(bg_rgba=bg_rgba, view_box=view_box)
            # Composite onto exact solid bg_rgba RGB so I2V models receive clean opaque RGB
            p = out_dir / f"frame_{tag}.png"
            Image.fromarray(rgba[:, :, :3], "RGB").save(p)
            paths[tag] = str(p)
    finally:
        ren.release()

    meta = {
        "param": param_id,
        "from": float(from_val),
        "to": float(to_val),
        "bg_mode": bg_mode,
        "bg_rgb": list(bg_rgba[:3]),
        "size": [width, height],
        "view_box": [round(v, 3) for v in view_box],
        "frame_start": paths["start"],
        "frame_end": paths["end"],
    }
    (out_dir / "transition_keyframes.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def key_chroma_or_solid(rgb: np.ndarray, bg_mode: str = "green", bg_rgb: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
    """Convert an opaque RGB AI-video frame into clean RGBA with spill suppression & smooth alpha."""
    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    if bg_mode == "green":
        # Classic green-screen key: green dominance = g - max(r, b)
        rb_max = np.maximum(r, b)
        g_dom = g - rb_max
        # Smooth alpha ramp: g_dom <= 18 -> fully opaque (255); g_dom >= 78 -> fully transparent (0)
        alpha = np.clip(1.0 - (g_dom - 18.0) / 60.0, 0.0, 1.0)
        # Green despill on rim pixels so hair/skin edges never glow green!
        g_clean = np.minimum(g, rb_max + 8.0)
        out = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
        out[:, :, 0] = rgb[:, :, 0]
        out[:, :, 1] = np.clip(np.where(g_dom > 8.0, g_clean, g), 0, 255).astype(np.uint8)
        out[:, :, 2] = rgb[:, :, 2]
        out[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
        return defringe_and_bleed_tile(out)

    # Solid-color backdrop keying (auto-sample 4 corners if bg_rgb omitted)
    if bg_rgb is None:
        corners = np.concatenate([rgb[:8, :8].reshape(-1, 3), rgb[:8, -8:].reshape(-1, 3)], axis=0)
        bg_c = np.median(corners, axis=0).astype(np.float32)
    else:
        bg_c = np.array(bg_rgb, dtype=np.float32)

    dist = np.sqrt((r - bg_c[0]) ** 2 + (g - bg_c[1]) ** 2 + (b - bg_c[2]) ** 2)
    # Only flood-key background connected to image borders so interior white clothes stay 100% opaque!
    bg_cand = (dist < 38.0).astype(np.uint8)
    h, w = bg_cand.shape
    flood = bg_cand.copy()
    mask_ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if flood[sy, sx] == 1:
            cv2.floodFill(flood, mask_ff, (sx, sy), 2)
    ext_bg = flood == 2
    # Soft feather 3px rim around exterior background
    near_ext = cv2.dilate(ext_bg.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    alpha = np.ones((h, w), dtype=np.float32)
    alpha[ext_bg] = 0.0
    rim = near_ext & (~ext_bg)
    alpha[rim] = np.clip((dist[rim] - 18.0) / 36.0, 0.0, 1.0)

    out = np.empty((h, w, 4), dtype=np.uint8)
    out[:, :, :3] = rgb
    out[:, :, 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
    return defringe_and_bleed_tile(out)


def _trim_frozen_ends(frames_rgb: List[np.ndarray], diff_thresh: float = 1.2) -> List[np.ndarray]:
    """Auto-trim duplicated static head/tail frames emitted by AI video models."""
    if len(frames_rgb) <= 6:
        return frames_rgb
    start = 0
    while start + 1 < len(frames_rgb) - 4:
        d = float(np.mean(np.abs(frames_rgb[start + 1].astype(np.float32) - frames_rgb[start].astype(np.float32))))
        if d > diff_thresh:
            break
        start += 1
    end = len(frames_rgb) - 1
    while end - 1 > start + 3:
        d = float(np.mean(np.abs(frames_rgb[end].astype(np.float32) - frames_rgb[end - 1].astype(np.float32))))
        if d > diff_thresh:
            break
        end -= 1
    return frames_rgb[start : end + 1]


def _pack_sprite_sheet(
    frames_rgba: List[np.ndarray],
    out_webp: Path,
    *,
    max_frame_h: int = 512,
    quality: int = 86,
) -> Dict[str, Any]:
    """Pack RGBA frames into a single compact GPU WebP Sprite Sheet (1 texture -> zero VRAM blowup!)."""
    n = len(frames_rgba)
    fh0, fw0 = frames_rgba[0].shape[:2]
    scale = min(1.0, max_frame_h / float(max(fh0, 1)))
    fw = max(16, int(round(fw0 * scale)))
    fh = max(16, int(round(fh0 * scale)))

    cols = int(math.ceil(math.sqrt(n * (fh / float(max(fw, 1))))))
    cols = max(1, min(n, cols))
    rows = int(math.ceil(n / float(cols)))

    # Ensure WebP dimensions stay comfortably within GPU 4096/8192 limits
    while cols * fw > 4096 or rows * fh > 4096:
        fw = max(16, int(fw * 0.85))
        fh = max(16, int(fh * 0.85))

    sheet = Image.new("RGBA", (cols * fw, rows * fh), (0, 0, 0, 0))
    for i, fr in enumerate(frames_rgba):
        im = Image.fromarray(fr, "RGBA")
        if im.size != (fw, fh):
            im = im.resize((fw, fh), Image.LANCZOS)
        sheet.paste(im, ((i % cols) * fw, (i // cols) * fh))

    out_webp.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_webp.with_suffix(out_webp.suffix + ".tmp_swap")
    sheet.save(tmp, format="WEBP", quality=quality, method=4)
    tmp.replace(out_webp)
    return {
        "cols": cols,
        "rows": rows,
        "frames": n,
        "frame_size": [fw, fh],
        "sheet_size": [cols * fw, rows * fh],
        "bytes": out_webp.stat().st_size,
    }


def _register_transition_in_puppet(puppet_dir: Path, name: str, entry: Dict[str, Any]):
    """Atomically register a transition clip inside `puppet.json`."""
    p_path = Path(puppet_dir) / "puppet.json"
    data = json.loads(p_path.read_text(encoding="utf-8"))
    transitions = data.get("transitions")
    if not isinstance(transitions, dict):
        transitions = {}
    transitions[name] = entry
    data["transitions"] = transitions
    tmp = p_path.with_suffix(".json.tmp_swap")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(p_path)


def import_transition_video(
    puppet_dir: Path,
    video_path: Path,
    *,
    name: str,
    param_id: str,
    from_val: float = 0.0,
    to_val: float = 1.0,
    bg_mode: str = "green",
    max_frames: int = 24,
    duration: float = 0.72,
    max_frame_h: int = 512,
    trim_frozen: bool = True,
) -> Dict[str, Any]:
    """Import an AI Start-End transition video into an `.op2d` puppet as a transparent WebP Sprite Sheet."""
    puppet_dir = Path(puppet_dir).resolve()
    rt = PuppetRuntime(puppet_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")
    raw_frames: List[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            raw_frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    if len(raw_frames) < 2:
        raise RuntimeError(f"Video has too few frames ({len(raw_frames)}): {video_path}")

    if trim_frozen:
        raw_frames = _trim_frozen_ends(raw_frames)

    # Uniformly subsample to <= max_frames while preserving exact first & last frames!
    if len(raw_frames) > max_frames:
        idxs = np.linspace(0, len(raw_frames) - 1, max_frames).round().astype(int)
        raw_frames = [raw_frames[int(i)] for i in idxs]

    rgba_frames = [key_chroma_or_solid(fr, bg_mode=bg_mode) for fr in raw_frames]

    rel_sheet = f"transitions/{name}_sheet.webp"
    pack_info = _pack_sprite_sheet(rgba_frames, puppet_dir / rel_sheet, max_frame_h=max_frame_h)

    # Map frame aspect cleanly to canvas coordinates
    cw, ch = rt.canvas_w, rt.canvas_h
    vh, vw = raw_frames[0].shape[:2]
    aspect_vid = vw / float(vh)
    aspect_can = cw / float(ch)
    if aspect_vid >= aspect_can:
        box_h = ch
        box_w = box_h * aspect_vid
    else:
        box_w = cw
        box_h = box_w / aspect_vid
    canvas_rect = [
        round((cw - box_w) * 0.5, 2),
        round((ch - box_h) * 0.5, 2),
        round(box_w, 2),
        round(box_h, 2),
    ]

    entry = {
        "name": name,
        "param": param_id,
        "from": float(from_val),
        "to": float(to_val),
        "duration": round(float(duration), 3),
        "fps": round(pack_info["frames"] / max(float(duration), 0.05), 2),
        "atlas": rel_sheet,
        "cols": pack_info["cols"],
        "rows": pack_info["rows"],
        "frames": pack_info["frames"],
        "canvas_rect": canvas_rect,
    }
    _register_transition_in_puppet(puppet_dir, name, entry)
    return {"entry": entry, "pack": pack_info}


def synthesize_preview_transition(
    puppet_dir: Path,
    *,
    name: str,
    param_id: str,
    from_val: float = 0.0,
    to_val: float = 1.0,
    frames: int = 18,
    duration: float = 0.55,
    frame_h: int = 512,
) -> Dict[str, Any]:
    """Offline zero-API transition generator: renders a smooth preview WebP sprite sheet directly from the puppet.

    Enables immediate testing of the Hybrid Transition State Machine (forward & reverse) without external video APIs;
    replace anytime with a real AI Start-End video using `import_transition_video(...)`!
    """
    puppet_dir = Path(puppet_dir).resolve()
    rt = PuppetRuntime(puppet_dir)
    cw, ch = rt.canvas_w, rt.canvas_h
    fw = max(64, int(round(frame_h * (cw / ch))))
    fh = int(frame_h)
    view_box = (cw * 0.5, ch * 0.5, cw * 0.5, ch * 0.5)

    ren = PuppetRenderer(rt, fw, fh)
    rgba_frames: List[np.ndarray] = []
    try:
        for i in range(frames):
            u = i / float(max(frames - 1, 1))
            # Smooth cosine ease-in-out with gentle anticipation & follow-through body/head lean!
            ease = 0.5 - 0.5 * math.cos(math.pi * u)
            arc = math.sin(math.pi * u)

            rt.reset_params()
            if param_id == "ParamArmPose":
                # Anticipation shoulder dip & gentle outward swing -> smooth morph -> bright raised follow-through
                rt.set_param("ParamBodyAngleZ", 3.5 * arc)
                rt.set_param("ParamAngleZ", 5.5 * arc)
                rt.set_param("ParamBreath", 0.45 * arc)
                if u < 0.45:
                    # Lowered arm swings outward/upward into transition midpoint
                    rt.set_param("ParamArmPose", 0.0)
                    rt.set_param("ParamArmR", -1.0 * (u / 0.45))
                    rgba = ren.render(bg_rgba=(0, 0, 0, 0), view_box=view_box)
                elif u <= 0.55:
                    # Smooth 2-frame motion-blur alpha blend across midpoint
                    blend = (u - 0.45) / 0.10
                    rt.set_param("ParamArmPose", 0.0)
                    rt.set_param("ParamArmR", -1.0)
                    fr_a = ren.render(bg_rgba=(0, 0, 0, 0), view_box=view_box).astype(np.float32)
                    rt.set_param("ParamArmPose", 1.0)
                    rt.set_param("ParamArmR", -0.85)
                    fr_b = ren.render(bg_rgba=(0, 0, 0, 0), view_box=view_box).astype(np.float32)
                    rgba = np.clip(fr_a * (1.0 - blend) + fr_b * blend, 0, 255).astype(np.uint8)
                else:
                    # Raised arm smoothly settles from -0.85 into resting 0.0 wave-ready pose
                    rt.set_param("ParamArmPose", 1.0)
                    rt.set_param("ParamArmR", -0.85 * (1.0 - (u - 0.55) / 0.45))
                    rgba = ren.render(bg_rgba=(0, 0, 0, 0), view_box=view_box)
            else:
                # Generic smooth parameter transition with subtle spin/anticipation
                rt.set_param("ParamBodyAngleX", 5.0 * arc)
                rt.set_param("ParamAngleZ", 4.0 * arc)
                if abs(u - 0.5) < 0.12:
                    blend = (u - 0.38) / 0.24
                    rt.set_param(param_id, from_val)
                    fr_a = ren.render(bg_rgba=(0, 0, 0, 0), view_box=view_box).astype(np.float32)
                    rt.set_param(param_id, to_val)
                    fr_b = ren.render(bg_rgba=(0, 0, 0, 0), view_box=view_box).astype(np.float32)
                    rgba = np.clip(fr_a * (1.0 - blend) + fr_b * blend, 0, 255).astype(np.uint8)
                else:
                    rt.set_param(param_id, from_val if u < 0.5 else to_val)
                    rgba = ren.render(bg_rgba=(0, 0, 0, 0), view_box=view_box)
            rgba_frames.append(rgba)
    finally:
        ren.release()

    rel_sheet = f"transitions/{name}_sheet.webp"
    pack_info = _pack_sprite_sheet(rgba_frames, puppet_dir / rel_sheet, max_frame_h=frame_h)
    entry = {
        "name": name,
        "param": param_id,
        "from": float(from_val),
        "to": float(to_val),
        "duration": round(float(duration), 3),
        "fps": round(frames / max(float(duration), 0.05), 2),
        "atlas": rel_sheet,
        "cols": pack_info["cols"],
        "rows": pack_info["rows"],
        "frames": pack_info["frames"],
        "canvas_rect": [0.0, 0.0, round(cw, 2), round(ch, 2)],
    }
    _register_transition_in_puppet(puppet_dir, name, entry)
    return {"entry": entry, "pack": pack_info}
