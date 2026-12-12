"""GPLv3-Licensed Synthetic Stylized Demo Character Generator for OpenRig2D.

Generates a clean 20-layer anime-proportioned demo character (512x768) + `manifest.json` +
`character_rig_config.json` with ZERO external art assets so CI (Windows/macOS/Linux) and
any open-source user can run the entire OpenRig2D pipeline -> WebGL2 -> Inochi2D `.inx` in < 2s!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw


def _crop_save(img: Image.Image, out_dir: Path, lid: str, name: str, order: int, *, pad: int = 4, hidden: bool = False) -> dict:
    bb = img.getbbox()
    if bb is None:
        raise ValueError(f"Empty synthetic layer: {lid}")
    x0 = max(0, bb[0] - pad)
    y0 = max(0, bb[1] - pad)
    x1 = min(img.width, bb[2] + pad)
    y1 = min(img.height, bb[3] + pad)
    crop = img.crop((x0, y0, x1, y1))
    fname = f"{lid}.png"
    crop.save(out_dir / fname)
    rec = {
        "id": lid,
        "name": name,
        "path": fname,
        "draw_order": int(order),
        "pixel_size": [crop.width, crop.height],
        "rect": {"left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0},
    }
    if hidden:
        rec["hidden"] = True
    return rec


def generate_synthetic_demo(target_dir: Path) -> Tuple[Path, Path]:
    """Create a complete 20-layer stylized demo character in `target_dir/layers` and config JSON."""
    layers_dir = target_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    W, H = 512, 768

    def blank():
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        return im, ImageDraw.Draw(im)

    layers = []

    # 1. Back hair
    im, d = blank()
    d.ellipse([142, 62, 370, 315], fill=(64, 52, 78, 255))
    layers.append(_crop_save(im, layers_dir, "hair_back_visible", "Back Hair", 100))

    # 2. Legs & Skirt
    im, d = blank()
    d.rounded_rectangle([200, 480, 248, 720], radius=18, fill=(248, 224, 210, 255))
    layers.append(_crop_save(im, layers_dir, "Mesh_thigh_screen_left", "Left Leg", 120))
    im, d = blank()
    d.rounded_rectangle([264, 480, 312, 720], radius=18, fill=(248, 224, 210, 255))
    layers.append(_crop_save(im, layers_dir, "Mesh_thigh_screen_right", "Right Leg", 121))
    im, d = blank()
    d.polygon([(190, 420), (322, 420), (355, 540), (157, 540)], fill=(58, 64, 96, 255))
    layers.append(_crop_save(im, layers_dir, "Mesh_skirt", "Skirt", 140))

    # 3. Arms
    im, d = blank()
    d.rounded_rectangle([140, 290, 186, 470], radius=18, fill=(248, 224, 210, 255))
    layers.append(_crop_save(im, layers_dir, "Mesh_upperarm_screen_left", "Left Arm", 150))
    im, d = blank()
    d.rounded_rectangle([326, 290, 372, 470], radius=18, fill=(248, 224, 210, 255))
    layers.append(_crop_save(im, layers_dir, "Mesh_upperarm_screen_right", "Right Arm", 151))

    # 4. Shirt torso & neck
    im, d = blank()
    d.rounded_rectangle([176, 282, 336, 434], radius=24, fill=(242, 245, 252, 255), outline=(180, 190, 212, 255), width=3)
    layers.append(_crop_save(im, layers_dir, "Mesh_shirt_torso", "Shirt Torso", 160))
    im, d = blank()
    d.rounded_rectangle([232, 232, 280, 300], radius=12, fill=(242, 214, 198, 255))
    layers.append(_crop_save(im, layers_dir, "Neck_ContinuousCoverage", "Neck", 170))

    # 5. Ears & FaceSkin
    im, d = blank()
    d.ellipse([166, 178, 196, 224], fill=(248, 218, 202, 255))
    layers.append(_crop_save(im, layers_dir, "Ear_L_Visible", "Left Ear", 180))
    im, d = blank()
    d.ellipse([316, 178, 346, 224], fill=(248, 218, 202, 255))
    layers.append(_crop_save(im, layers_dir, "Ear_R_Visible", "Right Ear", 181))
    im, d = blank()
    d.ellipse([180, 102, 332, 260], fill=(252, 228, 214, 255))
    layers.append(_crop_save(im, layers_dir, "FaceSkin", "Face Skin", 200))

    # 6. Cheek blush (hidden default)
    im, d = blank()
    d.ellipse([194, 196, 228, 214], fill=(242, 138, 142, 150))
    d.ellipse([284, 196, 318, 214], fill=(242, 138, 142, 150))
    layers.append(_crop_save(im, layers_dir, "CheekBlush_Overlay", "Cheek Blush", 210, hidden=True))

    # 7. Eyes L/R (Sclera, Iris, Highlight, Closed Line)
    for side, cx in (("left", 224), ("right", 288)):
        im, d = blank()
        d.ellipse([cx - 18, 168, cx + 18, 196], fill=(252, 252, 255, 255))
        layers.append(_crop_save(im, layers_dir, f"eye_screen_{side}_white_complete", f"{side} Sclera", 220))
        im, d = blank()
        d.ellipse([cx - 11, 170, cx + 11, 194], fill=(116, 72, 92, 255))
        d.ellipse([cx - 5, 176, cx + 5, 188], fill=(48, 28, 42, 255))
        layers.append(_crop_save(im, layers_dir, f"eye_screen_{side}_iris", f"{side} Iris", 225))
        im, d = blank()
        d.ellipse([cx - 6, 173, cx, 179], fill=(255, 255, 255, 235))
        layers.append(_crop_save(im, layers_dir, f"eye_screen_{side}_highlight", f"{side} Highlight", 228))
        im, d = blank()
        d.arc([cx - 18, 172, cx + 18, 196], start=195, end=345, fill=(62, 42, 54, 255), width=4)
        layers.append(_crop_save(im, layers_dir, f"eye_screen_{side}_closed_line", f"{side} Closed", 232, hidden=True))

    # 8. Brows, Mouth, Bangs
    im, d = blank()
    d.line([(204, 154), (242, 150)], fill=(72, 54, 78, 255), width=4)
    layers.append(_crop_save(im, layers_dir, "brow_screen_left", "Left Brow", 240))
    im, d = blank()
    d.line([(270, 150), (308, 154)], fill=(72, 54, 78, 255), width=4)
    layers.append(_crop_save(im, layers_dir, "brow_screen_right", "Right Brow", 241))

    im, d = blank()
    d.ellipse([240, 218, 272, 238], fill=(132, 58, 72, 255))
    layers.append(_crop_save(im, layers_dir, "mouth_cavity", "Mouth Cavity", 245, hidden=True))
    im, d = blank()
    d.arc([240, 214, 272, 232], start=15, end=165, fill=(116, 62, 70, 255), width=3)
    layers.append(_crop_save(im, layers_dir, "mouth_closed_line", "Mouth Line", 248))

    im, d = blank()
    d.polygon([(170, 120), (256, 78), (342, 120), (332, 168), (296, 148), (256, 174), (216, 148), (180, 168)], fill=(78, 64, 96, 255))
    layers.append(_crop_save(im, layers_dir, "FringeMiddle", "Front Bangs", 260))

    manifest = {
        "character_name": "OpenRig_SyntheticDemo",
        "canvas": {"width": W, "height": H},
        "layers": layers,
    }
    manifest_path = layers_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cfg = {
        "schema_version": 1,
        "character_name": "OpenRig_SyntheticDemo",
        "canvas": {"width": float(W), "height": float(H)},
        "skull": {
            "u0": 256.0, "v0": 176.0, "v_center": 182.0, "v_pivot": 200.0,
            "head_scale": 0.48, "head_roll_pivot": [256.0, 260.0], "head_roll_max_deg": 16.0,
            "orbit_left": [224.0, 182.0], "orbit_right": [288.0, 182.0], "mouth_center": [256.0, 224.0],
        },
        "body_pivots": {
            "pelvis": [256.0, 440.0], "torso_roll": [256.0, 410.0],
            "hip_left": [224.0, 480.0], "hip_right": [288.0, 480.0],
            "shoulder_left": [172.0, 305.0], "shoulder_right": [340.0, 305.0],
        },
        "blend_modes": {"multiply_meshes": [], "add_meshes": ["eye_screen_left_highlight", "eye_screen_right_highlight"]},
        "wardrobe": {"outfits": {}, "accessories": []},
    }
    cfg_path = target_dir / "character_rig_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return layers_dir, cfg_path
