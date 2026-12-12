"""Inochi2D (.inx / .inp) Clean-Room Exporter for OpenRig2D (Output B).

Exports any compiled OpenRig2D `.op2d` puppet (`puppet.json` + `atlas_0.png`) into the open
Inochi2D v0.8.x binary container format (BSD-2-Clause ecosystem — Inochi Creator / Inochi Session):
  - Magic header `TRNSRTS\\0`
  - Big-Endian uint32 JSON length + UTF-8 JSON payload (`meta`, `physics`, `nodes`, `param`, `automation`)
  - Section marker `TEX_SECT` + Big-Endian uint32 texture count + `[uint32_be len, uint8 enc=0(PNG), png_bytes]`
  - Full triangulated `Part` meshes with centered coordinates, UVs, zsort, blend_mode, clipping `masks`,
    and baked `param` deform/opacity bindings (Head Yaw/Pitch/Roll, Eye Blink, Mouth Open, Outfit Switch)
    evaluated directly from OpenRig2D's `PuppetRuntime`!
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .runtime_eval import PuppetRuntime

NO_TEXTURE = 4294967295


def _stable_uuid(seed: str) -> int:
    """Deterministic positive 32-bit unsigned integer UUID for Inochi2D nodes & params."""
    digest = hashlib.sha256(seed.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return max(1, min(val, 4294967290))


def _map_blend_mode(blend: str) -> str:
    if blend == "multiply":
        return "Multiply"
    if blend == "add":
        return "LinearDodge"
    return "Normal"


def _bake_1d_param(
    rt: PuppetRuntime,
    inochi_name: str,
    op_param: str,
    keys: List[float],
    uuid_by_mesh: Dict[str, int],
    rest_pos_by_mesh: Dict[str, np.ndarray],
    rest_op_by_mesh: Dict[str, float],
    *,
    is_opacity_only: bool = False,
) -> Dict[str, Any]:
    """Bake a 1D Inochi2D parameter binding by sampling OpenRig2D's exact runtime."""
    n = len(keys)
    kmin, kmax = float(keys[0]), float(keys[-1])
    span = max(kmax - kmin, 1e-6)
    axis_pts = [[round((k - kmin) / span, 5) for k in keys], [0.0]]
    default_v = float(rt.param_specs.get(op_param, {}).get("default", kmin))

    deform_samples: Dict[str, List[List[List[float]]]] = {}
    opacity_samples: Dict[str, List[float]] = {}

    for k in keys:
        rt.reset_params()
        rt.set_param(op_param, k)
        evals = {m["id"]: m for m in rt.evaluate_meshes()}
        for mid in uuid_by_mesh:
            ev = evals.get(mid)
            if ev is None:
                op = 0.0
                delta = np.zeros_like(rest_pos_by_mesh[mid])
            else:
                op = float(ev["opacity"])
                delta = ev["positions"] - rest_pos_by_mesh[mid]
            opacity_samples.setdefault(mid, []).append(op)
            if not is_opacity_only:
                deform_samples.setdefault(mid, []).append([[round(float(dx), 3), round(float(dy), 3)] for dx, dy in delta])

    bindings: List[Dict[str, Any]] = []
    for mid, muuid in uuid_by_mesh.items():
        ops = opacity_samples[mid]
        if max(abs(o - rest_op_by_mesh[mid]) for o in ops) > 0.01:
            bindings.append({
                "node": muuid,
                "param_name": "opacity",
                "values": [[round(o, 4)] for o in ops],
                "isSet": [[True] for _ in range(n)],
                "interpolate_mode": "Linear",
            })
        if not is_opacity_only and mid in deform_samples:
            # Only attach deform binding if vertices actually move (> 0.25px)
            max_disp = max(
                (abs(pt[0]) + abs(pt[1]) for frame in deform_samples[mid] for pt in frame),
                default=0.0,
            )
            if max_disp > 0.25:
                bindings.append({
                    "node": muuid,
                    "param_name": "deform",
                    "values": [[frame] for frame in deform_samples[mid]],
                    "isSet": [[True] for _ in range(n)],
                    "interpolate_mode": "Linear",
                })

    return {
        "uuid": _stable_uuid(f"param:{inochi_name}"),
        "name": inochi_name,
        "is_vec2": False,
        "min": [kmin, 0.0],
        "max": [kmax, 1.0],
        "defaults": [default_v, 0.0],
        "axis_points": axis_pts,
        "bindings": bindings,
    }


def _bake_2d_param(
    rt: PuppetRuntime,
    inochi_name: str,
    param_x: str,
    keys_x: List[float],
    param_y: str,
    keys_y: List[float],
    uuid_by_mesh: Dict[str, int],
    rest_pos_by_mesh: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Bake a 2D Inochi2D parameter (e.g. Head::Yaw-Pitch) into a grid of deform bindings."""
    nx, ny = len(keys_x), len(keys_y)
    xmin, xmax = float(keys_x[0]), float(keys_x[-1])
    ymin, ymax = float(keys_y[0]), float(keys_y[-1])
    axis_pts = [
        [round((x - xmin) / max(xmax - xmin, 1e-6), 5) for x in keys_x],
        [round((y - ymin) / max(ymax - ymin, 1e-6), 5) for y in keys_y],
    ]

    # grid[mid][ix][iy] -> list of [dx, dy]
    grid_by_mesh: Dict[str, List[List[List[List[float]]]]] = {
        mid: [[[] for _ in range(ny)] for _ in range(nx)] for mid in uuid_by_mesh
    }
    max_disp_by_mesh: Dict[str, float] = {mid: 0.0 for mid in uuid_by_mesh}

    for ix, vx in enumerate(keys_x):
        for iy, vy in enumerate(keys_y):
            rt.reset_params()
            rt.set_param(param_x, vx)
            rt.set_param(param_y, vy)
            evals = {m["id"]: m for m in rt.evaluate_meshes()}
            for mid in uuid_by_mesh:
                ev = evals.get(mid)
                if ev is None:
                    delta = np.zeros_like(rest_pos_by_mesh[mid])
                else:
                    delta = ev["positions"] - rest_pos_by_mesh[mid]
                dmax = float(np.max(np.abs(delta))) if len(delta) else 0.0
                if dmax > max_disp_by_mesh[mid]:
                    max_disp_by_mesh[mid] = dmax
                grid_by_mesh[mid][ix][iy] = [[round(float(dx), 3), round(float(dy), 3)] for dx, dy in delta]

    bindings: List[Dict[str, Any]] = []
    for mid, muuid in uuid_by_mesh.items():
        if max_disp_by_mesh[mid] <= 0.25:
            continue
        bindings.append({
            "node": muuid,
            "param_name": "deform",
            "values": grid_by_mesh[mid],
            "isSet": [[True for _ in range(ny)] for _ in range(nx)],
            "interpolate_mode": "Linear",
        })

    return {
        "uuid": _stable_uuid(f"param:{inochi_name}"),
        "name": inochi_name,
        "is_vec2": True,
        "min": [xmin, ymin],
        "max": [xmax, ymax],
        "defaults": [0.0, 0.0],
        "axis_points": axis_pts,
        "bindings": bindings,
    }


def export_inochi2d(puppet_dir: Path, out_path: Path, *, bake_params: bool = True) -> Dict[str, Any]:
    """Export an OpenRig2D `.op2d` folder to a spec-compliant Inochi2D `.inx` / `.inp` binary file."""
    rt = PuppetRuntime(puppet_dir)
    cx = rt.canvas_w * 0.5
    cy = rt.canvas_h * 0.5

    uuid_by_mesh: Dict[str, int] = {m["id"]: _stable_uuid(f"part:{m['id']}") for m in rt.meshes}
    rest_pos_by_mesh: Dict[str, np.ndarray] = {}
    rest_op_by_mesh: Dict[str, float] = {}

    rt.reset_params()
    rest_evals = {m["id"]: m for m in rt.evaluate_meshes()}

    part_nodes: List[Dict[str, Any]] = []
    for m in rt.meshes:
        mid = m["id"]
        muuid = uuid_by_mesh[mid]
        pos_rest = m["_pos_rest"]
        rest_pos_by_mesh[mid] = pos_rest.copy()
        rest_op = float(rest_evals[mid]["opacity"]) if mid in rest_evals else float(m.get("opacity_default", 1.0))
        rest_op_by_mesh[mid] = rest_op

        # Center coordinates around (cx, cy) per Inochi2D's model-space origin
        verts_centered = pos_rest.copy()
        verts_centered[:, 0] -= cx
        verts_centered[:, 1] -= cy

        masks = []
        cm = m.get("clip_mask")
        if cm and cm in uuid_by_mesh:
            masks.append({"source": uuid_by_mesh[cm], "mode": "Mask"})

        part_nodes.append({
            "uuid": muuid,
            "name": m["name"] or mid,
            "type": "Part",
            "enabled": True,
            "zsort": round(-float(m["draw_order"]) * 0.1, 4),
            "transform": {"trans": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0]},
            "lockToRoot": False,
            "mesh": {
                "verts": [round(float(v), 3) for v in verts_centered.ravel()],
                "uvs": [round(float(v), 6) for v in m["_uvs"].ravel()],
                "indices": [int(i) for i in m["_indices"].ravel()],
                "origin": [0.0, 0.0],
            },
            "textures": [0, NO_TEXTURE, NO_TEXTURE],
            "blend_mode": _map_blend_mode(m.get("blend", "normal")),
            "tint": [1.0, 1.0, 1.0],
            "screenTint": [0.0, 0.0, 0.0],
            "emissionStrength": 1.0,
            "mask_threshold": 0.5,
            "opacity": round(rest_op, 4),
            "masks": masks,
        })

    params_out: List[Dict[str, Any]] = []
    if bake_params:
        params_out.append(_bake_2d_param(rt, "Head::Yaw-Pitch", "ParamAngleX", [-30.0, 0.0, 30.0], "ParamAngleY", [-30.0, 0.0, 30.0], uuid_by_mesh, rest_pos_by_mesh))
        params_out.append(_bake_1d_param(rt, "Head::Roll", "ParamAngleZ", [-30.0, 0.0, 30.0], uuid_by_mesh, rest_pos_by_mesh, rest_op_by_mesh))
        params_out.append(_bake_2d_param(rt, "Body::Yaw-Pitch", "ParamBodyAngleX", [-10.0, 0.0, 10.0], "ParamBodyAngleY", [-10.0, 0.0, 10.0], uuid_by_mesh, rest_pos_by_mesh))
        params_out.append(_bake_1d_param(rt, "Eye::Left::Blink", "ParamEyeLOpen", [0.0, 1.0], uuid_by_mesh, rest_pos_by_mesh, rest_op_by_mesh))
        params_out.append(_bake_1d_param(rt, "Eye::Right::Blink", "ParamEyeROpen", [0.0, 1.0], uuid_by_mesh, rest_pos_by_mesh, rest_op_by_mesh))
        params_out.append(_bake_1d_param(rt, "Mouth::Open", "ParamMouthOpenY", [0.0, 1.0], uuid_by_mesh, rest_pos_by_mesh, rest_op_by_mesh))
        params_out.append(_bake_1d_param(rt, "Mouth::Smile", "ParamMouthForm", [-1.0, 0.0, 1.0], uuid_by_mesh, rest_pos_by_mesh, rest_op_by_mesh))
        params_out.append(_bake_1d_param(rt, "Face::Blush", "ParamCheek", [0.0, 1.0], uuid_by_mesh, rest_pos_by_mesh, rest_op_by_mesh, is_opacity_only=True))
        if "ParamOutfit" in rt.param_specs:
            max_o = int(round(rt.param_specs["ParamOutfit"]["max"]))
            params_out.append(
                _bake_1d_param(
                    rt,
                    "Wardrobe::Outfit",
                    "ParamOutfit",
                    [float(i) for i in range(max_o + 1)],
                    uuid_by_mesh,
                    rest_pos_by_mesh,
                    rest_op_by_mesh,
                    is_opacity_only=True,
                )
            )

    payload = {
        "meta": {
            "name": rt.name,
            "version": "1.0-alpha",
            "rigger": "OpenRig2D (GPLv3)",
            "artist": "",
            "rights": None,
            "copyright": "",
            "licenseURL": "",
            "contact": "",
            "reference": "",
            "thumbnailId": NO_TEXTURE,
            "preservePixels": False,
        },
        "physics": {"pixelsPerMeter": 1000.0, "gravity": 9.8},
        "nodes": {
            "uuid": _stable_uuid("node:Root"),
            "name": "Root",
            "type": "Node",
            "enabled": True,
            "zsort": 0.0,
            "transform": {"trans": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "scale": [1.0, 1.0]},
            "lockToRoot": False,
            "children": part_nodes,
        },
        "param": params_out,
        "automation": [],
    }

    payload_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    atlas_bytes = (rt.puppet_dir / rt.data["atlases"][0]).read_bytes()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp_swap")
    with tmp_path.open("wb") as f:
        # 1. TRNSRTS header + JSON payload
        f.write(b"TRNSRTS\x00")
        f.write(struct.pack(">I", len(payload_bytes)))
        f.write(payload_bytes)
        # 2. TEX_SECT header + 1 PNG texture
        f.write(b"TEX_SECT")
        f.write(struct.pack(">I", 1))
        f.write(struct.pack(">I", len(atlas_bytes)))
        f.write(bytes([0]))  # 0 = PNG encoding per Inochi2D spec
        f.write(atlas_bytes)
    tmp_path.replace(out_path)

    return {
        "output": str(out_path),
        "bytes": out_path.stat().st_size,
        "parts": len(part_nodes),
        "params": len(params_out),
        "textures": 1,
    }


def read_inochi2d_header(path: Path) -> Tuple[Dict[str, Any], int]:
    """Verify and parse an `.inx`/`.inp` binary container; returns `(payload_dict, texture_count)`."""
    raw = Path(path).read_bytes()
    if len(raw) < 20 or raw[:8] != b"TRNSRTS\x00":
        raise ValueError("Invalid Inochi2D magic header (expected TRNSRTS\\0)")
    json_len = struct.unpack(">I", raw[8:12])[0]
    pos = 12 + json_len
    payload = json.loads(raw[12:pos].decode("utf-8"))
    if raw[pos : pos + 8] != b"TEX_SECT":
        raise ValueError("Missing TEX_SECT section header")
    tex_count = struct.unpack(">I", raw[pos + 8 : pos + 12])[0]
    cursor = pos + 12
    for _ in range(tex_count):
        tlen = struct.unpack(">I", raw[cursor : cursor + 4])[0]
        enc = raw[cursor + 4]
        if enc != 0:
            raise ValueError(f"Unsupported texture encoding byte: {enc}")
        png_head = raw[cursor + 5 : cursor + 13]
        if png_head != b"\x89PNG\r\n\x1a\n":
            raise ValueError("Texture payload is not valid PNG bytes")
        cursor += 5 + tlen
    return payload, tex_count
