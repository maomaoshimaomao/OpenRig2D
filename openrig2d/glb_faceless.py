"""Clean-Room GLB Faceless Head Stripper & 3D Landmark Extractor for OpenRig2D Euclid-3D Mode.

Takes a rigged glTF 2.0 binary (.glb) character model, measures exact 3D facial
landmarks from its original 3D eye/brow/mouth meshes, and cleanly strips ONLY
those 3D facial feature meshes/primitives while preserving:
  - Full 3D skeleton, skins, and animations
  - Watertight continuous head/face shell (e.g. Face.continuous)
  - Floating 3D bangs, ears, hair, accessories, clothing, and body

Outputs:
  - <out>.glb        Clean faceless 3D character ready for 2D-on-3D face projection
  - <out>.meta.json  Exact 3D head/eye/brow/mouth calibration metadata for Euclid-3D player
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_STRIP_NODE_TOKENS = (
    "ocular",
    "eyeball",
    "eyelid",
    "eyelash",
    "upper.lash",
    "lower.lash",
    "lash",
    "eyebrow",
    "brow",
    "lip.lower",
    "lip.upper",
    "mouth",
    "teeth",
    "tongue",
)

DEFAULT_STRIP_MAT_TOKENS = (
    "brow",
    "lash",
    "eyeline",
    "eyewhite",
    "eyelid",
    "eyehighlight",
    "eyeextra",
    "iris",
    "pupil",
    "lip",
    "mouth",
)

DEFAULT_KEEP_FACE_TOKENS = (
    "face.continuous",
    "face_continuous",
    "face.portrait",
    "face_skin",
    "head_skin",
    "skin_face",
)


def _read_glb(path: Path) -> Tuple[Dict[str, Any], bytes]:
    raw = path.read_bytes()
    if len(raw) < 20:
        raise ValueError(f"Invalid GLB (too small): {path}")
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF" or version != 2:
        raise ValueError(f"Unsupported GLB header: magic={magic!r}, version={version}")

    offset = 12
    gltf: Optional[Dict[str, Any]] = None
    bin_chunk = b""
    while offset + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, offset)
        offset += 8
        chunk_data = raw[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            gltf = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = chunk_data
    if gltf is None:
        raise ValueError(f"Missing JSON chunk in GLB: {path}")
    return gltf, bin_chunk


def _write_glb(path: Path, gltf: Dict[str, Any], bin_chunk: bytes) -> None:
    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad

    bin_pad = (4 - (len(bin_chunk) % 4)) % 4
    bin_bytes = bin_chunk + (b"\x00" * bin_pad)

    total_len = 12 + 8 + len(json_bytes) + (8 + len(bin_bytes) if bin_bytes else 0)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, total_len)
    out += struct.pack("<II", len(json_bytes), 0x4E4F534A)
    out += json_bytes
    if bin_bytes:
        out += struct.pack("<II", len(bin_bytes), 0x004E4942)
        out += bin_bytes

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def _read_vec3_accessor(gltf: Dict[str, Any], bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = int(acc["count"])
    stride = bv.get("byteStride", 12)
    raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=count * stride, offset=offset)
    arr = np.lib.stride_tricks.as_strided(raw, shape=(count, 12), strides=(stride, 1)).copy()
    return arr.view(np.float32).reshape(count, 3)


def _matches_any(name: str, tokens: Sequence[str]) -> bool:
    low = (name or "").lower()
    return any(tok in low for tok in tokens)


def _node_world_translations(gltf: Dict[str, Any]) -> Dict[int, np.ndarray]:
    nodes = gltf.get("nodes", [])
    parent_map: Dict[int, int] = {}
    for idx, node in enumerate(nodes):
        for ch in node.get("children", []):
            parent_map[int(ch)] = idx

    cache: Dict[int, np.ndarray] = {}

    def _pos(i: int) -> np.ndarray:
        if i in cache:
            return cache[i]
        t = np.array(nodes[i].get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        if i in parent_map:
            t = t + _pos(parent_map[i])
        cache[i] = t
        return t

    for idx in range(len(nodes)):
        _pos(idx)
    return cache


def strip_face_features_glb(
    src_glb: Path,
    out_glb: Path,
    meta_out: Optional[Path] = None,
    strip_node_tokens: Sequence[str] = DEFAULT_STRIP_NODE_TOKENS,
    strip_mat_tokens: Sequence[str] = DEFAULT_STRIP_MAT_TOKENS,
    keep_face_tokens: Sequence[str] = DEFAULT_KEEP_FACE_TOKENS,
) -> Dict[str, Any]:
    """Strip 3D eye/brow/mouth meshes/primitives from a GLB and export calibration metadata."""
    gltf, bin_chunk = _read_glb(src_glb)
    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    materials = gltf.get("materials", [])

    # 1) Measure 3D landmarks BEFORE stripping
    eye_boxes: List[Tuple[np.ndarray, np.ndarray]] = []
    brow_boxes: List[Tuple[np.ndarray, np.ndarray]] = []
    mouth_boxes: List[Tuple[np.ndarray, np.ndarray]] = []
    face_box: Optional[Tuple[np.ndarray, np.ndarray]] = None
    face_mesh_name = ""
    face_node_name = ""
    face_mat_name = ""

    for ni, node in enumerate(nodes):
        mi = node.get("mesh")
        if mi is None:
            continue
        mesh = meshes[mi]
        nname = node.get("name", "")
        mname = mesh.get("name", "")
        combined = f"{nname} {mname}".lower()

        for pr in mesh.get("primitives", []):
            if "POSITION" not in pr.get("attributes", {}):
                continue
            mat_idx = pr.get("material")
            mat_name = materials[mat_idx].get("name", "") if mat_idx is not None else ""
            pos = _read_vec3_accessor(gltf, bin_chunk, pr["attributes"]["POSITION"])
            if len(pos) == 0:
                continue
            pmin, pmax = pos.min(axis=0), pos.max(axis=0)

            if _matches_any(f"{combined} {mat_name}", keep_face_tokens) and face_box is None:
                face_box = (pmin, pmax)
                face_mesh_name = mname
                face_node_name = nname
                face_mat_name = mat_name

            if any(k in f"{combined} {mat_name}".lower() for k in ("ocular", "eyeball", "iris")):
                eye_boxes.append((pmin, pmax))
            elif "brow" in f"{combined} {mat_name}".lower():
                brow_boxes.append((pmin, pmax))
            elif any(k in f"{combined} {mat_name}".lower() for k in ("lip", "mouth")):
                mouth_boxes.append((pmin, pmax))

    # 2) Identify nodes & primitives to strip
    stripped_nodes: List[str] = []
    stripped_primitives: List[str] = []
    removed_node_indices: set[int] = set()

    for ni, node in enumerate(nodes):
        mi = node.get("mesh")
        if mi is None:
            continue
        mesh = meshes[mi]
        nname = node.get("name", "")
        mname = mesh.get("name", "")
        if _matches_any(f"{nname} {mname}", keep_face_tokens):
            continue
        if _matches_any(f"{nname} {mname}", strip_node_tokens):
            removed_node_indices.add(ni)
            stripped_nodes.append(nname or mname)
            continue

        # Also inspect individual primitives inside combined body/hair meshes (e.g. LY.Brows)
        orig_prims = mesh.get("primitives", [])
        kept_prims = []
        for pi, pr in enumerate(orig_prims):
            mat_idx = pr.get("material")
            mat_name = materials[mat_idx].get("name", "") if mat_idx is not None else ""
            if not _matches_any(mat_name, keep_face_tokens) and _matches_any(mat_name, strip_mat_tokens):
                stripped_primitives.append(f"{mname}[{pi}]:{mat_name}")
            else:
                kept_prims.append(pr)
        if len(kept_prims) != len(orig_prims):
            if kept_prims:
                mesh["primitives"] = kept_prims
            else:
                removed_node_indices.add(ni)
                stripped_nodes.append(nname or mname)

    # Remove references to stripped mesh-only leaf nodes from scenes and parent children
    if removed_node_indices:
        for sc in gltf.get("scenes", []):
            if "nodes" in sc:
                sc["nodes"] = [i for i in sc["nodes"] if i not in removed_node_indices]
        for node in nodes:
            if "children" in node:
                node["children"] = [i for i in node["children"] if i not in removed_node_indices]
        # Clear mesh reference on removed nodes so node indices & skin joints stay 100% intact
        for ni in removed_node_indices:
            nodes[ni].pop("mesh", None)
            nodes[ni].pop("skin", None)

    _write_glb(out_glb, gltf, bin_chunk)

    # 3) Compute calibration landmarks
    world_pos = _node_world_translations(gltf)
    head_bone_name = "Head"
    head_bone_pos = [0.0, 1.14, 0.0]
    joint_names: List[str] = []
    if gltf.get("skins"):
        for ji in gltf["skins"][0].get("joints", []):
            jname = nodes[ji].get("name", "")
            joint_names.append(jname)
            if "head" in jname.lower():
                head_bone_name = jname
                head_bone_pos = [round(float(v), 5) for v in world_pos[ji]]

    # Eye centers & distance
    if len(eye_boxes) >= 2:
        centers = sorted([(b[0] + b[1]) * 0.5 for b in eye_boxes], key=lambda c: c[0])
        left_eye = centers[0]
        right_eye = centers[-1]
        eye_mid = (left_eye + right_eye) * 0.5
        eye_dist = float(abs(right_eye[0] - left_eye[0]))
        eye_z = float(max(b[1][2] for b in eye_boxes))
    elif face_box is not None:
        fmin, fmax = face_box
        eye_mid = np.array([(fmin[0] + fmax[0]) * 0.5, fmin[1] + (fmax[1] - fmin[1]) * 0.37, fmax[2] * 0.82])
        eye_dist = float((fmax[0] - fmin[0]) * 0.46)
        eye_z = float(fmax[2] * 0.85)
    else:
        eye_mid = np.array([0.0, 1.24, 0.075])
        eye_dist = 0.081
        eye_z = 0.08

    if mouth_boxes:
        mmin = np.min([b[0] for b in mouth_boxes], axis=0)
        mmax = np.max([b[1] for b in mouth_boxes], axis=0)
        mouth_center = (mmin + mmax) * 0.5
    else:
        mouth_center = eye_mid + np.array([0.0, -eye_dist * 0.64, 0.0])

    if brow_boxes:
        bmin = np.min([b[0] for b in brow_boxes], axis=0)
        bmax = np.max([b[1] for b in brow_boxes], axis=0)
        brow_y = float((bmin[1] + bmax[1]) * 0.5)
    else:
        brow_y = float(eye_mid[1] + eye_dist * 0.35)

    meta: Dict[str, Any] = {
        "source_glb": src_glb.name,
        "faceless_glb": out_glb.name,
        "face_node_name": face_node_name,
        "face_mesh_name": face_mesh_name,
        "face_material_name": face_mat_name,
        "head_bone_name": head_bone_name,
        "head_bone_pos": head_bone_pos,
        "joints": joint_names,
        "landmarks": {
            "face_bbox_min": [round(float(v), 5) for v in face_box[0]] if face_box else None,
            "face_bbox_max": [round(float(v), 5) for v in face_box[1]] if face_box else None,
            "eye_center": [round(float(v), 5) for v in eye_mid],
            "eye_distance": round(eye_dist, 5),
            "eye_front_z": round(eye_z, 5),
            "brow_y": round(brow_y, 5),
            "mouth_center": [round(float(v), 5) for v in mouth_center],
        },
        "stripped_nodes": stripped_nodes,
        "stripped_primitives": stripped_primitives,
    }

    target_meta = meta_out or out_glb.with_suffix(".meta.json")
    target_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta
