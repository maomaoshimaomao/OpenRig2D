"""Clean-room Open Intermediate Representation (IR) for OpenRig2D (.op2d) Puppets.

100% open JSON + packed PNG atlas format — zero proprietary dependencies.
Supports:
  - Arbitrary 1D parameters with (min, default, max, label_cn)
  - Hierarchical Rotation & Bilinear/Bicubic Warp Deformers with multi-axis keyform grids
  - Triangulated ArtMeshes with per-keyform vertex positions, opacity, blend modes (normal|multiply|add),
    and clip mask references
  - Damped multi-vertex pendulum physics chains (normalized anti-jitter input weights)
  - Expressions (Add / Overwrite / Multiply parameter overrides) & keyframed Motions
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class ParameterSpec:
    id: str
    name: str
    min_val: float
    max_val: float
    default_val: float
    label_cn: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "label_cn": self.label_cn or self.name,
            "min": float(self.min_val),
            "max": float(self.max_val),
            "default": float(self.default_val),
        }


@dataclass
class RotationDeformer:
    id: str
    parent_id: Optional[str]
    origin: Tuple[float, float]  # rest origin in parent space
    axes: List[Tuple[str, List[float]]] = field(default_factory=list)
    # keyforms: list of dicts {"origin": [ox, oy], "angle": deg, "scale": s} in Cartesian product order of axes
    keyforms: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": "rotation",
            "parent": self.parent_id,
            "origin": [round(float(self.origin[0]), 4), round(float(self.origin[1]), 4)],
            "axes": [{"param": p, "keys": [round(float(k), 4) for k in ks]} for p, ks in self.axes],
            "keyforms": self.keyforms,
        }


@dataclass
class WarpDeformer:
    id: str
    parent_id: Optional[str]
    cols: int
    rows: int
    # rest grid corners in canvas space: (x0, y0, bw, bh) -> used to compute local UV of child vertices
    box_canvas: Tuple[float, float, float, float]
    axes: List[Tuple[str, List[float]]] = field(default_factory=list)
    # keyforms: list of flat float arrays [x0,y0, x1,y1, ...] in parent space (length = (rows+1)*(cols+1)*2)
    keyforms: List[List[float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        x0, y0, bw, bh = self.box_canvas
        return {
            "id": self.id,
            "type": "warp",
            "parent": self.parent_id,
            "cols": int(self.cols),
            "rows": int(self.rows),
            "box_canvas": [round(float(x0), 4), round(float(y0), 4), round(float(bw), 4), round(float(bh), 4)],
            "axes": [{"param": p, "keys": [round(float(k), 4) for k in ks]} for p, ks in self.axes],
            "keyforms": [[round(float(v), 4) for v in kf] for kf in self.keyforms],
        }


@dataclass
class SkinBone:
    id: str
    parent: int  # -1 for root bone within SkinDeformer, else index of parent bone
    origin: Tuple[float, float]
    axes: List[Tuple[str, List[float]]] = field(default_factory=list)
    keyforms: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "parent": int(self.parent),
            "origin": [round(float(self.origin[0]), 4), round(float(self.origin[1]), 4)],
            "axes": [{"param": p, "keys": [round(float(k), 4) for k in ks]} for p, ks in self.axes],
            "keyforms": self.keyforms,
        }


@dataclass
class SkinDeformer:
    """True 2D Skeletal Linear Blend Skinning (LBS) Deformer (Spine2D / glTF-style).

    Each child ArtMesh carries sparse per-vertex `(skin_indices, skin_weights)` (2 bones per vertex).
    Produces C2-continuous joint bends (zero 2px paper-doll step!) while keeping rigid distal segments
    (hands/fingers with weight=1.0 on WristBone) 100% 1:1 unstretched!
    """
    id: str
    parent_id: Optional[str]
    bones: List[SkinBone] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": "skin",
            "parent": self.parent_id,
            "bones": [b.to_dict() for b in self.bones],
        }


@dataclass
class ArtMesh:
    id: str
    name: str
    parent_id: Optional[str]
    draw_order: int
    texture_index: int
    positions_canvas: np.ndarray  # (N, 2) float32 in canvas pixels
    positions_local: np.ndarray   # (N, 2) float32 in parent space
    uvs: np.ndarray               # (N, 2) float32 in [0, 1] atlas space
    indices: np.ndarray           # (M, 3) int32 triangle indices
    blend_mode: str = "normal"    # normal | multiply | add
    clip_mask: Optional[str] = None
    opacity_default: float = 1.0
    axes: List[Tuple[str, List[float]]] = field(default_factory=list)
    # Each keyform: {"opacity": float, "positions": optional flat list of (N*2) floats in parent space}
    # If positions omitted on a keyform, rest positions_local are used (huge JSON size savings for opacity-only switches!)
    keyforms: List[Dict[str, Any]] = field(default_factory=list)
    # Optional 2D Skeletal Skinning (LBS) sparse weights when parent is a SkinDeformer:
    # skin_indices: (N, 2) int16 bone indices; skin_weights: (N, 2) float32 weights summing to 1.0
    skin_indices: Optional[np.ndarray] = None
    skin_weights: Optional[np.ndarray] = None

    def to_dict(self) -> dict:
        out = {
            "id": self.id,
            "name": self.name,
            "parent": self.parent_id,
            "draw_order": int(self.draw_order),
            "texture": int(self.texture_index),
            "blend": self.blend_mode,
            "clip_mask": self.clip_mask,
            "opacity_default": round(float(self.opacity_default), 4),
            "positions_local": [round(float(v), 4) for v in self.positions_local.ravel()],
            "uvs": [round(float(v), 6) for v in self.uvs.ravel()],
            "indices": [int(i) for i in self.indices.ravel()],
            "axes": [{"param": p, "keys": [round(float(k), 4) for k in ks]} for p, ks in self.axes],
            "keyforms": self.keyforms,
        }
        if self.skin_indices is not None and self.skin_weights is not None:
            out["skin_indices"] = [int(i) for i in self.skin_indices.ravel()]
            out["skin_weights"] = [round(float(w), 4) for w in self.skin_weights.ravel()]
        return out


@dataclass
class PhysicsChain:
    id: str
    # inputs: [{"param": str, "weight": float (normalized sum <= 100), "type": "x"|"y"|"angle", "reflect": bool}]
    inputs: List[Dict[str, Any]]
    # outputs: [{"param": str, "vertex": int, "scale": float, "weight": float, "reflect": bool}]
    outputs: List[Dict[str, Any]]
    # vertices: [{"length": float, "mobility": float, "delay": float, "acceleration": float}]
    vertices: List[Dict[str, Any]]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "vertices": self.vertices,
        }


def normalize_physics_inputs(inputs: List[Dict[str, Any]], max_total_weight: float = 100.0) -> List[Dict[str, Any]]:
    """Anti-jitter guard: normalize physics input weights so total gain NEVER exceeds 100%."""
    total = sum(abs(float(i["weight"])) for i in inputs)
    if total <= max_total_weight or total <= 1e-6:
        return [dict(i) for i in inputs]
    scale = max_total_weight / total
    out = []
    for item in inputs:
        cp = dict(item)
        cp["weight"] = round(float(item["weight"]) * scale, 2)
        out.append(cp)
    return out


def eval_spline_cosine(t: float, pts: List[Tuple[float, float]]) -> float:
    if t <= pts[0][0]:
        return float(pts[0][1])
    for (t0, v0), (t1, v1) in zip(pts, pts[1:]):
        if t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-6)
            w = 0.5 - 0.5 * math.cos(math.pi * u)
            return float(v0 + (v1 - v0) * w)
    return float(pts[-1][1])


def sample_motion_curves(duration: float, fps: float, curve_specs: Dict[str, List[Tuple[float, float]]]) -> dict:
    """Compact cosine-sampled motion curve JSON (10Hz keyframes, linear interp at 60fps in WebGL2)."""
    curves = []
    dt = 0.1
    n_steps = int(round(duration / dt))
    ts_list = [round(i * dt, 3) for i in range(n_steps)]
    if not ts_list or ts_list[-1] < duration - 1e-4:
        ts_list.append(round(duration, 3))
    for pid, kfs in curve_specs.items():
        vals = [round(eval_spline_cosine(t, kfs), 4) for t in ts_list]
        curves.append({"param": pid, "times": ts_list, "values": vals})
    return {"duration": round(float(duration), 3), "fps": float(fps), "curves": curves}


@dataclass
class PuppetModel:
    name: str
    canvas_width: float
    canvas_height: float
    atlases: List[str]
    parameters: List[ParameterSpec]
    deformers: List[Any]  # RotationDeformer | WarpDeformer in topological parent-before-child order
    meshes: List[ArtMesh]
    physics: List[PhysicsChain] = field(default_factory=list)
    expressions: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)
    motions: Dict[str, dict] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "format": "openrig2d-puppet",
            "version": "1.0",
            "name": self.name,
            "canvas": {"width": float(self.canvas_width), "height": float(self.canvas_height)},
            "atlases": list(self.atlases),
            "parameters": [p.to_dict() for p in self.parameters],
            "deformers": [d.to_dict() for d in self.deformers],
            "meshes": [m.to_dict() for m in sorted(self.meshes, key=lambda x: (x.draw_order, x.id))],
            "physics": [ph.to_dict() for ph in self.physics],
            "expressions": self.expressions,
            "motions": self.motions,
            "metadata": self.metadata,
        }

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Compact separators keep full 104-mesh puppet JSON fast to load over HTTP / GitHub Pages!
        text = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        path.write_text(text, encoding="utf-8")
        return path
