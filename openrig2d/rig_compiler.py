"""Clean-Room End-to-End 2D Auto-Rigging Compiler for OpenRig2D (.op2d).

Compiles any layered character directory (`manifest.json` + RGBA PNGs + `character_rig_config.json`)
into an open, self-contained `.op2d` puppet bundle (`puppet.json`, `atlas_0.png`,
`base_fingerprint.json`, `release_manifest.json`) with ZERO proprietary dependencies.

Features:
  - Strict Gate 0..7 pixel/manifest QA before building
  - Pure-Python alpha-masked adaptive triangulation + 4096 gutter-bleed atlas packing (~1.5s)
  - Hierarchical Rotation + 5x5 VolumetricSkull3D Warp Deformer tree (grounded legs, waist-locked
    skirt, dual-mound soft-body chest jelly with Jacobian guard, arms + raised-arm crossfade,
    3D head dome, ears with smooth tuck, eyes/blinks/smiles/gaze, 8-axis brows, 4x3 mouth,
    5-shell hair + S-wave strand physics, 4-outfit wardrobe + accessories)
  - Anti-jitter normalized multi-pendulum physics chains (total input gain <= 100%)
  - 22 Expressions + 15 Motions (webcam-safe Idle_BreathBlink)
  - Incremental modes (`qa`, `expressions`, `rig`, `textures`, `full`) with atomic staging & publish
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .layer_qa import compute_layers_fingerprint, load_rgba, run_qa
from .mesh_builder import TriangulatedLayer, pack_texture_atlas, triangulate_layer_alpha
from .rig_ir import (
    ArtMesh,
    ParameterSpec,
    PhysicsChain,
    PuppetModel,
    RotationDeformer,
    SkinBone,
    SkinDeformer,
    WarpDeformer,
    normalize_physics_inputs,
    sample_motion_curves,
)
from .rig_math import VolumetricSkull3D, asymmetric_blink_keyframes, lattice_min_area_ratio, smootherstep, smoothstep


# ---------------------------------------------------------------------------
# Standard parameter catalog
# ---------------------------------------------------------------------------
def build_standard_parameters(cfg: Dict[str, Any], present_ids: set[str]) -> List[ParameterSpec]:
    params = [
        ParameterSpec("ParamAngleX", "Head Yaw", -30.0, 30.0, 0.0, "头部左右转"),
        ParameterSpec("ParamAngleY", "Head Pitch", -30.0, 30.0, 0.0, "头部上下抬"),
        ParameterSpec("ParamAngleZ", "Head Roll", -30.0, 30.0, 0.0, "头部歪头"),
        ParameterSpec("ParamBodyAngleX", "Body Yaw", -10.0, 10.0, 0.0, "身体左右转"),
        ParameterSpec("ParamBodyAngleY", "Body Pitch", -10.0, 10.0, 0.0, "身体前倾后仰"),
        ParameterSpec("ParamBodyAngleZ", "Body Roll", -10.0, 10.0, 0.0, "身体侧倾"),
        ParameterSpec("ParamBreath", "Breath", 0.0, 1.0, 0.0, "自然呼吸"),
        ParameterSpec("ParamEyeLOpen", "Left Eye Open", 0.0, 1.0, 1.0, "左眼开合"),
        ParameterSpec("ParamEyeROpen", "Right Eye Open", 0.0, 1.0, 1.0, "右眼开合"),
        ParameterSpec("ParamEyeLSmile", "Left Eye Smile", 0.0, 1.0, 0.0, "左眼笑眼"),
        ParameterSpec("ParamEyeRSmile", "Right Eye Smile", 0.0, 1.0, 0.0, "右眼笑眼"),
        ParameterSpec("ParamEyeBallX", "Eye Gaze X", -1.0, 1.0, 0.0, "视线左右"),
        ParameterSpec("ParamEyeBallY", "Eye Gaze Y", -1.0, 1.0, 0.0, "视线上下"),
        ParameterSpec("ParamBrowLY", "Left Brow Y", -1.0, 1.0, 0.0, "左眉高低"),
        ParameterSpec("ParamBrowRY", "Right Brow Y", -1.0, 1.0, 0.0, "右眉高低"),
        ParameterSpec("ParamBrowLAngle", "Left Brow Angle", -1.0, 1.0, 0.0, "左眉角度"),
        ParameterSpec("ParamBrowRAngle", "Right Brow Angle", -1.0, 1.0, 0.0, "右眉角度"),
        ParameterSpec("ParamMouthOpenY", "Mouth Open", 0.0, 1.0, 0.0, "张嘴幅度"),
        ParameterSpec("ParamMouthForm", "Mouth Smile/Frown", -1.0, 1.0, 0.0, "嘴角笑/撇"),
        ParameterSpec("ParamCheek", "Cheek Blush", 0.0, 1.0, 0.0, "脸红腮红"),
        ParameterSpec("ParamArmL", "Left Arm", -1.0, 1.0, 0.0, "左臂摆动"),
        ParameterSpec("ParamArmR", "Right Arm", -1.0, 1.0, 0.0, "右臂摆动"),
        ParameterSpec("ParamArmPose", "Right Arm Raise", 0.0, 1.0, 0.0, "右手抬起"),
        # Physics output parameters
        ParameterSpec("ParamHairFront", "Hair Front Physics", -1.0, 1.0, 0.0, "刘海物理"),
        ParameterSpec("ParamHairSideL", "Hair Side L Physics", -1.0, 1.0, 0.0, "左侧发物理"),
        ParameterSpec("ParamHairSideR", "Hair Side R Physics", -1.0, 1.0, 0.0, "右侧发物理"),
        ParameterSpec("ParamHairBack", "Hair Back Physics", -1.0, 1.0, 0.0, "后发物理"),
        ParameterSpec("ParamHairRibbon", "Ribbon Physics", -1.0, 1.0, 0.0, "蝴蝶结物理"),
        ParameterSpec("ParamSkirtPhysX", "Skirt Sway X", -1.0, 1.0, 0.0, "裙摆左右晃"),
        ParameterSpec("ParamSkirtPhysY", "Skirt Bounce Y", -1.0, 1.0, 0.0, "裙摆上下弹"),
        ParameterSpec("ParamBustPhysX", "Bust Jelly X", -1.0, 1.0, 0.0, "胸部果冻横晃"),
        ParameterSpec("ParamBustPhysY", "Bust Jelly Y", -1.0, 1.0, 0.0, "胸部果冻弹跳"),
        ParameterSpec("ParamBowPhysX", "Chest Bow X", -1.0, 1.0, 0.0, "胸结摆动"),
        ParameterSpec("ParamSleevePhysX", "Sleeve Sway X", -1.0, 1.0, 0.0, "袖摆物理"),
        ParameterSpec("ParamCatEarPhys", "Cat Ears Wiggle", -1.0, 1.0, 0.0, "猫耳抖动"),
    ]

    wardrobe = cfg.get("wardrobe", {})
    outfits = wardrobe.get("outfits", {})
    if len(outfits) > 1:
        max_o = float(max(int(k) for k in outfits.keys()))
        params.append(ParameterSpec("ParamOutfit", "Outfit Switch", 0.0, max_o, 0.0, "服装切换"))
    for acc in wardrobe.get("accessories", []):
        if any(m in present_ids for m in acc.get("meshes", [])):
            params.append(
                ParameterSpec(
                    acc["param"],
                    acc["param"],
                    0.0,
                    1.0,
                    float(acc.get("default", 0.0)),
                    acc.get("label_cn", acc["param"]),
                )
            )
    return params


# ---------------------------------------------------------------------------
# Helpers for building grids & deformers
# ---------------------------------------------------------------------------
def _union_box(layers: Sequence[TriangulatedLayer], pad: float = 16.0) -> Tuple[float, float, float, float]:
    xs0 = [float(l.rect["left"]) for l in layers]
    ys0 = [float(l.rect["top"]) for l in layers]
    xs1 = [float(l.rect["left"] + l.rect["width"]) for l in layers]
    ys1 = [float(l.rect["top"] + l.rect["height"]) for l in layers]
    x0 = min(xs0) - pad
    y0 = min(ys0) - pad
    bw = max(16.0, max(xs1) - min(xs0) + 2.0 * pad)
    bh = max(16.0, max(ys1) - min(ys0) + 2.0 * pad)
    return (x0, y0, bw, bh)


def _grid_points(box: Tuple[float, float, float, float], cols: int, rows: int) -> np.ndarray:
    x0, y0, bw, bh = box
    us = np.linspace(0.0, 1.0, cols + 1, dtype=np.float64)
    vs = np.linspace(0.0, 1.0, rows + 1, dtype=np.float64)
    pts = np.empty(((rows + 1) * (cols + 1), 2), dtype=np.float64)
    k = 0
    for v in vs:
        for u in us:
            pts[k, 0] = x0 + u * bw
            pts[k, 1] = y0 + v * bh
            k += 1
    return pts


def _make_warp(
    did: str,
    parent_id: Optional[str],
    box: Tuple[float, float, float, float],
    cols: int,
    rows: int,
    axes: List[Tuple[str, List[float]]],
    fn: Callable[[np.ndarray, Tuple[float, ...]], np.ndarray],
    *,
    guard_jacobian: bool = True,
) -> WarpDeformer:
    base = _grid_points(box, cols, rows)
    kfs: List[List[float]] = []
    key_lists = [ks for _, ks in axes]
    for combo in itertools.product(*key_lists):
        pts = fn(base.copy(), combo)
        if guard_jacobian:
            min_r, n_inv = lattice_min_area_ratio(base, pts, cols, rows)
            if n_inv > 0 or min_r < 0.08:
                # Dampen deformation smoothly toward rest until strictly non-inverted
                alpha = 0.85
                for _ in range(10):
                    cand = base + alpha * (pts - base)
                    mr, ni = lattice_min_area_ratio(base, cand, cols, rows)
                    if ni == 0 and mr >= 0.08:
                        pts = cand
                        break
                    alpha *= 0.72
        kfs.append(pts.ravel().tolist())
    return WarpDeformer(id=did, parent_id=parent_id, cols=cols, rows=rows, box_canvas=box, axes=axes, keyforms=kfs)


def _make_rot(
    did: str,
    parent_id: Optional[str],
    origin: Tuple[float, float],
    axes: List[Tuple[str, List[float]]],
    fn: Callable[[Tuple[float, ...]], Tuple[float, float, float, float]],
) -> RotationDeformer:
    """fn(combo) -> (dx, dy, angle_deg, scale)."""
    ox, oy = origin
    kfs: List[Dict[str, Any]] = []
    for combo in itertools.product(*(ks for _, ks in axes)):
        dx, dy, ang, sc = fn(combo)
        kfs.append({
            "origin": [round(ox + dx, 4), round(oy + dy, 4)],
            "angle": round(float(ang), 4),
            "scale": round(float(sc), 5),
        })
    return RotationDeformer(id=did, parent_id=parent_id, origin=origin, axes=axes, keyforms=kfs)


def _make_skin_bone(
    bid: str,
    parent_idx: int,
    origin: Tuple[float, float],
    axes: List[Tuple[str, List[float]]],
    fn: Callable[[Tuple[float, ...]], Tuple[float, float, float, float]],
) -> SkinBone:
    ox, oy = origin
    kfs: List[Dict[str, Any]] = []
    if axes:
        for combo in itertools.product(*(ks for _, ks in axes)):
            dx, dy, ang, sc = fn(combo)
            kfs.append({
                "origin": [round(ox + dx, 4), round(oy + dy, 4)],
                "angle": round(float(ang), 4),
                "scale": round(float(sc), 5),
            })
    return SkinBone(id=bid, parent=parent_idx, origin=origin, axes=axes, keyforms=kfs)


def _compute_arm_skin_weights(
    pts: np.ndarray,
    role: str,
    side_sgn: float,
    sh: Tuple[float, float],
    el: Tuple[float, float],
    wr: Tuple[float, float],
    sleeve_box: Optional[Tuple[float, float, float, float]],
    scale: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute C2-continuous 2-bone LBS weights for a 4-bone arm skeleton:
      Bone 0 = TorsoAnchor (identity, locks sleeve seam to torso)
      Bone 1 = UpperArm (pivots at shoulder)
      Bone 2 = ForeArm (pivots at elbow)
      Bone 3 = Hand (pivots at wrist; palm & fingers stay 100% rigid on Bone 3!)
    """
    n = len(pts)
    idx = np.zeros((n, 2), dtype=np.int16)
    wts = np.zeros((n, 2), dtype=np.float32)

    if role.startswith("sleeve_") and sleeve_box is not None:
        sb = sleeve_box
        u_norm = (pts[:, 0] - sb[0]) / max(sb[2], 1.0)
        v_norm = (pts[:, 1] - sb[1]) / max(sb[3], 1.0)
        w_u = smootherstep(((1.0 - u_norm) - 0.22) / 0.58) if side_sgn < 0.0 else smootherstep((u_norm - 0.22) / 0.58)
        w_up = w_u * smootherstep((v_norm - 0.10) / 0.35)
        idx[:, 0] = 0
        idx[:, 1] = 1
        wts[:, 0] = (1.0 - w_up).astype(np.float32)
        wts[:, 1] = w_up.astype(np.float32)
        return idx, wts

    # Unit vector along forearm from elbow to wrist
    vx, vy = wr[0] - el[0], wr[1] - el[1]
    vlen = max(float(math.hypot(vx, vy)), 1e-4)
    vx /= vlen
    vy /= vlen
    proj_el = (pts[:, 0] - el[0]) * vx + (pts[:, 1] - el[1]) * vy
    proj_wr = (pts[:, 0] - wr[0]) * vx + (pts[:, 1] - wr[1]) * vy

    el_band = 30.0 * scale
    wr_band = 14.0 * scale

    if role.endswith("_hand"):
        # Wrist crease smoothly blends Bone 2 -> Bone 3; entire palm & fingers are 100% rigid Bone 3!
        t_wr = smootherstep((proj_wr + wr_band * 0.6) / max(wr_band * 1.4, 6.0))
        idx[:, 0] = 2
        idx[:, 1] = 3
        wts[:, 0] = (1.0 - t_wr).astype(np.float32)
        wts[:, 1] = t_wr.astype(np.float32)
        return idx, wts

    # Upperarm + Forearm share the EXACT SAME continuous weight field around the elbow -> ZERO 2px step!
    t_el = smootherstep((proj_el + el_band) / max(2.0 * el_band, 12.0))
    t_wr = smootherstep((proj_wr + wr_band) / max(2.0 * wr_band, 8.0))
    in_wrist = proj_wr > -wr_band
    # Default zone: Bone 1 <-> Bone 2 across the elbow
    idx[:, 0] = 1
    idx[:, 1] = 2
    wts[:, 0] = (1.0 - t_el).astype(np.float32)
    wts[:, 1] = t_el.astype(np.float32)
    # Wrist transition zone: Bone 2 <-> Bone 3
    if np.any(in_wrist):
        idx[in_wrist, 0] = 2
        idx[in_wrist, 1] = 3
        wts[in_wrist, 0] = (1.0 - t_wr[in_wrist]).astype(np.float32)
        wts[in_wrist, 1] = t_wr[in_wrist].astype(np.float32)
    return idx, wts


# ---------------------------------------------------------------------------
# Layer classification & dynamic deformer tree construction
# ---------------------------------------------------------------------------
def _classify_layer(lid: str) -> str:
    if lid in ("Mesh_thigh_screen_left", "SkirtHemShadow_L"):
        return "leg_l_thigh"
    if lid in ("Mesh_calf_screen_left", "Mesh_sock_screen_left"):
        return "leg_l_calf"
    if lid == "Mesh_shoe_screen_left":
        return "leg_l_shoe"
    if lid in ("Mesh_thigh_screen_right", "SkirtHemShadow_R"):
        return "leg_r_thigh"
    if lid in ("Mesh_calf_screen_right", "Mesh_sock_screen_right"):
        return "leg_r_calf"
    if lid == "Mesh_shoe_screen_right":
        return "leg_r_shoe"
    if lid in ("Mesh_skirt", "Mesh_skirt_lining_back", "Outfit1_Bottom", "Outfit2_Bottom", "Outfit3_Bottom"):
        return "skirt"
    if lid in ("Mesh_upperarm_screen_left", "SleeveShadow_L"):
        return "arm_l_upper"
    if lid in ("Mesh_sleeve_screen_left", "Outfit1_Sleeve_L", "Outfit2_Sleeve_L", "Outfit3_Sleeve_L"):
        return "sleeve_l"
    if lid == "Mesh_forearm_screen_left":
        return "arm_l_fore"
    if lid == "Mesh_hand_screen_left":
        return "arm_l_hand"
    if lid in ("Mesh_upperarm_screen_right", "SleeveShadow_R"):
        return "arm_r_upper"
    if lid in ("Mesh_sleeve_screen_right", "Outfit1_Sleeve_R", "Outfit2_Sleeve_R", "Outfit3_Sleeve_R"):
        return "sleeve_r"
    if lid == "Mesh_forearm_screen_right":
        return "arm_r_fore"
    if lid == "Mesh_hand_screen_right":
        return "arm_r_hand"
    if lid in ("ArmRaiseR_Upperarm", "ArmRaiseR_Sleeve"):
        return "arm_raise_r_upper"
    if lid == "ArmRaiseR_Forearm":
        return "arm_raise_r_fore"
    if lid == "ArmRaiseR_Hand":
        return "arm_raise_r_hand"
    if lid in ("Mesh_shirt_torso", "Outfit1_Top", "Outfit2_Top", "Outfit3_Top", "Mesh_school_emblem"):
        return "bust_torso"
    if lid == "Mesh_chest_bow":
        return "chest_bow"
    if lid in ("Mesh_collar", "Collar_BackPanel"):
        return "collar"
    if lid == "Neck_ContinuousCoverage":
        return "neck_cyl"
    if lid == "UnderJaw_AnatomicalBand":
        return "neck_shadow"
    if lid in ("FaceSkin", "Face3D_TurnShade", "CheekBlush_Overlay"):
        return "face"
    if lid == "HairCastShadow_OnFace":
        return "hair_shadow"
    if lid == "Ear_L_Visible":
        return "ear_l"
    if lid == "Ear_R_Visible":
        return "ear_r"
    if lid in ("eye_screen_left_iris", "eye_screen_left_highlight"):
        return "eye_l_gaze"
    if lid.startswith("eye_screen_left_"):
        return "eye_l"
    if lid in ("eye_screen_right_iris", "eye_screen_right_highlight"):
        return "eye_r_gaze"
    if lid.startswith("eye_screen_right_"):
        return "eye_r"
    if lid == "brow_screen_left":
        return "brow_l"
    if lid == "brow_screen_right":
        return "brow_r"
    if lid in ("Nose_Main", "Nose_3DShadow"):
        return "nose"
    if lid.startswith("mouth_"):
        return "mouth"
    if lid == "Acc_Glasses":
        return "glasses"
    if lid == "Acc_CatEars":
        return "cat_ears"
    if lid in ("hair_ribbon_knot", "hair_ribbon_tails"):
        return "ribbon"
    if lid == "HairRoot_ContinuousMother" or lid == "HairAngelRing_Spec":
        return "hair_crown"
    if lid.startswith("Fringe"):
        return "hair_fringe"
    if lid == "hair_side_screen_left_inner":
        return "hair_inner_l"
    if lid == "hair_side_screen_right_inner":
        return "hair_inner_r"
    if lid in ("hair_side_screen_left", "SideBob_L_Front", "SideOuterLock_L", "SideBob_L_Rear"):
        return "hair_side_l"
    if lid in ("hair_side_screen_right", "SideBob_R_Front", "SideOuterLock_R", "SideBob_R_Rear"):
        return "hair_side_r"
    if lid in ("HairMidBack_L", "HairMidBack_R"):
        return "hair_midback"
    if lid.startswith("hair_back"):
        return "hair_back"
    return "torso_misc"


def _build_deformer_tree(
    tri_layers: List[TriangulatedLayer],
    cfg: Dict[str, Any],
    skull: VolumetricSkull3D,
    raised_joints: Optional[Dict[str, List[float]]] = None,
) -> Tuple[List[Any], Dict[str, str], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Build topological parent-before-child Rotation/Warp/Skin Deformer tree & per-layer bindings."""
    by_id = {l.id: l for l in tri_layers}
    by_role: Dict[str, List[TriangulatedLayer]] = {}
    for l in tri_layers:
        by_role.setdefault(_classify_layer(l.id), []).append(l)

    cw = float(cfg.get("canvas", {}).get("width", 1280.0))
    ch = float(cfg.get("canvas", {}).get("height", 2048.0))
    s = skull.scale
    bp = cfg.get("body_pivots", {})
    bst = cfg.get("body_and_skirt_tuning", {})
    cj = cfg.get("chest_jelly", {})
    sk_cfg = cfg.get("skull", {})

    pelvis = tuple(float(v) for v in bp.get("pelvis", (cw * 0.5, ch * 0.44)))
    torso_piv = tuple(float(v) for v in bp.get("torso_roll", (cw * 0.5, ch * 0.38)))
    raw_head_piv = tuple(float(v) for v in sk_cfg.get("head_roll_pivot", (skull.u0, skull.v0 + 114.0 * s)))
    # Anchor head roll cleanly on the C1 skull-base joint directly behind the jaw so the neck stays rigid & undistorted!
    head_piv = (raw_head_piv[0], min(raw_head_piv[1], skull.v0 + 114.0 * s))
    head_roll_max = min(float(sk_cfg.get("head_roll_max_deg", 13.5)), 13.5)

    deformers: List[Any] = []
    role_parent: Dict[str, str] = {}
    layer_skin_bindings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # 1. Root Body Z / Sway / Lean
    hip_shift = float(bst.get("hip_body_x_shift_px", 6.5 * s))
    deformers.append(
        _make_rot(
            "RotBodyRoot",
            None,
            pelvis,
            [("ParamBodyAngleX", [-10.0, 0.0, 10.0]), ("ParamBodyAngleZ", [-10.0, 0.0, 10.0])],
            lambda c: (hip_shift * (c[0] / 10.0) + 4.0 * s * (c[1] / 10.0), abs(c[1]) * 0.22 * s, 2.2 * (c[1] / 10.0), 1.0),
        )
    )

    # 2. Grounded Legs (Hip -> Knee -> Ankle counter-rotation so feet stay planted)
    for side, sgn in (("l", -1.0), ("r", 1.0)):
        hip = tuple(float(v) for v in bp.get(f"hip_{'left' if side=='l' else 'right'}", (pelvis[0] + sgn * 72.0 * s, pelvis[1])))
        knee = tuple(float(v) for v in bp.get(f"knee_{'left' if side=='l' else 'right'}", (hip[0], hip[1] + 420.0 * s)))
        ankle = tuple(float(v) for v in bp.get(f"ankle_{'left' if side=='l' else 'right'}", (hip[0], min(ch - 80.0, knee[1] + 420.0 * s))))
        deformers.append(
            _make_rot(
                f"RotHip_{side.upper()}",
                "RotBodyRoot",
                hip,
                [("ParamBodyAngleZ", [-10.0, 0.0, 10.0]), ("ParamBodyAngleX", [-10.0, 0.0, 10.0])],
                lambda c: (0.0, 0.0, -1.6 * (c[0] / 10.0) + 0.6 * (c[1] / 10.0), 1.0),
            )
        )
        deformers.append(
            _make_rot(
                f"RotKnee_{side.upper()}",
                f"RotHip_{side.upper()}",
                knee,
                [("ParamBodyAngleZ", [-10.0, 0.0, 10.0])],
                lambda c: (0.0, 0.0, -0.4 * (c[0] / 10.0), 1.0),
            )
        )
        deformers.append(
            _make_rot(
                f"RotAnkle_{side.upper()}",
                f"RotKnee_{side.upper()}",
                ankle,
                [("ParamBodyAngleZ", [-10.0, 0.0, 10.0])],
                lambda c: (0.0, 0.0, -0.2 * (c[0] / 10.0), 1.0),
            )
        )
        role_parent[f"leg_{side}_thigh"] = f"RotHip_{side.upper()}"
        role_parent[f"leg_{side}_calf"] = f"RotKnee_{side.upper()}"
        role_parent[f"leg_{side}_shoe"] = f"RotAnkle_{side.upper()}"

    # 3. Upper Torso (Body X/Z + True 2.5D Perspective Body Pitch Y + Breath)
    deformers.append(
        _make_rot(
            "RotTorso",
            "RotBodyRoot",
            torso_piv,
            [
                ("ParamBodyAngleX", [-10.0, 0.0, 10.0]),
                ("ParamBodyAngleZ", [-10.0, 0.0, 10.0]),
            ],
            lambda c: (
                7.5 * s * (c[0] / 10.0),
                0.0,
                6.5 * (c[1] / 10.0) + 1.4 * (c[0] / 10.0),
                1.0,
            ),
        )
    )

    # True 2.5D perspective lean-in / lean-back for ParamBodyAngleY (pelvis stays pinned; shoulders & head foreshorten/scale!)
    pitch_box = (0.0, 0.0, cw, min(ch, pelvis[1] + 60.0 * s))

    def _warp_body_pitch(pts: np.ndarray, combo: Tuple[float, ...]) -> np.ndarray:
        py = combo[0] / 10.0  # +1 = lean forward toward camera, -1 = lean back away
        if abs(py) < 1e-6:
            return pts
        u, v = pts[:, 0], pts[:, 1]
        # t = 0 at pelvis/waist, smoothly rises to 1.0 across chest/shoulders/head
        t = smoothstep((pelvis[1] - v) / max(pelvis[1] - skull.v0, 120.0 * s))
        t_upper = smoothstep((torso_piv[1] - v) / max(torso_piv[1] - skull.v0 + 40.0 * s, 90.0 * s))
        # Forward lean brings shoulders & head closer (scale up + subtle drop); lean back recedes (scale down + lift)
        sx = 1.0 + 0.075 * py * t
        pts[:, 0] = pelvis[0] + (u - pelvis[0]) * sx
        pts[:, 1] = v + (22.0 * s * py * t) + (10.0 * s * py * t_upper)
        return pts

    deformers.append(
        _make_warp(
            "WarpBodyPitch3D",
            "RotTorso",
            pitch_box,
            4,
            5,
            [("ParamBodyAngleY", [-10.0, 0.0, 10.0])],
            _warp_body_pitch,
        )
    )

    deformers.append(
        _make_rot(
            "RotTorsoBreath",
            "WarpBodyPitch3D",
            torso_piv,
            [("ParamBreath", [0.0, 1.0])],
            lambda c: (0.0, -5.2 * s * c[0], 0.0, 1.0 + 0.006 * c[0]),
        )
    )
    role_parent["torso_misc"] = "RotTorsoBreath"
    role_parent["collar"] = "RotTorsoBreath"

    # 4. Waist-Locked Skirt Physics Warp
    skirt_layers = by_role.get("skirt", [])
    if skirt_layers:
        sk_box = _union_box(skirt_layers, pad=18.0)
        sway_x = float(bst.get("skirt_phys_sway_x_px", 15.0 * s))
        bounce_y = float(bst.get("skirt_phys_bounce_y_px", 4.5 * s))
        pin_top = float(bst.get("skirt_phys_pin_top_frac", 0.20))
        bend_p = float(bst.get("skirt_phys_bend_pow", 1.80))

        def _warp_skirt(pts: np.ndarray, combo: Tuple[float, ...]) -> np.ndarray:
            px, py = combo
            y0, bh = sk_box[1], sk_box[3]
            t = np.clip(((pts[:, 1] - y0) / max(bh, 1.0) - pin_top) / max(1.0 - pin_top, 0.05), 0.0, 1.0)
            w = t ** bend_p
            pts[:, 0] += sway_x * px * w
            pts[:, 1] += bounce_y * py * w
            return pts

        deformers.append(
            _make_warp(
                "WarpSkirtPhys",
                "RotTorso",
                sk_box,
                4,
                4,
                [("ParamSkirtPhysX", [-1.0, 0.0, 1.0]), ("ParamSkirtPhysY", [-1.0, 0.0, 1.0])],
                _warp_skirt,
            )
        )
        role_parent["skirt"] = "WarpSkirtPhys"

    # 5. Dual-Mound Soft-Body Chest Jelly Warp (Collar & Waist hard-locked + Jacobian guard!)
    bust_layers = by_role.get("bust_torso", [])
    if bust_layers:
        b_box = _union_box(bust_layers, pad=16.0)
        if cj and "mound_left" in cj:
            ml = np.array(cj["mound_left"], dtype=np.float64)
            mr = np.array(cj["mound_right"], dtype=np.float64)
            sig = np.array(cj.get("sigma_xy", [64.0, 54.0]), dtype=np.float64)
            bxy = np.array(cj.get("bridge_xy", [638.0, 570.0]), dtype=np.float64)
            bsig = np.array(cj.get("bridge_sigma_xy", [44.0, 48.0]), dtype=np.float64)
            bw_g = float(cj.get("bridge_weight", 0.62))
            col_y = float(cj.get("collar_lock_y", 462.0))
            wst_y = float(cj.get("waist_hard_lock_y", 638.0))
            b_dn = float(cj.get("bounce_down_px", 11.5))
            b_up = float(cj.get("bounce_up_px", 9.0))
            sw_x = float(cj.get("sway_x_px", 10.5))
            br_l = float(cj.get("breath_lift_px", -3.4))
        else:
            cx_b = b_box[0] + 0.5 * b_box[2]
            cy_b = b_box[1] + 0.45 * b_box[3]
            ml = np.array([cx_b - 0.18 * b_box[2], cy_b], dtype=np.float64)
            mr = np.array([cx_b + 0.18 * b_box[2], cy_b], dtype=np.float64)
            sig = np.array([0.22 * b_box[2], 0.22 * b_box[3]], dtype=np.float64)
            bxy = np.array([cx_b, cy_b], dtype=np.float64)
            bsig = np.array([0.16 * b_box[2], 0.20 * b_box[3]], dtype=np.float64)
            bw_g = 0.55
            col_y = b_box[1] + 0.10 * b_box[3]
            wst_y = b_box[1] + 0.85 * b_box[3]
            b_dn, b_up, sw_x, br_l = 6.0 * s, 5.0 * s, 5.5 * s, -2.5 * s

        def _warp_bust(pts: np.ndarray, combo: Tuple[float, ...]) -> np.ndarray:
            jx, jy, br = combo
            u, v = pts[:, 0], pts[:, 1]
            gl = np.exp(-0.5 * (((u - ml[0]) / sig[0]) ** 2 + ((v - ml[1]) / sig[1]) ** 2))
            gr = np.exp(-0.5 * (((u - mr[0]) / sig[0]) ** 2 + ((v - mr[1]) / sig[1]) ** 2))
            gb = bw_g * np.exp(-0.5 * (((u - bxy[0]) / bsig[0]) ** 2 + ((v - bxy[1]) / bsig[1]) ** 2))
            env = np.clip(np.maximum(np.maximum(gl, gr), gb), 0.0, 1.0)
            # Hard lock collar and waist
            lock = smoothstep((v - col_y) / max(32.0 * s, 12.0)) * (1.0 - smoothstep((v - (wst_y - 26.0 * s)) / max(26.0 * s, 10.0)))
            w = env * lock
            dy_j = (b_dn * jy if jy >= 0.0 else b_up * jy) + br_l * br
            pts[:, 0] += sw_x * jx * w
            pts[:, 1] += dy_j * w
            return pts

        deformers.append(
            _make_warp(
                "WarpChestJelly",
                "RotTorsoBreath",
                b_box,
                6,
                6,
                [
                    ("ParamBustPhysX", [-1.0, 0.0, 1.0]),
                    ("ParamBustPhysY", [-1.0, 0.0, 1.0]),
                    ("ParamBreath", [0.0, 1.0]),
                ],
                _warp_bust,
                guard_jacobian=True,
            )
        )
        role_parent["bust_torso"] = "WarpChestJelly"

    # Chest bow pendulum
    if by_role.get("chest_bow"):
        bow_box = _union_box(by_role["chest_bow"], pad=10.0)
        bow_piv = (bow_box[0] + 0.5 * bow_box[2], bow_box[1] + 0.25 * bow_box[3])
        deformers.append(
            _make_rot(
                "RotChestBow",
                "WarpChestJelly" if bust_layers else "RotTorsoBreath",
                bow_piv,
                [("ParamBowPhysX", [-1.0, 0.0, 1.0]), ("ParamBustPhysY", [-1.0, 0.0, 1.0])],
                lambda c: (float(bst.get("chest_bow_phys_sway_x_px", 12.5 * s)) * 0.4 * c[0], float(bst.get("chest_bow_phys_bounce_y_px", 5.5 * s)) * 0.6 * c[1], 7.5 * c[0], 1.0),
            )
        )
        role_parent["chest_bow"] = "RotChestBow"

    # 6. Arms L/R — True 2D Skeletal Linear Blend Skinning (LBS: C2-smooth elbows + pinned shoulders + 100% rigid 1:1 hands!)
    has_arm_raise = any(k.startswith("arm_raise_r") for k in by_role)
    for side, sgn, pname in (("l", -1.0, "ParamArmL"), ("r", 1.0, "ParamArmR")):
        side_w = "left" if side == "l" else "right"
        sh = tuple(float(v) for v in bp.get(f"shoulder_{side_w}", (torso_piv[0] + sgn * 140.0 * s, torso_piv[1] - 210.0 * s)))
        el = tuple(float(v) for v in bp.get(f"elbow_{side_w}", (sh[0] + sgn * 90.0 * s, sh[1] + 240.0 * s)))
        wr = tuple(float(v) for v in bp.get(f"wrist_{side_w}", (el[0] + sgn * 70.0 * s, el[1] + 160.0 * s)))

        skin_id = f"SkinArm_{side.upper()}"
        bones = [
            # Bone 0: TorsoAnchor (identity in torso space -> locks sleeve inner seam to torso!)
            _make_skin_bone(f"BoneTorsoAnchor_{side.upper()}", -1, sh, [], lambda c: (0.0, 0.0, 0.0, 1.0)),
            # Bone 1: UpperArm (pivots at shoulder)
            _make_skin_bone(
                f"BoneUpperArm_{side.upper()}",
                0,
                sh,
                [(pname, [-1.0, 0.0, 1.0]), ("ParamSleevePhysX", [-1.0, 0.0, 1.0]), ("ParamBreath", [0.0, 1.0])],
                lambda c, sg=sgn: (0.0, -2.5 * s * c[2], sg * (11.0 * c[0] + 2.8 * c[1] + 1.2 * c[2]), 1.0),
            ),
            # Bone 2: ForeArm (pivots at exact elbow centerline)
            _make_skin_bone(
                f"BoneForeArm_{side.upper()}",
                1,
                el,
                [(pname, [-1.0, 0.0, 1.0])],
                lambda c, sg=sgn: (0.0, 0.0, sg * 9.5 * c[0], 1.0),
            ),
            # Bone 3: Hand (pivots at wrist; palm & fingers get 100% rigid weight=1.0 -> zero stretch!)
            _make_skin_bone(
                f"BoneHand_{side.upper()}",
                2,
                wr,
                [(pname, [-1.0, 0.0, 1.0])],
                lambda c, sg=sgn: (0.0, 0.0, sg * 7.0 * c[0], 1.0),
            ),
        ]
        deformers.append(SkinDeformer(id=skin_id, parent_id="RotTorsoBreath", bones=bones))

        sl_layers = by_role.get(f"sleeve_{side}", [])
        sl_box = _union_box(sl_layers, pad=6.0) if sl_layers else None

        for rkey in (f"sleeve_{side}", f"arm_{side}_upper", f"arm_{side}_fore", f"arm_{side}_hand"):
            role_parent[rkey] = skin_id
            for lyr in by_role.get(rkey, []):
                layer_skin_bindings[lyr.id] = _compute_arm_skin_weights(
                    lyr.positions_canvas, rkey, sgn, sh, el, wr, sl_box, s
                )

    if has_arm_raise:
        rj = raised_joints or {}
        r_sh = tuple(float(v) for v in rj.get("shoulder", bp.get("shoulder_right", (780.0, 488.0))))
        r_el = tuple(float(v) for v in rj.get("elbow", (994.0, 552.0)))
        r_wr = tuple(float(v) for v in rj.get("wrist", (934.5, 364.0)))
        # Commercial Pose Standard: 100% PURE RIGID rotation (ZERO Warp scaling -> 1:1 original fingers & zero distortion!)
        # Shoulder/Sleeve/Upperarm stay rock-solid (tiny +-2 deg gentle sway -> zero shoulder tear!),
        # while Forearm & Hand wave cleanly & rigidly around the exact ball-joint elbow & wrist pivots!
        deformers.append(
            _make_rot(
                "RotArmRaiseR_Upper",
                "RotTorsoBreath",
                r_sh,
                [("ParamArmR", [-1.0, 0.0, 1.0]), ("ParamBreath", [0.0, 1.0])],
                lambda c: (0.0, -1.5 * s * c[1], -2.0 * c[0] + 0.8 * c[1], 1.0),
            )
        )
        deformers.append(
            _make_rot(
                "RotArmRaiseR_Fore",
                "RotArmRaiseR_Upper",
                r_el,
                [("ParamArmR", [-1.0, 0.0, 1.0])],
                lambda c: (0.0, 0.0, -13.0 * c[0], 1.0),
            )
        )
        deformers.append(
            _make_rot(
                "RotArmRaiseR_Hand",
                "RotArmRaiseR_Fore",
                r_wr,
                [("ParamArmR", [-1.0, 0.0, 1.0])],
                lambda c: (0.0, 0.0, -10.0 * c[0], 1.0),
            )
        )
        role_parent["arm_raise_r_upper"] = "RotArmRaiseR_Upper"
        role_parent["arm_raise_r_fore"] = "RotArmRaiseR_Fore"
        role_parent["arm_raise_r_hand"] = "RotArmRaiseR_Hand"

    # 7. Rigid Anatomical Cylindrical Neck (NO rubbery neck distortion!) + Sliding Under-Jaw Cast Shadow
    neck_cyl_layers = by_role.get("neck_cyl", [])
    neck_base_piv = (head_piv[0], head_piv[1] + 52.0 * s)
    if neck_cyl_layers:
        nb = _union_box(neck_cyl_layers, pad=4.0)
        neck_base_piv = (nb[0] + 0.5 * nb[2], nb[1] + 0.85 * nb[3])
    deformers.append(
        _make_rot(
            "RotNeckRigid",
            "RotTorsoBreath",
            neck_base_piv,
            [("ParamAngleZ", [-30.0, -15.0, 0.0, 15.0, 30.0]), ("ParamAngleX", [-30.0, 0.0, 30.0])],
            lambda c: (1.5 * s * (c[1] / 30.0), 0.0, 2.2 * (c[0] / 30.0), 1.0),
        )
    )
    role_parent["neck_cyl"] = "RotNeckRigid"

    # Under-jaw shadow slides cleanly across the cylindrical neck (clipped to Neck_ContinuousCoverage)
    deformers.append(
        _make_rot(
            "RotUnderJawShadow",
            "RotNeckRigid",
            head_piv,
            [("ParamAngleX", [-30.0, -15.0, 0.0, 15.0, 30.0]), ("ParamAngleY", [-30.0, -15.0, 0.0, 15.0, 30.0]), ("ParamAngleZ", [-30.0, 0.0, 30.0])],
            lambda c: (
                8.5 * s * (c[0] / 30.0),
                -7.0 * s * (c[1] / 30.0),
                0.45 * head_roll_max * (c[2] / 30.0),
                1.0,
            ),
        )
    )
    role_parent["neck_shadow"] = "RotUnderJawShadow"

    # 8. Head Roll (5-step Z arc) + Shared 5x5 Multi-State (25-pose) VolumetricSkull3D Head Dome!
    deformers.append(
        _make_rot(
            "RotHeadRoll",
            "RotTorsoBreath",
            head_piv,
            [("ParamAngleZ", [-30.0, -15.0, 0.0, 15.0, 30.0]), ("ParamAngleX", [-30.0, 0.0, 30.0]), ("ParamAngleY", [-30.0, 0.0, 30.0])],
            lambda c: (
                1.4 * s * (c[1] / 30.0),
                -2.2 * s * (c[2] / 30.0),
                head_roll_max * (c[0] / 30.0) + 1.2 * (c[1] / 30.0) * (c[2] / 30.0),
                1.0,
            ),
        )
    )

    head_roles = {
        "face", "hair_shadow", "ear_l", "ear_r", "eye_l", "eye_l_gaze", "eye_r", "eye_r_gaze",
        "brow_l", "brow_r", "nose", "mouth", "glasses", "cat_ears", "ribbon",
        "hair_crown", "hair_fringe", "hair_inner_l", "hair_inner_r", "hair_side_l", "hair_side_r",
        "hair_midback", "hair_back",
    }
    head_layers = [l for r in head_roles for l in by_role.get(r, [])]
    head_box = _union_box(head_layers, pad=28.0) if head_layers else (0.0, 0.0, cw, ch * 0.5)
    # 5x5 = 25 calibrated 3D spherical rotation states (smooth intermediate turns at +-15 deg, not linear chords!)
    xy_axes = [
        ("ParamAngleX", [-30.0, -15.0, 0.0, 15.0, 30.0]),
        ("ParamAngleY", [-30.0, -15.0, 0.0, 15.0, 30.0]),
    ]

    deformers.append(
        _make_warp(
            "WarpHeadDome",
            "RotHeadRoll",
            head_box,
            5,
            5,
            xy_axes,
            lambda pts, c: skull.project_head_dome(pts, c[0], c[1]),
        )
    )

    # 9. Regional 3D Parallax Warps under WarpHeadDome
    def _add_region_warp(did: str, roles: Sequence[str], proj_fn: Callable[[np.ndarray, float, float], np.ndarray], pad: float = 16.0, cols: int = 4, rows: int = 4, parent: str = "WarpHeadDome"):
        lyrs = [l for r in roles for l in by_role.get(r, [])]
        if not lyrs:
            return
        box = _union_box(lyrs, pad=pad)
        deformers.append(_make_warp(did, parent, box, cols, rows, xy_axes, lambda pts, c: proj_fn(pts, c[0], c[1])))
        for r in roles:
            role_parent[r] = did

    _add_region_warp("WarpFace3D", ["face"], skull.project_faceskin, pad=18.0, cols=5, rows=5)
    _add_region_warp("WarpHairShadow3D", ["hair_shadow"], skull.project_hair_shadow, pad=16.0, cols=4, rows=4)
    _add_region_warp("WarpEarL3D", ["ear_l"], lambda p, x, y: skull.project_ear(p, -1.0, x, y), pad=14.0, cols=3, rows=3)
    _add_region_warp("WarpEarR3D", ["ear_r"], lambda p, x, y: skull.project_ear(p, 1.0, x, y), pad=14.0, cols=3, rows=3)

    # Eyes L/R orbits + Iris Gaze
    for side, sgn, orb, open_p, sm_p in (
        ("l", -1.0, skull.orbit_left, "ParamEyeLOpen", "ParamEyeLSmile"),
        ("r", 1.0, skull.orbit_right, "ParamEyeROpen", "ParamEyeRSmile"),
    ):
        eye_lyrs = by_role.get(f"eye_{side}", []) + by_role.get(f"eye_{side}_gaze", [])
        if not eye_lyrs:
            continue
        ebox = _union_box(eye_lyrs, pad=14.0)
        wid = f"WarpEyeOrbit_{side.upper()}"
        deformers.append(
            _make_warp(
                wid,
                "WarpHeadDome",
                ebox,
                4,
                4,
                xy_axes,
                lambda pts, c, oc=orb, sg=sgn: skull.project_orbit(pts, oc[0], oc[1], sg, c[0], c[1]),
            )
        )
        role_parent[f"eye_{side}"] = wid

        # Iris + Highlight gaze translation inside orbit
        gaze_id = f"RotEyeGaze_{side.upper()}"
        deformers.append(
            _make_rot(
                gaze_id,
                wid,
                orb,
                [("ParamEyeBallX", [-1.0, 0.0, 1.0]), ("ParamEyeBallY", [-1.0, 0.0, 1.0])],
                lambda c: (11.5 * s * c[0], -7.5 * s * c[1], 0.0, 1.0),
            )
        )
        role_parent[f"eye_{side}_gaze"] = gaze_id

    # Brows L/R (3D parallax + vertical Y + tilt angle)
    for side, sgn, by_p, ba_p in (
        ("l", -1.0, "ParamBrowLY", "ParamBrowLAngle"),
        ("r", 1.0, "ParamBrowRY", "ParamBrowRAngle"),
    ):
        blyrs = by_role.get(f"brow_{side}", [])
        if not blyrs:
            continue
        bbox = _union_box(blyrs, pad=12.0)
        wid = f"WarpBrow3D_{side.upper()}"
        deformers.append(_make_warp(wid, "WarpHeadDome", bbox, 3, 2, xy_axes, lambda pts, c: skull.project_brow(pts, c[0], c[1])))
        bc = (bbox[0] + 0.5 * bbox[2], bbox[1] + 0.5 * bbox[3])
        rid = f"RotBrowExpr_{side.upper()}"
        deformers.append(
            _make_rot(
                rid,
                wid,
                bc,
                [(by_p, [-1.0, 0.0, 1.0]), (ba_p, [-1.0, 0.0, 1.0])],
                lambda c, sg=sgn: (0.0, -11.0 * s * c[0], sg * 12.0 * c[1], 1.0),
            )
        )
        role_parent[f"brow_{side}"] = rid

    # Nose
    if by_role.get("nose"):
        nbox = _union_box(by_role["nose"], pad=12.0)
        nc = (nbox[0] + 0.5 * nbox[2], nbox[1] + 0.5 * nbox[3])
        deformers.append(_make_warp("WarpNose3D", "WarpHeadDome", nbox, 3, 3, xy_axes, lambda pts, c: skull.project_nose(pts, nc[0], nc[1], c[0], c[1])))
        role_parent["nose"] = "WarpNose3D"

    # Mouth (3D parallax + 4x4 Vowel Shapes: Angry Inverted-D / Rounded O-U / Open A / Wide Happy D-Smile!)
    if by_role.get("mouth"):
        mbox = _union_box(by_role["mouth"], pad=16.0)
        mc = tuple(float(v) for v in sk_cfg.get("mouth_center", (mbox[0] + 0.5 * mbox[2], mbox[1] + 0.5 * mbox[3])))
        deformers.append(_make_warp("WarpMouth3D", "WarpHeadDome", mbox, 4, 4, xy_axes, lambda pts, c: skull.project_mouth(pts, mc[0], mc[1], c[0], c[1])))

        def _warp_mouth_expr(pts: np.ndarray, combo: Tuple[float, ...]) -> np.ndarray:
            form, open_y = combo
            rx = (pts[:, 0] - mc[0]) / max(mbox[2] * 0.45, 8.0)
            ry = (pts[:, 1] - mc[1]) / max(mbox[3] * 0.45, 6.0)
            corner = np.clip(rx * rx, 0.0, 1.5)
            center = np.exp(-1.6 * rx * rx)
            is_upper = smoothstep((-ry + 0.4) / 0.8)
            is_lower = 1.0 - is_upper

            # Distinct anime vowel widths:
            # form = +1.0 (Happy D/E grin): wide 1.42x | form = +0.35 (A): 1.10x
            # form = -0.35 (Rounded O/U): narrow 0.58x | form = -1.0 (Angry/Pout inverted-D): 0.88x
            if form >= 0.35:
                u_f = (form - 0.35) / 0.65
                sx = (1.08 + 0.34 * u_f) * (1.0 + 0.08 * open_y)
                sy = 1.0 + 0.22 * open_y
                dy_corner = (-8.5 * s) * (0.45 + 0.55 * u_f) * (1.0 - 0.25 * open_y)
                dy_center_top = (+1.5 * s) * u_f * open_y
                dy_lower = (+15.0 * s) * open_y * (0.85 + 0.20 * u_f)
            elif form >= -0.35:
                # Smoothly morph from rounded O/U (-0.35) to natural A (+0.35)
                u_f = (form + 0.35) / 0.70
                sx = (0.58 + 0.50 * u_f) * (1.0 - 0.14 * open_y * (1.0 - u_f))
                sy = 1.0 + (0.34 - 0.12 * u_f) * open_y
                dy_corner = (-3.5 * s) * (u_f - 0.35)
                dy_center_top = (-3.0 * s) * (1.0 - u_f) * open_y
                dy_lower = (+15.5 * s) * open_y
            else:
                # Angry / Pout / Worried inverted-D (-1.0)
                u_f = (-0.35 - form) / 0.65
                sx = 0.58 + 0.34 * u_f
                sy = 1.0 + 0.24 * open_y
                dy_corner = (+9.5 * s) * u_f
                dy_center_top = (-6.5 * s) * u_f * (0.45 + 0.55 * open_y)
                dy_lower = (+11.0 * s) * open_y * (1.0 - 0.25 * u_f)

            pts[:, 0] = mc[0] + (pts[:, 0] - mc[0]) * sx
            pts[:, 1] = (
                mc[1]
                + (pts[:, 1] - mc[1]) * sy
                + dy_corner * corner
                + dy_center_top * center * is_upper
                + dy_lower * is_lower
            )
            return pts

        deformers.append(
            _make_warp(
                "WarpMouthExpr",
                "WarpMouth3D",
                mbox,
                4,
                4,
                [("ParamMouthForm", [-1.0, -0.35, 0.35, 1.0]), ("ParamMouthOpenY", [0.0, 0.35, 0.70, 1.0])],
                _warp_mouth_expr,
            )
        )
        role_parent["mouth"] = "WarpMouthExpr"

    # Glasses & CatEars & Ribbon
    if by_role.get("glasses"):
        gbox = _union_box(by_role["glasses"], pad=14.0)
        gpx = sk_cfg.get("glasses_parallax_px", [3.4, -1.8])
        deformers.append(
            _make_warp(
                "WarpGlasses3D",
                "WarpHeadDome",
                gbox,
                4,
                3,
                xy_axes,
                lambda pts, c: skull.project_faceskin(pts, c[0], c[1]) + np.array([gpx[0] * (c[0] / 30.0), gpx[1] * (c[1] / 30.0)]),
            )
        )
        role_parent["glasses"] = "WarpGlasses3D"

    if by_role.get("cat_ears"):
        cbox = _union_box(by_role["cat_ears"], pad=16.0)
        cpiv = (cbox[0] + 0.5 * cbox[2], cbox[1] + 0.85 * cbox[3])
        deformers.append(
            _make_rot(
                "RotCatEarsPhys",
                "WarpHeadDome",
                cpiv,
                [("ParamCatEarPhys", [-1.0, 0.0, 1.0])],
                lambda c: (0.0, -3.5 * s * abs(c[0]), 6.5 * c[0], 1.0),
            )
        )
        role_parent["cat_ears"] = "RotCatEarsPhys"

    # 10. 5-Shell Hair Parallax + S-Wave Pendulum Physics Warps!
    role_parent["hair_crown"] = "WarpHeadDome"

    def _add_hair_shell_and_phys(
        role_key: str,
        warp3d_id: str,
        phys_id: str,
        phys_param: str,
        proj_fn: Callable[[np.ndarray, float, float], np.ndarray],
        amp_x: float,
        amp_s_wave: float,
    ):
        lyrs = by_role.get(role_key, [])
        if not lyrs:
            return
        hbox = _union_box(lyrs, pad=18.0)
        deformers.append(_make_warp(warp3d_id, "WarpHeadDome", hbox, 4, 5, xy_axes, lambda pts, c: proj_fn(pts, c[0], c[1])))

        def _swave(pts: np.ndarray, combo: Tuple[float, ...]) -> np.ndarray:
            ph = combo[0]
            t = np.clip((pts[:, 1] - hbox[1]) / max(hbox[3], 1.0), 0.0, 1.0)
            # Smooth quadratic pendulum + subtle S-wave whip at hair tips
            sway = (t ** 1.65) * amp_x * ph + np.sin(t * math.pi * 1.35) * (t ** 1.2) * amp_s_wave * ph
            pts[:, 0] += sway
            pts[:, 1] -= abs(ph) * (t ** 1.8) * (0.14 * abs(amp_x))
            return pts

        deformers.append(
            _make_warp(phys_id, warp3d_id, hbox, 4, 6, [(phys_param, [-1.0, 0.0, 1.0])], _swave)
        )
        role_parent[role_key] = phys_id

    _add_hair_shell_and_phys("hair_fringe", "WarpHairFringe3D", "WarpHairFringePhys", "ParamHairFront", skull.project_hair_fringe, 14.0 * s, 3.5 * s)
    _add_hair_shell_and_phys("hair_inner_l", "WarpHairInnerL3D", "WarpHairInnerLPhys", "ParamHairSideL", lambda p, x, y: skull.project_hair_inner_side(p, x, y, -1.0), 16.0 * s, 4.5 * s)
    _add_hair_shell_and_phys("hair_inner_r", "WarpHairInnerR3D", "WarpHairInnerRPhys", "ParamHairSideR", lambda p, x, y: skull.project_hair_inner_side(p, x, y, 1.0), 16.0 * s, 4.5 * s)
    _add_hair_shell_and_phys("hair_side_l", "WarpHairSideL3D", "WarpHairSideLPhys", "ParamHairSideL", lambda p, x, y: skull.project_hair_side_bob(p, x, y, -1.0, 0.5), 21.0 * s, 6.0 * s)
    _add_hair_shell_and_phys("hair_side_r", "WarpHairSideR3D", "WarpHairSideRPhys", "ParamHairSideR", lambda p, x, y: skull.project_hair_side_bob(p, x, y, 1.0, 0.5), 21.0 * s, 6.0 * s)
    _add_hair_shell_and_phys("hair_midback", "WarpHairMidBack3D", "WarpHairMidBackPhys", "ParamHairBack", skull.project_mid_backhair, 18.0 * s, 4.0 * s)
    _add_hair_shell_and_phys("hair_back", "WarpHairBack3D", "WarpHairBackPhys", "ParamHairBack", skull.project_backhair, 22.0 * s, 5.0 * s)

    if by_role.get("ribbon"):
        rbox = _union_box(by_role["ribbon"], pad=12.0)
        rpiv = (rbox[0] + 0.5 * rbox[2], rbox[1] + 0.22 * rbox[3])
        rib_parent = role_parent.get("hair_side_r", "WarpHeadDome")
        deformers.append(
            _make_rot(
                "RotHairRibbonPhys",
                rib_parent,
                rpiv,
                [("ParamHairRibbon", [-1.0, 0.0, 1.0])],
                lambda c: (4.0 * s * c[0], 0.0, 14.0 * c[0], 1.0),
            )
        )
        role_parent["ribbon"] = "RotHairRibbonPhys"

    layer_parent: Dict[str, str] = {}
    for l in tri_layers:
        role = _classify_layer(l.id)
        layer_parent[l.id] = role_parent.get(role, "RotTorsoBreath")

    return deformers, layer_parent, layer_skin_bindings


# ---------------------------------------------------------------------------
# Per-Mesh keyforms (blinks, smiles, mouth, ears tuck, wardrobe, arm raise)
# ---------------------------------------------------------------------------
def _apply_mesh_bindings(
    mesh: ArtMesh,
    meta: Dict[str, Any],
    cfg: Dict[str, Any],
    skull: VolumetricSkull3D,
    present_ids: set[str],
):
    lid = mesh.id
    bm_cfg = cfg.get("blend_modes", {})
    if lid in bm_cfg.get("multiply_meshes", []):
        mesh.blend_mode = "multiply"
    elif lid in bm_cfg.get("add_meshes", []):
        mesh.blend_mode = "add"
    if lid == "HairAngelRing_Spec":
        mesh.opacity_default = float(bm_cfg.get("angel_ring_base_opacity", 0.72))

    # Clipping mask (only keep if target mask exists in present layers)
    clip_to = meta.get("clip_to")
    if clip_to and clip_to in present_ids:
        mesh.clip_mask = clip_to

    wardrobe = cfg.get("wardrobe", {})
    outfits = wardrobe.get("outfits", {})
    step_keys = [float(k) for k in wardrobe.get("step_keys", [0.0, 0.45, 0.55, 1.0, 1.45, 1.55, 2.0, 2.45, 2.55, 3.0])]
    has_outfits = len(outfits) > 1
    blocking_outfit_idxs = {int(k) for k, v in outfits.items() if v.get("blocks_arm_pose", False)}

    def _outfit_vis(target_idx: int, val: float) -> float:
        return 1.0 if abs(val - float(target_idx)) < 0.48 else 0.0

    # 1. Wardrobe outfit visibility switching (strict crisp 0.45/0.55 transitions)
    ap_snap_keys = [0.0, 0.47, 0.53, 1.0]
    for k_str, o_info in outfits.items():
        if lid in o_info.get("meshes", []) and has_outfits:
            oi = int(k_str)
            # Special case: SchoolUniform right arm pieces also snap-swap cleanly when ArmPose crosses 0.5
            if lid in ("Mesh_sleeve_screen_right",):
                mesh.axes = [("ParamOutfit", step_keys), ("ParamArmPose", ap_snap_keys)]
                mesh.keyforms = [
                    {"opacity": round(_outfit_vis(oi, ov) * (1.0 if ap < 0.5 else 0.0), 4)}
                    for ov in step_keys
                    for ap in ap_snap_keys
                ]
            else:
                mesh.axes = [("ParamOutfit", step_keys)]
                mesh.keyforms = [{"opacity": round(_outfit_vis(oi, ov), 4)} for ov in step_keys]
            mesh.opacity_default = 1.0 if oi == 0 else 0.0
            return

    # 2. Raised Right Arm + Standard Right Arm crisp snap swap (zero double-arm ghosting!) + blocks_arm_pose guard
    if lid in ("Mesh_upperarm_screen_right", "Mesh_forearm_screen_right", "Mesh_hand_screen_right", "SleeveShadow_R", "Mesh_sleeve_screen_right"):
        if "ArmRaiseR_Upperarm" in present_ids:
            if has_outfits and blocking_outfit_idxs:
                mesh.axes = [("ParamOutfit", step_keys), ("ParamArmPose", ap_snap_keys)]
                kfs = []
                for ov in step_keys:
                    o_idx = int(round(ov))
                    blocked = o_idx in blocking_outfit_idxs
                    base_vis = 1.0 if (lid != "Mesh_sleeve_screen_right" or o_idx == 0) else 0.0
                    for ap in ap_snap_keys:
                        fade = 1.0 if blocked else (1.0 if ap < 0.5 else 0.0)
                        kfs.append({"opacity": round(base_vis * fade, 4)})
                mesh.keyforms = kfs
            else:
                mesh.axes = [("ParamArmPose", ap_snap_keys)]
                mesh.keyforms = [{"opacity": 1.0 if ap < 0.5 else 0.0} for ap in ap_snap_keys]
            return

    if lid.startswith("ArmRaiseR_"):
        mesh.opacity_default = 0.0
        if has_outfits and blocking_outfit_idxs:
            mesh.axes = [("ParamOutfit", step_keys), ("ParamArmPose", ap_snap_keys)]
            kfs = []
            for ov in step_keys:
                blocked = int(round(ov)) in blocking_outfit_idxs
                for ap in ap_snap_keys:
                    vis = 0.0 if blocked else (0.0 if ap < 0.5 else 1.0)
                    kfs.append({"opacity": round(vis, 4)})
            mesh.keyforms = kfs
        else:
            mesh.axes = [("ParamArmPose", ap_snap_keys)]
            mesh.keyforms = [{"opacity": 0.0 if ap < 0.5 else 1.0} for ap in ap_snap_keys]
        return

    # 3. Accessories
    for acc in wardrobe.get("accessories", []):
        if lid in acc.get("meshes", []):
            mesh.axes = [(acc["param"], [0.0, 1.0])]
            mesh.keyforms = [{"opacity": 0.0}, {"opacity": 1.0}]
            mesh.opacity_default = float(acc.get("default", 0.0))
            return

    # 4. Cheek blush
    if lid == "CheekBlush_Overlay":
        mesh.axes = [("ParamCheek", [0.0, 1.0])]
        mesh.keyforms = [{"opacity": 0.0}, {"opacity": 0.92}]
        mesh.opacity_default = 0.0
        return

    # 5. Face3D turn shade (ramps smoothly with head yaw)
    if lid == "Face3D_TurnShade":
        mesh.axes = [("ParamAngleX", [-30.0, 0.0, 30.0])]
        mesh.keyforms = [{"opacity": 0.55}, {"opacity": 0.16}, {"opacity": 0.55}]
        mesh.opacity_default = 0.16
        return

    # 6. Ears smooth opacity tuck when turned far away
    if lid in ("Ear_L_Visible", "Ear_R_Visible"):
        sgn = -1.0 if lid == "Ear_L_Visible" else 1.0
        mesh.axes = [("ParamAngleX", [-30.0, -16.0, 0.0, 16.0, 30.0])]
        kfs = []
        for ax in (-30.0, -16.0, 0.0, 16.0, 30.0):
            turn = sgn * ax / 30.0  # > 0 means ear turns to far side
            op = 1.0 - 0.88 * float(smoothstep((turn - 0.45) / 0.55))
            kfs.append({"opacity": round(op, 4)})
        mesh.keyforms = kfs
        return

    # 7. Eyes Open / Blink / Smile vertex squash + crossfade
    for side, open_p, smile_p, orb in (
        ("left", "ParamEyeLOpen", "ParamEyeLSmile", skull.orbit_left),
        ("right", "ParamEyeROpen", "ParamEyeRSmile", skull.orbit_right),
    ):
        pfx = f"eye_screen_{side}_"
        if not lid.startswith(pfx):
            continue
        sub = lid[len(pfx) :]
        base_p = mesh.positions_local.astype(np.float64)
        cy = float(orb[1])

        if sub == "closed_line":
            # Strictly mutually exclusive with smile_line across smile in [0.42..0.58] — ZERO double-stroke almond lip!
            mesh.opacity_default = 0.0
            mesh.axes = [(open_p, [0.0, 0.14, 0.24, 1.0]), (smile_p, [0.0, 0.42, 0.58, 1.0])]
            kfs = []
            for op in (0.0, 0.14, 0.24, 1.0):
                for sm in (0.0, 0.42, 0.58, 1.0):
                    vis = (1.0 if op <= 0.14 else 0.0) * (1.0 if sm <= 0.42 else 0.0)
                    kfs.append({"opacity": round(vis, 4)})
            mesh.keyforms = kfs
            return

        if sub == "smile_line":
            # Strictly mutually exclusive with closed_line — NEVER both visible at once!
            mesh.opacity_default = 0.0
            mesh.axes = [(open_p, [0.0, 0.14, 0.24, 1.0]), (smile_p, [0.0, 0.42, 0.58, 1.0])]
            kfs = []
            for op in (0.0, 0.14, 0.24, 1.0):
                for sm in (0.0, 0.42, 0.58, 1.0):
                    vis = (1.0 if op <= 0.14 else 0.0) * (1.0 if sm >= 0.58 else 0.0)
                    kfs.append({"opacity": round(vis, 4)})
            mesh.keyforms = kfs
            return

        if sub == "lid_skin":
            # Skin-colored eyelid curtain covers the sclera smoothly as the eye closes!
            mesh.opacity_default = 0.0
            mesh.axes = [(open_p, [0.0, 0.20, 0.65, 1.0])]
            kfs = []
            for op in (0.0, 0.20, 0.65, 1.0):
                pts = base_p.copy()
                pts[:, 1] -= 10.0 * skull.scale * op
                vis = 1.0 if op <= 0.20 else (1.0 - float(smoothstep((op - 0.20) / 0.45)))
                kfs.append({"opacity": round(vis, 4), "positions": [round(float(v), 3) for v in pts.ravel()]})
            mesh.keyforms = kfs
            return

        # Sclera, iris, highlight, upper lash, lower lid -> crisp squash & clean handoff at op=0.14 (zero triple-lash!)
        mesh.axes = [(open_p, [0.0, 0.14, 0.24, 1.0])]
        kfs = []
        for op in (0.0, 0.14, 0.24, 1.0):
            pts = base_p.copy()
            if sub == "white_complete":
                sy = 0.08 + 0.92 * op
                pts[:, 1] = cy + 3.0 * skull.scale * (1.0 - op) + (pts[:, 1] - cy) * sy
                vis = 0.0 if op <= 0.14 else 1.0
            elif sub in ("iris", "highlight"):
                sy = 0.20 + 0.80 * op
                pts[:, 1] = cy + 2.5 * skull.scale * (1.0 - op) + (pts[:, 1] - cy) * sy
                vis = 0.0 if op <= 0.14 else 1.0
            elif sub == "lash_upper":
                pts[:, 1] = cy + 5.0 * skull.scale * (1.0 - op) + (pts[:, 1] - cy) * (0.20 + 0.80 * op)
                vis = 0.0 if op <= 0.14 else 1.0
            else:
                pts[:, 1] = cy + 2.0 * skull.scale * (1.0 - op) + (pts[:, 1] - cy) * (0.45 + 0.55 * op)
                vis = 0.0 if op <= 0.14 else 1.0
            kfs.append({"opacity": round(vis, 4), "positions": [round(float(v), 3) for v in pts.ravel()]})
        mesh.keyforms = kfs
        return

    # 8. Mouth closed line vs cavity/tongue/teeth (distinct vowel visibility & lip shaping!)
    if lid == "mouth_closed_line":
        mesh.axes = [("ParamMouthOpenY", [0.0, 0.14, 0.28, 1.0])]
        mesh.keyforms = [
            {"opacity": 1.0},
            {"opacity": 0.45},
            {"opacity": 0.0},
            {"opacity": 0.0},
        ]
        return
    if lid in ("mouth_cavity", "mouth_tongue", "mouth_upper_teeth_simple", "mouth_lower_teeth_simple", "mouth_lower_lip_visible"):
        mesh.opacity_default = 0.0 if lid != "mouth_lower_lip_visible" else 1.0
        base_p = mesh.positions_local.astype(np.float64)
        mc_y = float(cfg.get("skull", {}).get("mouth_center", [0.0, float(np.mean(base_p[:, 1]))])[1])
        mesh.axes = [("ParamMouthForm", [-1.0, -0.35, 0.35, 1.0]), ("ParamMouthOpenY", [0.0, 0.15, 0.50, 1.0])]
        kfs = []
        for mf in (-1.0, -0.35, 0.35, 1.0):
            for oy in (0.0, 0.15, 0.50, 1.0):
                pts = base_p.copy()
                sy = 0.16 + 0.84 * oy
                pts[:, 1] = mc_y + (pts[:, 1] - mc_y) * sy
                if lid == "mouth_lower_lip_visible":
                    vis = 1.0
                elif lid == "mouth_upper_teeth_simple":
                    # Prominent on happy grin/A/angry, subtly tucked on rounded O/U!
                    o_tuck = 0.35 if abs(mf + 0.35) < 0.2 else 1.0
                    vis = 0.0 if oy < 0.10 else min(1.0, oy / 0.22) * o_tuck
                elif lid == "mouth_lower_teeth_simple":
                    vis = 0.0 if oy < 0.25 else min(1.0, (oy - 0.20) / 0.35) * (0.9 if mf > 0.2 else 0.45)
                elif lid == "mouth_tongue":
                    vis = 0.0 if oy < 0.18 else min(1.0, (oy - 0.12) / 0.28)
                else:
                    vis = 0.0 if oy < 0.08 else min(1.0, oy / 0.18)
                kfs.append({"opacity": round(vis, 4), "positions": [round(float(v), 3) for v in pts.ravel()]})
        mesh.keyforms = kfs
        return


# ---------------------------------------------------------------------------
# Anti-Jitter Normalized Physics Chains
# ---------------------------------------------------------------------------
def build_physics_chains() -> List[PhysicsChain]:
    """Construct anti-jitter normalized pendulum chains (total input gain <= 100%, smooth damping)."""
    chains: List[PhysicsChain] = []

    def _add(cid: str, raw_inputs: List[Dict[str, Any]], out_param: str, scale: float, length: float, mobility: float, delay: float, accel: float):
        norm_in = normalize_physics_inputs(raw_inputs, max_total_weight=100.0)
        chains.append(
            PhysicsChain(
                id=cid,
                inputs=norm_in,
                outputs=[{"param": out_param, "vertex": 1, "scale": scale, "weight": 100.0, "reflect": False}],
                vertices=[
                    {"length": 0.0, "mobility": 1.0, "delay": 1.0, "acceleration": 1.0},
                    {"length": length, "mobility": mobility, "delay": delay, "acceleration": min(accel, 1.60)},
                ],
            )
        )

    _add(
        "PhysHairFront",
        [
            {"param": "ParamAngleX", "weight": 55.0, "type": "x", "reflect": False},
            {"param": "ParamAngleZ", "weight": 35.0, "type": "angle", "reflect": False},
            {"param": "ParamBodyAngleX", "weight": 15.0, "type": "x", "reflect": False},
        ],
        "ParamHairFront",
        scale=1.15,
        length=14.0,
        mobility=0.92,
        delay=0.86,
        accel=1.32,
    )
    _add(
        "PhysHairSideL",
        [
            {"param": "ParamAngleX", "weight": 50.0, "type": "x", "reflect": False},
            {"param": "ParamAngleZ", "weight": 42.0, "type": "angle", "reflect": False},
            {"param": "ParamBodyAngleZ", "weight": 18.0, "type": "angle", "reflect": False},
        ],
        "ParamHairSideL",
        scale=1.28,
        length=18.0,
        mobility=0.95,
        delay=0.88,
        accel=1.36,
    )
    _add(
        "PhysHairSideR",
        [
            {"param": "ParamAngleX", "weight": 50.0, "type": "x", "reflect": False},
            {"param": "ParamAngleZ", "weight": 42.0, "type": "angle", "reflect": False},
            {"param": "ParamBodyAngleZ", "weight": 18.0, "type": "angle", "reflect": False},
        ],
        "ParamHairSideR",
        scale=1.28,
        length=18.0,
        mobility=0.95,
        delay=0.86,
        accel=1.36,
    )
    _add(
        "PhysHairBack",
        [
            {"param": "ParamAngleX", "weight": 45.0, "type": "x", "reflect": False},
            {"param": "ParamAngleZ", "weight": 38.0, "type": "angle", "reflect": False},
            {"param": "ParamBodyAngleX", "weight": 22.0, "type": "x", "reflect": False},
        ],
        "ParamHairBack",
        scale=1.22,
        length=22.0,
        mobility=0.90,
        delay=0.90,
        accel=1.28,
    )
    _add(
        "PhysHairRibbon",
        [
            {"param": "ParamAngleX", "weight": 45.0, "type": "x", "reflect": False},
            {"param": "ParamAngleZ", "weight": 45.0, "type": "angle", "reflect": False},
        ],
        "ParamHairRibbon",
        scale=1.35,
        length=16.0,
        mobility=0.96,
        delay=0.82,
        accel=1.38,
    )
    _add(
        "PhysBustX",
        [
            {"param": "ParamBodyAngleX", "weight": 55.0, "type": "x", "reflect": False},
            {"param": "ParamBodyAngleZ", "weight": 45.0, "type": "angle", "reflect": False},
        ],
        "ParamBustPhysX",
        scale=1.25,
        length=12.0,
        mobility=0.94,
        delay=0.82,
        accel=1.54,
    )
    _add(
        "PhysBustY",
        [
            {"param": "ParamBodyAngleY", "weight": 55.0, "type": "y", "reflect": False},
            {"param": "ParamBreath", "weight": 30.0, "type": "y", "reflect": False},
            {"param": "ParamAngleY", "weight": 15.0, "type": "y", "reflect": False},
        ],
        "ParamBustPhysY",
        scale=1.22,
        length=11.0,
        mobility=0.94,
        delay=0.80,
        accel=1.56,
    )
    _add(
        "PhysSkirtX",
        [
            {"param": "ParamBodyAngleX", "weight": 52.0, "type": "x", "reflect": False},
            {"param": "ParamBodyAngleZ", "weight": 48.0, "type": "angle", "reflect": False},
        ],
        "ParamSkirtPhysX",
        scale=1.30,
        length=20.0,
        mobility=0.92,
        delay=0.88,
        accel=1.32,
    )
    _add(
        "PhysSkirtY",
        [
            {"param": "ParamBodyAngleY", "weight": 70.0, "type": "y", "reflect": False},
            {"param": "ParamBreath", "weight": 30.0, "type": "y", "reflect": False},
        ],
        "ParamSkirtPhysY",
        scale=1.05,
        length=16.0,
        mobility=0.88,
        delay=0.86,
        accel=1.28,
    )
    _add(
        "PhysChestBow",
        [
            {"param": "ParamBodyAngleX", "weight": 50.0, "type": "x", "reflect": False},
            {"param": "ParamBodyAngleZ", "weight": 50.0, "type": "angle", "reflect": False},
        ],
        "ParamBowPhysX",
        scale=1.25,
        length=13.0,
        mobility=0.95,
        delay=0.84,
        accel=1.38,
    )
    _add(
        "PhysSleeve",
        [
            {"param": "ParamBodyAngleZ", "weight": 55.0, "type": "angle", "reflect": False},
            {"param": "ParamArmL", "weight": 22.5, "type": "x", "reflect": False},
            {"param": "ParamArmR", "weight": 22.5, "type": "x", "reflect": False},
        ],
        "ParamSleevePhysX",
        scale=1.10,
        length=16.0,
        mobility=0.90,
        delay=0.86,
        accel=1.30,
    )
    _add(
        "PhysCatEars",
        [
            {"param": "ParamAngleX", "weight": 50.0, "type": "x", "reflect": False},
            {"param": "ParamAngleZ", "weight": 50.0, "type": "angle", "reflect": False},
        ],
        "ParamCatEarPhys",
        scale=1.25,
        length=12.0,
        mobility=0.95,
        delay=0.82,
        accel=1.42,
    )
    return chains


# ---------------------------------------------------------------------------
# Expressions (22) & Motions (15, webcam-safe Idle)
# ---------------------------------------------------------------------------
def build_expressions(cfg: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    exprs: Dict[str, List[Dict[str, Any]]] = {
        "Neutral": [],
        "GentleSmile": [
            {"id": "ParamMouthForm", "value": 0.72, "blend": "Add"},
            {"id": "ParamEyeLSmile", "value": 0.45, "blend": "Add"},
            {"id": "ParamEyeRSmile", "value": 0.45, "blend": "Add"},
            {"id": "ParamCheek", "value": 0.25, "blend": "Add"},
        ],
        "BigHappySmile": [
            {"id": "ParamMouthForm", "value": 1.0, "blend": "Add"},
            {"id": "ParamMouthOpenY", "value": 0.55, "blend": "Add"},
            {"id": "ParamEyeLOpen", "value": 0.0, "blend": "Overwrite"},
            {"id": "ParamEyeROpen", "value": 0.0, "blend": "Overwrite"},
            {"id": "ParamEyeLSmile", "value": 1.0, "blend": "Overwrite"},
            {"id": "ParamEyeRSmile", "value": 1.0, "blend": "Overwrite"},
            {"id": "ParamCheek", "value": 0.55, "blend": "Add"},
        ],
        "ShyBlush": [
            {"id": "ParamCheek", "value": 1.0, "blend": "Overwrite"},
            {"id": "ParamBrowLY", "value": -0.35, "blend": "Add"},
            {"id": "ParamBrowRY", "value": -0.35, "blend": "Add"},
            {"id": "ParamBrowLAngle", "value": 0.55, "blend": "Add"},
            {"id": "ParamBrowRAngle", "value": 0.55, "blend": "Add"},
            {"id": "ParamMouthForm", "value": 0.30, "blend": "Add"},
            {"id": "ParamEyeBallX", "value": -0.38, "blend": "Add"},
        ],
        "WinkLeft": [
            {"id": "ParamEyeLOpen", "value": 0.0, "blend": "Overwrite"},
            {"id": "ParamEyeLSmile", "value": 1.0, "blend": "Overwrite"},
            {"id": "ParamMouthForm", "value": 0.80, "blend": "Add"},
            {"id": "ParamCheek", "value": 0.35, "blend": "Add"},
        ],
        "WinkRight": [
            {"id": "ParamEyeROpen", "value": 0.0, "blend": "Overwrite"},
            {"id": "ParamEyeRSmile", "value": 1.0, "blend": "Overwrite"},
            {"id": "ParamMouthForm", "value": 0.80, "blend": "Add"},
            {"id": "ParamCheek", "value": 0.35, "blend": "Add"},
        ],
        "Surprised": [
            {"id": "ParamBrowLY", "value": 0.85, "blend": "Add"},
            {"id": "ParamBrowRY", "value": 0.85, "blend": "Add"},
            {"id": "ParamMouthOpenY", "value": 0.82, "blend": "Overwrite"},
            {"id": "ParamMouthForm", "value": -0.25, "blend": "Add"},
        ],
        "Pout": [
            {"id": "ParamBrowLY", "value": -0.45, "blend": "Add"},
            {"id": "ParamBrowRY", "value": -0.45, "blend": "Add"},
            {"id": "ParamBrowLAngle", "value": -0.65, "blend": "Add"},
            {"id": "ParamBrowRAngle", "value": -0.65, "blend": "Add"},
            {"id": "ParamMouthForm", "value": -0.82, "blend": "Overwrite"},
            {"id": "ParamCheek", "value": 0.45, "blend": "Add"},
        ],
        "Worried": [
            {"id": "ParamBrowLY", "value": 0.30, "blend": "Add"},
            {"id": "ParamBrowRY", "value": 0.30, "blend": "Add"},
            {"id": "ParamBrowLAngle", "value": 0.78, "blend": "Add"},
            {"id": "ParamBrowRAngle", "value": 0.78, "blend": "Add"},
            {"id": "ParamMouthForm", "value": -0.55, "blend": "Add"},
            {"id": "ParamMouthOpenY", "value": 0.18, "blend": "Add"},
        ],
        "Angry": [
            {"id": "ParamBrowLY", "value": -0.75, "blend": "Add"},
            {"id": "ParamBrowRY", "value": -0.75, "blend": "Add"},
            {"id": "ParamBrowLAngle", "value": -0.92, "blend": "Add"},
            {"id": "ParamBrowRAngle", "value": -0.92, "blend": "Add"},
            {"id": "ParamMouthForm", "value": -0.90, "blend": "Overwrite"},
            {"id": "ParamMouthOpenY", "value": 0.35, "blend": "Add"},
        ],
        "Sleepy": [
            {"id": "ParamEyeLOpen", "value": 0.38, "blend": "Overwrite"},
            {"id": "ParamEyeROpen", "value": 0.38, "blend": "Overwrite"},
            {"id": "ParamBrowLY", "value": -0.30, "blend": "Add"},
            {"id": "ParamBrowRY", "value": -0.30, "blend": "Add"},
            {"id": "ParamMouthOpenY", "value": 0.22, "blend": "Add"},
        ],
        "EyesClosedCalm": [
            {"id": "ParamEyeLOpen", "value": 0.0, "blend": "Overwrite"},
            {"id": "ParamEyeROpen", "value": 0.0, "blend": "Overwrite"},
            {"id": "ParamMouthForm", "value": 0.35, "blend": "Add"},
        ],
        "Smug": [
            {"id": "ParamBrowLY", "value": 0.35, "blend": "Add"},
            {"id": "ParamBrowRY", "value": -0.25, "blend": "Add"},
            {"id": "ParamEyeLOpen", "value": 0.72, "blend": "Overwrite"},
            {"id": "ParamEyeROpen", "value": 0.72, "blend": "Overwrite"},
            {"id": "ParamMouthForm", "value": 0.85, "blend": "Overwrite"},
        ],
        "Curious": [
            {"id": "ParamBrowLY", "value": 0.55, "blend": "Add"},
            {"id": "ParamBrowRY", "value": -0.15, "blend": "Add"},
            {"id": "ParamMouthOpenY", "value": 0.20, "blend": "Add"},
            {"id": "ParamEyeBallX", "value": 0.35, "blend": "Add"},
        ],
        "ArmRaiseWave": [
            {"id": "ParamArmPose", "value": 1.0, "blend": "Overwrite"},
            {"id": "ParamMouthForm", "value": 0.75, "blend": "Add"},
            {"id": "ParamEyeLSmile", "value": 0.45, "blend": "Add"},
            {"id": "ParamEyeRSmile", "value": 0.45, "blend": "Add"},
        ],
    }

    # Add wardrobe & accessory Overwrite expressions from config
    wardrobe = cfg.get("wardrobe", {})
    for k_str, o_info in wardrobe.get("outfits", {}).items():
        exprs[f"Outfit_{o_info['name']}"] = [{"id": "ParamOutfit", "value": float(k_str), "blend": "Overwrite"}]
    for acc in wardrobe.get("accessories", []):
        p = acc["param"]
        short = p.replace("Param", "")
        exprs[f"Toggle_{short}"] = [{"id": p, "value": 1.0 if float(acc.get("default", 0.0)) < 0.5 else 0.0, "blend": "Overwrite"}]
    return exprs


def build_motions() -> Dict[str, dict]:
    """15 clean cosine-interpolated motions. Idle_BreathBlink is 100% webcam-safe!"""
    motions: Dict[str, dict] = {}
    fps = 60.0

    # 1. Webcam-safe Idle (NEVER writes AngleX/Y/Z or BodyAngle so webcam tracking stays butter-smooth!)
    b1 = asymmetric_blink_keyframes(1.8, 0.254, 0.0)
    b1r = asymmetric_blink_keyframes(1.8, 0.254, 0.014)
    b2 = asymmetric_blink_keyframes(5.2, 0.254, 0.0)
    b2r = asymmetric_blink_keyframes(5.2, 0.254, 0.012)
    motions["Idle_BreathBlink"] = sample_motion_curves(
        7.2,
        fps,
        {
            "ParamBreath": [(0.0, 0.0), (1.8, 1.0), (3.6, 0.0), (5.4, 1.0), (7.2, 0.0)],
            "ParamEyeLOpen": [(0.0, 1.0)] + b1 + b2 + [(7.2, 1.0)],
            "ParamEyeROpen": [(0.0, 1.0)] + b1r + b2r + [(7.2, 1.0)],
        },
    )

    # 2. Gentle living breeze (for non-webcam showcase mode)
    motions["Idle_GentleBreeze"] = sample_motion_curves(
        6.0,
        fps,
        {
            "ParamBreath": [(0.0, 0.0), (1.5, 1.0), (3.0, 0.0), (4.5, 1.0), (6.0, 0.0)],
            "ParamAngleX": [(0.0, 0.0), (1.5, 6.0), (3.2, -5.0), (4.8, 3.0), (6.0, 0.0)],
            "ParamAngleY": [(0.0, 0.0), (1.5, 4.0), (3.5, -3.0), (6.0, 0.0)],
            "ParamAngleZ": [(0.0, 0.0), (1.8, 5.5), (4.2, -5.0), (6.0, 0.0)],
            "ParamBodyAngleZ": [(0.0, 0.0), (2.0, 2.5), (4.5, -2.5), (6.0, 0.0)],
            "ParamEyeLOpen": [(0.0, 1.0)] + asymmetric_blink_keyframes(2.4) + [(6.0, 1.0)],
            "ParamEyeROpen": [(0.0, 1.0)] + asymmetric_blink_keyframes(2.4, lag=0.014) + [(6.0, 1.0)],
        },
    )

    # 3. Full 3D Head & Body Turn Showcase
    motions["HeadBody_FullTurnShowcase"] = sample_motion_curves(
        8.0,
        fps,
        {
            "ParamAngleX": [(0.0, 0.0), (1.2, -28.0), (2.6, 28.0), (4.0, 0.0), (5.2, -22.0), (6.6, 22.0), (8.0, 0.0)],
            "ParamAngleY": [(0.0, 0.0), (1.2, 8.0), (2.6, -8.0), (3.6, 24.0), (4.6, -24.0), (5.6, 18.0), (6.8, -14.0), (8.0, 0.0)],
            "ParamAngleZ": [(0.0, 0.0), (1.4, -14.0), (2.8, 14.0), (4.4, -8.0), (6.2, 12.0), (8.0, 0.0)],
            "ParamBodyAngleX": [(0.0, 0.0), (1.2, -8.0), (2.6, 8.0), (4.0, 0.0), (5.2, -7.0), (6.6, 7.0), (8.0, 0.0)],
            "ParamBodyAngleY": [(0.0, 0.0), (3.6, 6.0), (4.6, -6.0), (8.0, 0.0)],
            "ParamBodyAngleZ": [(0.0, 0.0), (1.4, -7.0), (2.8, 7.0), (5.2, -6.0), (6.6, 6.0), (8.0, 0.0)],
            "ParamEyeBallX": [(0.0, 0.0), (1.2, -0.7), (2.6, 0.7), (4.0, 0.0), (8.0, 0.0)],
            "ParamBreath": [(0.0, 0.0), (2.0, 1.0), (4.0, 0.0), (6.0, 1.0), (8.0, 0.0)],
        },
    )

    # 4. Greeting Wave (commercial crisp Pose switch -> pure rigid forearm+hand wave -> crisp return!)
    motions["Greet_Wave"] = sample_motion_curves(
        3.2,
        fps,
        {
            "ParamArmPose": [(0.0, 0.0), (0.10, 1.0), (3.05, 1.0), (3.16, 0.0), (3.2, 0.0)],
            "ParamArmR": [(0.0, 0.0), (0.45, 0.90), (0.95, -0.85), (1.45, 0.90), (1.95, -0.85), (2.45, 0.70), (2.95, 0.0), (3.2, 0.0)],
            "ParamAngleZ": [(0.0, 0.0), (0.5, 10.0), (2.4, 9.0), (3.2, 0.0)],
            "ParamMouthForm": [(0.0, 0.0), (0.35, 0.9), (2.7, 0.8), (3.2, 0.0)],
            "ParamMouthOpenY": [(0.0, 0.0), (0.55, 0.45), (1.15, 0.15), (1.75, 0.50), (2.35, 0.10), (3.2, 0.0)],
        },
    )

    # 5-15. Compact expressive gestures
    motions["Nod_Agree"] = sample_motion_curves(
        2.0, fps,
        {"ParamAngleY": [(0.0, 0.0), (0.35, -20.0), (0.75, 6.0), (1.15, -16.0), (1.6, 4.0), (2.0, 0.0)],
         "ParamMouthForm": [(0.0, 0.0), (0.4, 0.65), (1.6, 0.65), (2.0, 0.0)]},
    )
    motions["Shake_No"] = sample_motion_curves(
        2.2, fps,
        {"ParamAngleX": [(0.0, 0.0), (0.4, -22.0), (0.9, 22.0), (1.4, -16.0), (1.8, 12.0), (2.2, 0.0)]},
    )
    motions["HeadTilt_Cute"] = sample_motion_curves(
        2.6, fps,
        {"ParamAngleZ": [(0.0, 0.0), (0.6, 22.0), (1.8, 22.0), (2.6, 0.0)],
         "ParamBodyAngleZ": [(0.0, 0.0), (0.6, 6.0), (1.8, 6.0), (2.6, 0.0)],
         "ParamMouthForm": [(0.0, 0.0), (0.6, 0.75), (1.8, 0.75), (2.6, 0.0)],
         "ParamCheek": [(0.0, 0.0), (0.6, 0.5), (1.8, 0.5), (2.6, 0.0)]},
    )
    motions["Laugh_Bounce"] = sample_motion_curves(
        2.8, fps,
        {"ParamBodyAngleY": [(0.0, 0.0), (0.35, -7.0), (0.7, 5.0), (1.05, -7.0), (1.4, 5.0), (1.8, -5.0), (2.8, 0.0)],
         "ParamMouthForm": [(0.0, 0.0), (0.3, 1.0), (2.2, 1.0), (2.8, 0.0)],
         "ParamMouthOpenY": [(0.0, 0.0), (0.35, 0.75), (0.7, 0.35), (1.05, 0.80), (1.4, 0.35), (2.8, 0.0)],
         "ParamEyeLOpen": [(0.0, 1.0), (0.25, 0.0), (2.1, 0.0), (2.8, 1.0)],
         "ParamEyeROpen": [(0.0, 1.0), (0.25, 0.0), (2.1, 0.0), (2.8, 1.0)],
         "ParamEyeLSmile": [(0.0, 0.0), (0.25, 1.0), (2.1, 1.0), (2.8, 0.0)],
         "ParamEyeRSmile": [(0.0, 0.0), (0.25, 1.0), (2.1, 1.0), (2.8, 0.0)]},
    )
    motions["Physics_JellySwirl"] = sample_motion_curves(
        3.6, fps,
        {"ParamBodyAngleX": [(0.0, 0.0), (0.5, -10.0), (1.1, 10.0), (1.7, -9.0), (2.3, 9.0), (3.0, -4.0), (3.6, 0.0)],
         "ParamBodyAngleY": [(0.0, 0.0), (0.4, -9.0), (0.8, 8.0), (1.2, -9.0), (1.6, 8.0), (2.0, -7.0), (2.6, 5.0), (3.6, 0.0)],
         "ParamBodyAngleZ": [(0.0, 0.0), (0.6, -9.0), (1.3, 9.0), (2.0, -8.0), (2.7, 8.0), (3.6, 0.0)],
         "ParamAngleZ": [(0.0, 0.0), (0.6, -18.0), (1.3, 18.0), (2.0, -14.0), (2.7, 14.0), (3.6, 0.0)]},
    )
    motions["Shy_LookAway"] = sample_motion_curves(
        3.0, fps,
        {"ParamAngleX": [(0.0, 0.0), (0.6, -18.0), (2.0, -18.0), (3.0, 0.0)],
         "ParamAngleY": [(0.0, 0.0), (0.6, -10.0), (2.0, -10.0), (3.0, 0.0)],
         "ParamEyeBallX": [(0.0, 0.0), (0.6, 0.7), (2.0, 0.7), (3.0, 0.0)],
         "ParamCheek": [(0.0, 0.0), (0.5, 1.0), (2.2, 1.0), (3.0, 0.0)]},
    )
    motions["Surprised_Jump"] = sample_motion_curves(
        2.0, fps,
        {"ParamBodyAngleY": [(0.0, 0.0), (0.2, 9.0), (0.6, -3.0), (2.0, 0.0)],
         "ParamAngleY": [(0.0, 0.0), (0.2, 14.0), (1.2, 8.0), (2.0, 0.0)],
         "ParamBrowLY": [(0.0, 0.0), (0.2, 0.9), (1.3, 0.8), (2.0, 0.0)],
         "ParamBrowRY": [(0.0, 0.0), (0.2, 0.9), (1.3, 0.8), (2.0, 0.0)],
         "ParamMouthOpenY": [(0.0, 0.0), (0.2, 0.85), (1.2, 0.65), (2.0, 0.0)]},
    )
    motions["Talk_Natural"] = sample_motion_curves(
        3.2, fps,
        {"ParamMouthOpenY": [(0.0, 0.0), (0.25, 0.6), (0.5, 0.15), (0.8, 0.75), (1.1, 0.1), (1.45, 0.55), (1.8, 0.2), (2.15, 0.7), (2.5, 0.15), (3.2, 0.0)],
         "ParamMouthForm": [(0.0, 0.2), (0.8, 0.5), (1.8, 0.35), (2.5, 0.6), (3.2, 0.2)],
         "ParamAngleZ": [(0.0, 0.0), (0.9, 6.0), (2.0, -5.0), (3.2, 0.0)]},
    )
    motions["LookAround"] = sample_motion_curves(
        4.0, fps,
        {"ParamAngleX": [(0.0, 0.0), (0.9, -20.0), (2.0, 20.0), (3.0, 0.0), (4.0, 0.0)],
         "ParamEyeBallX": [(0.0, 0.0), (0.8, -0.85), (1.9, 0.85), (3.0, 0.0), (4.0, 0.0)],
         "ParamEyeBallY": [(0.0, 0.0), (1.4, 0.4), (2.8, -0.3), (4.0, 0.0)]},
    )
    motions["Wink_Charm"] = sample_motion_curves(
        2.4, fps,
        {"ParamAngleZ": [(0.0, 0.0), (0.4, -12.0), (1.6, -12.0), (2.4, 0.0)],
         "ParamEyeLOpen": [(0.0, 1.0), (0.3, 0.0), (1.5, 0.0), (2.0, 1.0), (2.4, 1.0)],
         "ParamEyeLSmile": [(0.0, 0.0), (0.3, 1.0), (1.5, 1.0), (2.0, 0.0), (2.4, 0.0)],
         "ParamMouthForm": [(0.0, 0.0), (0.35, 0.85), (1.6, 0.85), (2.4, 0.0)]},
    )
    motions["Sigh_Relax"] = sample_motion_curves(
        3.0, fps,
        {"ParamBreath": [(0.0, 0.0), (0.8, 1.0), (2.4, 0.0), (3.0, 0.0)],
         "ParamAngleY": [(0.0, 0.0), (0.8, 8.0), (2.2, -12.0), (3.0, 0.0)],
         "ParamEyeLOpen": [(0.0, 1.0), (0.9, 0.0), (2.1, 0.0), (2.8, 1.0), (3.0, 1.0)],
         "ParamEyeROpen": [(0.0, 1.0), (0.9, 0.0), (2.1, 0.0), (2.8, 1.0), (3.0, 1.0)]},
    )
    return motions


# ---------------------------------------------------------------------------
# Public Compiler Entry Point (Atomic Staging + Incremental Fast-Paths)
# ---------------------------------------------------------------------------
def _can_reuse_atlas(old_fp: Dict[str, Any], new_fp: Dict[str, Any]) -> bool:
    """Alpha-silhouette fast-path check: only reuse mesh topology if canvas, rects, and alpha silhouettes match 100%."""
    if old_fp.get("canvas") != new_fp.get("canvas"):
        return False
    if old_fp.get("layer_count") != new_fp.get("layer_count"):
        return False
    ol, nl = old_fp.get("layers", {}), new_fp.get("layers", {})
    if set(ol.keys()) != set(nl.keys()):
        return False
    for lid, rec in nl.items():
        orec = ol[lid]
        if orec.get("rect") != rec.get("rect"):
            return False
        if orec.get("pixel_size") != rec.get("pixel_size"):
            return False
        if orec.get("draw_order") != rec.get("draw_order"):
            return False
        if orec.get("alpha_silhouette_sha256") != rec.get("alpha_silhouette_sha256"):
            return False
    return True


def _atomic_publish(staging_dir: Path, output_dir: Path, files_to_publish: Sequence[str]):
    """Zero-clobber atomic publish: stage everything first, then replace target files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for rel in files_to_publish:
        src = staging_dir / rel
        if not src.exists():
            raise FileNotFoundError(f"Expected staged artifact missing: {src}")
    for rel in files_to_publish:
        src = staging_dir / rel
        dst = output_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp_swap")
        shutil.copy2(src, tmp)
        tmp.replace(dst)


def _is_face_only_layer(layer_id: str) -> bool:
    """Return True if a layer is a 2D facial-feature decal (eyes, brows, mouth, blush)."""
    low = layer_id.lower()
    exclude = ("lid_skin", "hair", "ear", "neck", "face_base", "faceskin", "head_base", "nose", "shadow", "body", "arm", "leg", "skirt", "shirt", "outfit", "ribbon", "bow", "glass", "cat")
    if any(tok in low for tok in exclude):
        return False
    include = ("eye", "brow", "mouth", "lip", "blush", "cheek", "pupil", "iris", "lash", "sclera", "tongue", "teeth", "tear")
    return any(tok in low for tok in include)


def _compute_face_projection_meta(meshes: Sequence[ArtMesh], cw: float, ch: float) -> Dict[str, Any]:
    """Compute exact 2D eye/brow/mouth landmarks & square crop_rect for 2D-on-3D face projection."""
    left_eyes, right_eyes, mouths, brows, all_pts = [], [], [], [], []
    for m in meshes:
        pts = np.asarray(m.positions_canvas, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            continue
        all_pts.append(pts)
        low = m.id.lower()
        cx = float((pts[:, 0].min() + pts[:, 0].max()) * 0.5)
        cy = float((pts[:, 1].min() + pts[:, 1].max()) * 0.5)
        if ("white" in low or "iris" in low or "sclera" in low) and "eye" in low:
            if "left" in low or "_l" in low or cx < cw * 0.5:
                left_eyes.append((cx, cy))
            else:
                right_eyes.append((cx, cy))
        elif "mouth" in low or "lip" in low:
            mouths.append((cx, cy))
        elif "brow" in low:
            brows.append((cx, cy))

    if left_eyes and right_eyes:
        lx = float(np.mean([p[0] for p in left_eyes]))
        ly = float(np.mean([p[1] for p in left_eyes]))
        rx = float(np.mean([p[0] for p in right_eyes]))
        ry = float(np.mean([p[1] for p in right_eyes]))
        eye_cx = (lx + rx) * 0.5
        eye_cy = (ly + ry) * 0.5
        eye_dist = max(abs(rx - lx), 20.0)
    elif all_pts:
        cat = np.vstack(all_pts)
        eye_cx = float((cat[:, 0].min() + cat[:, 0].max()) * 0.5)
        eye_cy = float(cat[:, 1].min() + (cat[:, 1].max() - cat[:, 1].min()) * 0.42)
        eye_dist = max(float((cat[:, 0].max() - cat[:, 0].min()) * 0.55), 20.0)
    else:
        eye_cx, eye_cy, eye_dist = cw * 0.5, ch * 0.25, cw * 0.08

    if mouths:
        mouth_cx = float(np.mean([p[0] for p in mouths]))
        mouth_cy = float(np.mean([p[1] for p in mouths]))
    else:
        mouth_cx, mouth_cy = eye_cx, eye_cy + eye_dist * 0.65

    brow_y = float(np.mean([p[1] for p in brows])) if brows else (eye_cy - eye_dist * 0.40)

    # Square crop centered horizontally on eyes, vertically midway between eyes and mouth
    crop_cy = eye_cy * 0.55 + mouth_cy * 0.45
    half_side = max(eye_dist * 1.45, abs(mouth_cy - brow_y) * 1.15)
    if all_pts:
        cat = np.vstack(all_pts)
        need_x = max(abs(cat[:, 0].min() - eye_cx), abs(cat[:, 0].max() - eye_cx)) * 1.18
        need_y = max(abs(cat[:, 1].min() - crop_cy), abs(cat[:, 1].max() - crop_cy)) * 1.18
        half_side = max(half_side, need_x, need_y)

    x0 = eye_cx - half_side
    y0 = crop_cy - half_side
    side = half_side * 2.0
    return {
        "mode": "face-only",
        "crop_rect": [round(x0, 2), round(y0, 2), round(side, 2), round(side, 2)],
        "eye_center_px": [round(eye_cx, 2), round(eye_cy, 2)],
        "eye_distance_px": round(eye_dist, 2),
        "mouth_center_px": [round(mouth_cx, 2), round(mouth_cy, 2)],
        "brow_y_px": round(brow_y, 2),
        "eye_uv": [round((eye_cx - x0) / side, 5), round((eye_cy - y0) / side, 5)],
        "mouth_uv": [round((mouth_cx - x0) / side, 5), round((mouth_cy - y0) / side, 5)],
        "eye_distance_uv": round(eye_dist / side, 5),
    }


def compile_puppet(
    layers_dir: Path,
    output_dir: Path,
    *,
    config_path: Optional[Path] = None,
    mode: str = "full",
    atlas_size: int = 4096,
    skip_qa: bool = False,
    face_only: bool = False,
) -> Dict[str, Any]:
    """Compile a character's layer directory into an OpenRig2D `.op2d` bundle.

    Modes:
      - `qa`          : Run strict Gate 0..7 QA only (zero writes to output_dir).
      - `expressions` : Fast-update expressions & motions inside existing `puppet.json`.
      - `textures`    : Repack `atlas_0.png` only if alpha-silhouette fingerprint is unchanged;
                        otherwise auto-escalates to `full`.
      - `rig` / `full`: Full triangulation + atlas packing + deformer/physics/motion compile.
    """
    t0 = time.perf_counter()
    layers_dir = Path(layers_dir).resolve()
    output_dir = Path(output_dir).resolve()
    manifest_path = layers_dir / "manifest.json"

    # 1. Strict QA Gate (runs BEFORE touching output_dir!)
    qa_report = run_qa(layers_dir, manifest_path)
    if not qa_report["passed"] and not skip_qa:
        raise RuntimeError(
            f"Layer QA failed with {qa_report['error_count']} error(s): "
            + "; ".join(f"{e['layer']}: {e['detail']}" for e in qa_report["errors"][:5])
        )
    if mode == "qa":
        return {"mode": "qa", "qa": qa_report, "elapsed_s": round(time.perf_counter() - t0, 3)}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if config_path and Path(config_path).is_file():
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    else:
        default_cfg = layers_dir.parent / "character_rig_config.json"
        if default_cfg.is_file():
            cfg = json.loads(default_cfg.read_text(encoding="utf-8"))
        else:
            cw = float(manifest["canvas"]["width"])
            ch = float(manifest["canvas"]["height"])
            cfg = {
                "character_name": manifest.get("character_name", manifest.get("name", "OpenRigCharacter")),
                "canvas": {"width": cw, "height": ch},
                "skull": {"u0": cw * 0.5, "v0": ch * 0.22, "head_scale": cw / 1280.0},
            }

    char_name = str(cfg.get("character_name", manifest.get("character_name", manifest.get("name", "OpenRigCharacter"))))
    fp_path = output_dir / "base_fingerprint.json"
    puppet_path = output_dir / "puppet.json"

    # Fast mode: expressions & motions only
    if mode == "expressions":
        if not puppet_path.is_file():
            raise FileNotFoundError(f"Cannot run mode='expressions' before initial full build: {puppet_path}")
        staging = output_dir / "_staging"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        try:
            data = json.loads(puppet_path.read_text(encoding="utf-8"))
            data["expressions"] = build_expressions(cfg)
            data["motions"] = build_motions()
            (staging / "puppet.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            _atomic_publish(staging, output_dir, ["puppet.json"])
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return {"mode": "expressions", "output_dir": str(output_dir), "elapsed_s": round(time.perf_counter() - t0, 3)}

    new_fp = compute_layers_fingerprint(layers_dir, manifest_path)
    actual_mode = mode
    if mode == "textures":
        if fp_path.is_file() and puppet_path.is_file():
            old_fp = json.loads(fp_path.read_text(encoding="utf-8"))
            if not _can_reuse_atlas(old_fp, new_fp):
                actual_mode = "full_escalated_from_textures"
        else:
            actual_mode = "full_escalated_from_textures"

    # Load RGBA PNGs (filter to facial features only when face_only=True)
    rgba_by_id: Dict[str, np.ndarray] = {}
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    tri_layers: List[TriangulatedLayer] = []

    layer_records = manifest["layers"]
    if face_only:
        layer_records = [rec for rec in layer_records if _is_face_only_layer(rec["id"])]
        if not layer_records:
            raise RuntimeError("face_only=True matched 0 facial feature layers in manifest.json")
        atlas_size = min(atlas_size, 1024)

    for rec in layer_records:
        lid = rec["id"]
        rgba = load_rgba(layers_dir / rec["path"])
        rgba_by_id[lid] = rgba
        meta_by_id[lid] = rec
        tri_layers.append(
            triangulate_layer_alpha(
                rgba,
                lid,
                rec.get("name", lid),
                int(rec["draw_order"]),
                rec["rect"],
            )
        )

    # Pack texture atlas (with 4px gutter bleed)
    atlas_img, atlas_scale, min_uv_px = pack_texture_atlas(tri_layers, rgba_by_id, atlas_size=atlas_size, gutter=4)

    # Stage everything in isolated `_staging/` directory before atomic publish
    staging = output_dir / "_staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True, exist_ok=True)

    try:
        atlas_out = staging / "atlas_0.png"
        atlas_img.save(atlas_out, format="PNG", compress_level=3)

        if actual_mode == "textures":
            # Keep existing puppet.json topology; only swap atlas_0.png + updated png_sha256 fingerprint!
            (staging / "base_fingerprint.json").write_text(json.dumps(new_fp, ensure_ascii=False, indent=2), encoding="utf-8")
            _atomic_publish(staging, output_dir, ["atlas_0.png", "base_fingerprint.json"])
            return {
                "mode": "textures",
                "reused_mesh_topology": True,
                "atlas_scale": atlas_scale,
                "output_dir": str(output_dir),
                "elapsed_s": round(time.perf_counter() - t0, 3),
            }

        # Full rig compile
        present_ids = {l.id for l in tri_layers}
        skull = VolumetricSkull3D(cfg)
        # Auto-calibrate eye orbit centers from actual eye layers whenever not explicitly set in config
        # (prevents eyes from jumping toward legacy 1x default Y=291 during blinks on 2x/custom canvases!)
        sk_cfg_raw = cfg.get("skull", {})
        by_id_tri = {l.id: l for l in tri_layers}
        for attr, key, candidates in (
            ("orbit_left", "orbit_left", ("eye_screen_left_iris", "eye_screen_left_white_complete", "eye_screen_left_lash_upper")),
            ("orbit_right", "orbit_right", ("eye_screen_right_iris", "eye_screen_right_white_complete", "eye_screen_right_lash_upper")),
        ):
            if key not in sk_cfg_raw:
                for cid in candidates:
                    if cid in by_id_tri:
                        l0 = by_id_tri[cid]
                        r0 = l0.rect
                        # Blink hinge sits slightly below geometric center (top + 0.58 * height) for natural downward lid drop
                        rx = float(r0["left"] + 0.50 * r0["width"]) if isinstance(r0, dict) else float(r0[0] + 0.50 * r0[2])
                        ry = float(r0["top"] + 0.58 * r0["height"]) if isinstance(r0, dict) else float(r0[1] + 0.58 * r0[3])
                        setattr(skull, attr, (rx, ry))
                        break
        params = build_standard_parameters(cfg, present_ids)
        deformers, layer_parent, layer_skin_bindings = _build_deformer_tree(
            tri_layers, cfg, skull, manifest.get("raised_arm_joints_1x")
        )

        meshes: List[ArtMesh] = []
        for lyr in tri_layers:
            assert lyr.uvs_atlas is not None
            sb = layer_skin_bindings.get(lyr.id)
            am = ArtMesh(
                id=lyr.id,
                name=lyr.name,
                parent_id=layer_parent.get(lyr.id),
                draw_order=lyr.draw_order,
                texture_index=lyr.atlas_index,
                positions_canvas=lyr.positions_canvas,
                positions_local=lyr.positions_canvas.copy(),
                uvs=lyr.uvs_atlas,
                indices=lyr.indices,
                skin_indices=sb[0] if sb is not None else None,
                skin_weights=sb[1] if sb is not None else None,
            )
            _apply_mesh_bindings(am, meta_by_id[lyr.id], cfg, skull, present_ids)
            if face_only:
                if am.clip_mask and am.clip_mask not in present_ids:
                    am.clip_mask = None
                # Multiply blend against transparent (0,0,0,0) offscreen canvas turns blush dark grey;
                # use straight alpha normal blend on transparent face-only projection canvases!
                if am.blend_mode == "multiply":
                    am.blend_mode = "normal"
            meshes.append(am)

        physics = [] if face_only else build_physics_chains()
        expressions = build_expressions(cfg)
        motions = build_motions()

        cw = float(manifest["canvas"]["width"])
        ch = float(manifest["canvas"]["height"])
        face_proj = _compute_face_projection_meta(meshes, cw, ch) if face_only else None
        model = PuppetModel(
            name=f"{char_name}_FaceOnly" if face_only else char_name,
            canvas_width=cw,
            canvas_height=ch,
            atlases=["atlas_0.png"],
            parameters=params,
            deformers=deformers,
            meshes=meshes,
            physics=physics,
            expressions=expressions,
            motions=motions,
            metadata={
                "generator": "OpenRig2D",
                "license": "GPL-3.0-only",
                "face_only": face_only,
                **({"face_projection": face_proj} if face_proj else {}),
                "atlas_size": atlas_size,
                "atlas_scale": atlas_scale,
                "min_uv_tile_px": min_uv_px,
                "layer_count": len(meshes),
                "deformer_count": len(deformers),
                "physics_chain_count": len(physics),
                "expression_count": len(expressions),
                "motion_count": len(motions),
                "wardrobe": cfg.get("wardrobe", {}),
                "expression_labels_cn": {
                    "Neutral": "恢复默认",
                    "GentleSmile": "温柔微笑",
                    "BigHappySmile": "开心大笑",
                    "ShyBlush": "害羞脸红",
                    "WinkLeft": "左眼眨眼",
                    "WinkRight": "右眼眨眼",
                    "Surprised": "惊讶惊喜",
                    "Pout": "嘟嘴傲娇",
                    "Worried": "担忧委屈",
                    "Angry": "生气皱眉",
                    "Sleepy": "犯困半眯",
                    "EyesClosedCalm": "闭眼冥想",
                    "Smug": "得意坏笑",
                    "Curious": "好奇挑眉",
                    "ArmRaiseWave": "举手打招呼",
                },
                "motion_labels_cn": {
                    "Idle_BreathBlink": "自然呼吸眨眼 (面捕兼容)",
                    "Idle_GentleBreeze": "轻风微摆待机",
                    "HeadBody_FullTurnShowcase": "3D转头全景展示",
                    "Greet_Wave": "抬手挥手打招呼",
                    "Nod_Agree": "点头赞同",
                    "Shake_No": "摇头拒绝",
                    "HeadTilt_Cute": "卖萌歪头",
                    "Laugh_Bounce": "开心轻跳大笑",
                    "Physics_JellySwirl": "发丝+果冻物理测试",
                    "Shy_LookAway": "害羞移开视线",
                    "Surprised_Jump": "吓一跳惊喜",
                    "Talk_Natural": "自然说话口型",
                    "LookAround": "四处张望",
                    "Wink_Charm": "魅力抛媚眼",
                    "Sigh_Relax": "轻松叹气放松",
                },
            },
        )
        model.save_json(staging / "puppet.json")
        (staging / "base_fingerprint.json").write_text(json.dumps(new_fp, ensure_ascii=False, indent=2), encoding="utf-8")

        rel_manifest = {
            "character_name": char_name,
            "mode": actual_mode,
            "atlas_size": atlas_size,
            "atlas_scale": atlas_scale,
            "min_uv_tile_px": min_uv_px,
            "layers": len(meshes),
            "deformers": len(deformers),
            "physics_chains": len(physics),
            "expressions": len(expressions),
            "motions": len(motions),
            "puppet_sha256": hashlib.sha256((staging / "puppet.json").read_bytes()).hexdigest(),
            "atlas_sha256": hashlib.sha256(atlas_out.read_bytes()).hexdigest(),
        }
        (staging / "release_manifest.json").write_text(json.dumps(rel_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        _atomic_publish(staging, output_dir, ["puppet.json", "atlas_0.png", "base_fingerprint.json", "release_manifest.json"])
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    return {
        "mode": actual_mode,
        "character_name": char_name,
        "output_dir": str(output_dir),
        "layers": len(tri_layers),
        "deformers": len(deformers),
        "physics_chains": len(physics),
        "expressions": len(expressions),
        "motions": len(motions),
        "atlas_scale": atlas_scale,
        "min_uv_tile_px": min_uv_px,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
