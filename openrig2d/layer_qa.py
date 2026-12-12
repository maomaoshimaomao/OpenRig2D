"""Automated Pixel-Level Layer Integrity QA Gate (`layer_qa.py`).

Enforces strict manifest/file integrity (Gate 0) plus 7 automated pixel integrity gates
(detached limb/collar slivers, interior pinholes, face/chin contour notches, collar hair-stubs,
thigh hem-cut seams, dark-hair white halos, and rest silhouette holes) BEFORE packing & compiling `.op2d`.

Usage:
  python -m openrig2d.layer_qa --layers-dir layers [--strict] [--json-report qa_report.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image


def compute_alpha_silhouette_hash(rgba: np.ndarray) -> str:
    """Hash both binary visibility (alpha > 8) and 16-level quantized alpha silhouette.

    Pure RGB recoloring/shading keeps this hash identical; ANY contour/mask/trim change flips it.
    """
    alpha = rgba[:, :, 3]
    vis_mask = (alpha > 8).astype(np.uint8)
    quant_alpha = (alpha >> 4).astype(np.uint8)
    h = hashlib.sha256()
    h.update(f"{alpha.shape[1]}x{alpha.shape[0]}:".encode("ascii"))
    h.update(vis_mask.tobytes())
    h.update(quant_alpha.tobytes())
    return h.hexdigest()


def compute_layers_fingerprint(layers_dir: Path, manifest_path: Path | None = None) -> Dict[str, Any]:
    """Compute a structural + alpha-silhouette fingerprint for all layers in manifest.json."""
    m_path = manifest_path or (layers_dir / "manifest.json")
    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    layers_fp: Dict[str, Dict[str, Any]] = {}
    for rec in manifest["layers"]:
        p = layers_dir / rec["path"]
        rgba = load_rgba(p)
        raw_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        layers_fp[rec["id"]] = {
            "id": rec["id"],
            "name": rec.get("name", rec["id"]),
            "path": rec["path"],
            "draw_order": int(rec["draw_order"]),
            "rect": {k: int(rec["rect"][k]) for k in ("left", "top", "width", "height")},
            "pixel_size": [int(rgba.shape[1]), int(rgba.shape[0])],
            "alpha_silhouette_sha256": compute_alpha_silhouette_hash(rgba),
            "png_sha256": raw_sha,
        }
    return {
        "schema_version": 1,
        "canvas": manifest["canvas"],
        "raised_arm_joints_1x": manifest.get("raised_arm_joints_1x"),
        "manifest_sha256": hashlib.sha256(m_path.read_bytes()).hexdigest(),
        "layer_count": len(layers_fp),
        "layers": layers_fp,
    }

# Cohesive solid layers that must NEVER have disconnected stray pixel debris islands
COHESIVE_SINGLE_COMPONENT_LAYERS = {
    "FaceSkin",
    "Neck_ContinuousCoverage",
    "Mesh_collar",
    "Collar_BackPanel",
    "Mesh_shirt_torso",
    "Mesh_skirt",
    "Mesh_skirt_lining_back",
    "Mesh_thigh_screen_left",
    "Mesh_thigh_screen_right",
    "Mesh_calf_screen_left",
    "Mesh_calf_screen_right",
    "Mesh_upperarm_screen_left",
    "Mesh_upperarm_screen_right",
    "Mesh_forearm_screen_left",
    "Mesh_forearm_screen_right",
    "Mesh_sleeve_screen_left",
    "Mesh_sleeve_screen_right",
}

PINHOLE_CHECK_LAYERS = {
    "FaceSkin",
    "Neck_ContinuousCoverage",
    "Mesh_collar",
    "Mesh_shirt_torso",
    "Mesh_skirt",
    "Mesh_thigh_screen_left",
    "Mesh_thigh_screen_right",
}

HAIR_FRINGE_CHECK_PREFIXES = (
    "HairRoot",
    "FringeLeft",
    "FringeMiddle",
    "FringeRight",
    "SideBob_",
    "hair_side_",
    "hair_back_",
    "HairMidBack_",
)

REST_SKIP_IDS = {
    "ArmRaiseR_Sleeve",
    "ArmRaiseR_Upperarm",
    "ArmRaiseR_Forearm",
    "ArmRaiseR_Hand",
    "eye_screen_left_closed_line",
    "eye_screen_left_smile_line",
    "eye_screen_right_closed_line",
    "eye_screen_right_smile_line",
    "mouth_cavity",
    "mouth_tongue",
    "mouth_upper_teeth_simple",
    "mouth_lower_teeth_simple",
}


def load_rgba(path: Path) -> np.ndarray:
    return np.array(Image.open(path).convert("RGBA"))


def check_detached_slivers(layers_dir: Path, layers_meta: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    for meta in layers_meta:
        lid = meta["id"]
        if lid not in COHESIVE_SINGLE_COMPONENT_LAYERS:
            continue
        p = layers_dir / meta["path"]
        if not p.exists():
            continue
        rgba = load_rgba(p)
        mask = (rgba[:, :, 3] > 14).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 2:
            continue
        areas = sorted([int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n)], reverse=True)
        debris = [a for a in areas[1:] if a >= 3]
        if debris:
            sev = "ERROR" if (max(debris) >= 15 or sum(debris) >= 40) else "WARNING"
            issues.append(
                {
                    "gate": "detached_slivers",
                    "severity": sev,
                    "layer": lid,
                    "detail": f"{len(debris)} disconnected debris island(s): areas={debris[:8]} (total={sum(debris)} px)",
                }
            )
    return issues


def check_interior_pinholes(layers_dir: Path, layers_meta: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    for meta in layers_meta:
        lid = meta["id"]
        if lid not in PINHOLE_CHECK_LAYERS:
            continue
        p = layers_dir / meta["path"]
        if not p.exists():
            continue
        rgba = load_rgba(p)
        solid = (rgba[:, :, 3] > 200).astype(np.uint8)
        inv = 1 - solid
        n, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
        h, w = solid.shape
        holes = []
        for i in range(1, n):
            x, y, bw, bh, area = [int(v) for v in stats[i]]
            if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
                continue
            if 4 <= area <= 220:
                holes.append((x, y, area))
        if holes:
            issues.append(
                {
                    "gate": "interior_pinholes",
                    "severity": "ERROR",
                    "layer": lid,
                    "detail": f"{len(holes)} accidental transparent pinhole(s) inside solid layer: {holes[:5]}",
                }
            )
    return issues


def check_face_contour_notches(layers_dir: Path, layers_meta: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    meta = next((m for m in layers_meta if m["id"] == "FaceSkin"), None)
    if not meta:
        return issues
    p = layers_dir / meta["path"]
    if not p.exists():
        return issues
    rgba = load_rgba(p)
    a = rgba[:, :, 3]
    h, w = a.shape
    xL = np.full(h, np.nan)
    xR = np.full(h, np.nan)
    for y in range(h):
        xs = np.where(a[y] > 128)[0]
        if len(xs) > 20:
            xL[y] = float(xs[0])
            xR[y] = float(xs[-1])

    # Check cheek-to-jaw region (y in [42%..88%] of height) for sudden horizontal ledges/notches
    # (excluding the natural rounded chin-tip cap below 88% where dx/dy steepens organically)
    y0, y1 = int(h * 0.42), int(h * 0.88)
    for side_name, arr in (("left", xL), ("right", xR)):
        max_jump = 0.0
        jump_y = -1
        for y in range(y0, y1 - 3):
            if np.isfinite(arr[y]) and np.isfinite(arr[y + 3]):
                jump = abs(arr[y + 3] - arr[y])
                if jump > max_jump:
                    max_jump = jump
                    jump_y = y
        if max_jump >= 8.0:
            issues.append(
                {
                    "gate": "face_contour_notches",
                    "severity": "ERROR",
                    "layer": "FaceSkin",
                    "detail": f"{side_name} cheek/jaw contour has sharp step/notch of {max_jump:.1f} px at local y={jump_y}",
                }
            )

    # Check asymmetric ear-wing bulge: compare cheek max width at y in [42%..65%] vs forehead width at y=34%
    y_fore = int(h * 0.34)
    if np.isfinite(xR[y_fore]) and np.isfinite(xL[y_fore]):
        fore_half_r = xR[y_fore] - 0.5 * w
        cheek_max_r = float(np.nanmax(xR[int(h * 0.44) : int(h * 0.62)])) - 0.5 * w
        if cheek_max_r - fore_half_r > 24.0:
            issues.append(
                {
                    "gate": "face_contour_notches",
                    "severity": "ERROR",
                    "layer": "FaceSkin",
                    "detail": f"Right cheek/ear-wing protrudes {cheek_max_r - fore_half_r:.1f} px past forehead contour",
                }
            )
    return issues


def check_collar_shoulder_dark_stubs(layers_dir: Path, layers_meta: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    # Check Mesh_collar upper outer corners and Mesh_shirt_torso upper shoulder slopes for dark hair-stub remnants
    col_meta = next((m for m in layers_meta if m["id"] == "Mesh_collar"), None)
    if col_meta and (layers_dir / col_meta["path"]).exists():
        rgba = load_rgba(layers_dir / col_meta["path"])
        h, w = rgba.shape[:2]
        lum = 0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
        yy, xx = np.mgrid[0:h, 0:w]
        # Upper-outer bevel strictly outside collar inner neckline
        flank = ((xx < int(w * 0.19)) | (xx > int(w * 0.81))) & (yy < int(h * 0.30))
        dark_stubs = flank & (rgba[:, :, 3] > 40) & (lum < 120)
        cnt = int(dark_stubs.sum())
        if cnt >= 12:
            issues.append(
                {
                    "gate": "collar_shoulder_dark_stubs",
                    "severity": "ERROR",
                    "layer": "Mesh_collar",
                    "detail": f"{cnt} dark hair-stub pixels detected on upper-outer collar corners",
                }
            )

    sh_meta = next((m for m in layers_meta if m["id"] == "Mesh_shirt_torso"), None)
    if sh_meta and (layers_dir / sh_meta["path"]).exists():
        rgba = load_rgba(layers_dir / sh_meta["path"])
        h, w = rgba.shape[:2]
        lum = 0.299 * rgba[:, :, 0] + 0.587 * rgba[:, :, 1] + 0.114 * rgba[:, :, 2]
        yy, xx = np.mgrid[0:h, 0:w]
        # Above shoulder slope on left & right of collar
        above_l = (xx >= 16) & (xx <= 80) & (yy < (26.0 - 0.24 * (xx - 20.0)))
        above_r = (xx >= w - 80) & (xx <= w - 16) & (yy < (26.0 - 0.24 * ((w - 20.0) - xx)))
        stubs = (above_l | above_r) & (rgba[:, :, 3] > 35) & (lum < 130)
        cnt = int(stubs.sum())
        if cnt >= 8:
            issues.append(
                {
                    "gate": "collar_shoulder_dark_stubs",
                    "severity": "ERROR",
                    "layer": "Mesh_shirt_torso",
                    "detail": f"{cnt} dark stray hair-stub pixels above shoulder slope",
                }
            )
    return issues


def check_thigh_hem_continuity(layers_dir: Path, layers_meta: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    for lid in ("Mesh_thigh_screen_left", "Mesh_thigh_screen_right"):
        meta = next((m for m in layers_meta if m["id"] == lid), None)
        if not meta or not (layers_dir / meta["path"]).exists():
            continue
        rgba = load_rgba(layers_dir / meta["path"])
        a = rgba[:, :, 3]
        h, w = a.shape
        xL = np.full(h, np.nan)
        xR = np.full(h, np.nan)
        for y in range(h):
            xs = np.where(a[y] > 128)[0]
            if len(xs) > 20:
                xL[y] = float(xs[0])
                xR[y] = float(xs[-1])

        # Upper-mid thigh skirt-hem zone (y in [135..200]) must have smooth unbroken silhouette
        y0, y1 = min(135, h - 10), min(200, h - 4)
        for side_name, arr in (("left", xL), ("right", xR)):
            max_jump = 0.0
            jump_y = -1
            for y in range(y0, y1 - 3):
                if np.isfinite(arr[y]) and np.isfinite(arr[y + 3]):
                    jump = abs(arr[y + 3] - arr[y])
                    if jump > max_jump:
                        max_jump = jump
                        jump_y = y
            if max_jump >= 7.0:
                issues.append(
                    {
                        "gate": "thigh_hem_continuity",
                        "severity": "ERROR",
                        "layer": lid,
                        "detail": f"{side_name} thigh edge has skirt-hem step notch ({max_jump:.1f} px jump at local y={jump_y})",
                    }
                )
    return issues


def check_dark_hair_white_fringe(layers_dir: Path, layers_meta: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues: List[Dict[str, Any]] = []
    for meta in layers_meta:
        lid = meta["id"]
        if not any(lid.startswith(pfx) for pfx in HAIR_FRINGE_CHECK_PREFIXES):
            continue
        p = layers_dir / meta["path"]
        if not p.exists():
            continue
        rgba = load_rgba(p)
        a = rgba[:, :, 3]
        semi = (a >= 25) & (a <= 215)
        semi_cnt = int(semi.sum())
        if semi_cnt < 100:
            continue
        rgb = rgba[:, :, :3].astype(np.float32)
        lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        sat = np.max(rgb, axis=2) - np.min(rgb, axis=2)
        white_halo = semi & (lum > 215.0) & (sat < 28.0)
        halo_cnt = int(white_halo.sum())
        ratio = halo_cnt / float(semi_cnt)
        if halo_cnt >= 60 and ratio >= 0.035:
            issues.append(
                {
                    "gate": "dark_hair_white_fringe",
                    "severity": "WARNING",
                    "layer": lid,
                    "detail": f"{halo_cnt} bright low-sat semi-transparent edge pixels ({ratio*100:.1f}% of rim)",
                }
            )
    return issues


def check_rest_silhouette_holes(
    layers_dir: Path, manifest: Dict[str, Any]
) -> List[Dict[str, Any]]:
    """Composite all rest-visible layers onto full canvas and flag interior transparent gaps."""
    issues: List[Dict[str, Any]] = []
    cw, ch = int(manifest["canvas"]["width"]), int(manifest["canvas"]["height"])
    alpha_accum = np.zeros((ch, cw), dtype=np.float32)
    for meta in manifest["layers"]:
        lid = meta["id"]
        if meta.get("hidden") or lid in REST_SKIP_IDS or meta.get("clip_to"):
            continue
        p = layers_dir / meta["path"]
        if not p.exists():
            continue
        r = meta["rect"]
        rgba = load_rgba(p)
        # Resize to rect canvas size (handles density=2 high-res layers!)
        if rgba.shape[1] != r["width"] or rgba.shape[0] != r["height"]:
            rgba = cv2.resize(rgba, (r["width"], r["height"]), interpolation=cv2.INTER_AREA)
        x0, y0 = int(r["left"]), int(r["top"])
        x1, y1 = min(cw, x0 + r["width"]), min(ch, y0 + r["height"])
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        if x1 <= dx0 or y1 <= dy0:
            continue
        a_src = rgba[sy0 : sy0 + (y1 - dy0), sx0 : sx0 + (x1 - dx0), 3].astype(np.float32) / 255.0
        alpha_accum[dy0:y1, dx0:x1] = 1.0 - (1.0 - alpha_accum[dy0:y1, dx0:x1]) * (1.0 - a_src)

    solid = (alpha_accum > 0.35).astype(np.uint8)
    inv = 1 - solid
    n, _, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    # Exclude natural gap between arms/body or between legs (large > 4500px or touching canvas border)
    bad_holes = []
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if x == 0 or y == 0 or x + bw >= cw or y + bh >= ch:
            continue
        # Ignore intentional small holes inside chest bow loops (x in [565..715], y in [455..550])
        if 565 <= x <= 715 and 455 <= y <= 550 and area < 900:
            continue
        # Ignore intentional airy flyaway hair-strand gaps flanking the outer bob (y < 430, x < 540 or x > 735)
        if y < 430 and (x + bw < 545 or x > 730):
            continue
        if 6 <= area <= 2500:
            bad_holes.append({"x": x, "y": y, "w": bw, "h": bh, "area": area})
    if bad_holes:
        issues.append(
            {
                "gate": "rest_silhouette_holes",
                "severity": "WARNING",
                "layer": "<rest_composite>",
                "detail": f"{len(bad_holes)} unexpected interior gap(s) in rest composite: {bad_holes[:6]}",
            }
        )
    return issues


def check_manifest_integrity(layers_dir: Path, manifest: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Gate 0 (P0-1): Strictly verify manifest schema, unique IDs, file existence, readability, and exact pixel_size."""
    issues: List[Dict[str, Any]] = []
    canvas = manifest.get("canvas")
    if not isinstance(canvas, dict) or int(canvas.get("width", 0)) <= 0 or int(canvas.get("height", 0)) <= 0:
        issues.append({
            "gate": "manifest_integrity",
            "severity": "ERROR",
            "layer": "<manifest>",
            "detail": f"Invalid or missing canvas dimensions: {canvas}",
        })

    layers = manifest.get("layers")
    if not isinstance(layers, list) or not layers:
        issues.append({
            "gate": "manifest_integrity",
            "severity": "ERROR",
            "layer": "<manifest>",
            "detail": "manifest['layers'] must be a non-empty list",
        })
        return issues

    base_resolved = layers_dir.resolve()
    seen_ids: set[str] = set()
    for idx, meta in enumerate(layers):
        if not isinstance(meta, dict):
            issues.append({
                "gate": "manifest_integrity",
                "severity": "ERROR",
                "layer": f"<index:{idx}>",
                "detail": "Layer entry must be an object",
            })
            continue
        lid = str(meta.get("id", "")).strip()
        if not lid:
            issues.append({
                "gate": "manifest_integrity",
                "severity": "ERROR",
                "layer": f"<index:{idx}>",
                "detail": "Missing required layer 'id'",
            })
            continue
        if lid in seen_ids:
            issues.append({
                "gate": "manifest_integrity",
                "severity": "ERROR",
                "layer": lid,
                "detail": f"Duplicate layer id '{lid}' in manifest.json",
            })
        seen_ids.add(lid)

        for req_k in ("path", "rect", "pixel_size", "draw_order"):
            if req_k not in meta:
                issues.append({
                    "gate": "manifest_integrity",
                    "severity": "ERROR",
                    "layer": lid,
                    "detail": f"Missing required field '{req_k}'",
                })

        rect = meta.get("rect")
        if isinstance(rect, dict):
            if int(rect.get("width", 0)) <= 0 or int(rect.get("height", 0)) <= 0:
                issues.append({
                    "gate": "manifest_integrity",
                    "severity": "ERROR",
                    "layer": lid,
                    "detail": f"Non-positive rect dimensions: {rect}",
                })

        rel_path = meta.get("path")
        if not isinstance(rel_path, str) or not rel_path.strip():
            continue
        p = (layers_dir / rel_path).resolve()
        if not p.is_relative_to(base_resolved):
            issues.append({
                "gate": "manifest_integrity",
                "severity": "ERROR",
                "layer": lid,
                "detail": f"Layer path escapes layers_dir: {rel_path}",
            })
            continue
        if not p.is_file():
            issues.append({
                "gate": "manifest_integrity",
                "severity": "ERROR",
                "layer": lid,
                "detail": f"Required layer PNG is missing: {rel_path}",
            })
            continue

        try:
            with Image.open(p) as im:
                im.load()
                aw, ah = im.size
        except Exception as exc:
            issues.append({
                "gate": "manifest_integrity",
                "severity": "ERROR",
                "layer": lid,
                "detail": f"Corrupt or unreadable PNG '{rel_path}': {exc}",
            })
            continue

        ps = meta.get("pixel_size")
        if not isinstance(ps, (list, tuple)) or len(ps) != 2 or int(ps[0]) != aw or int(ps[1]) != ah:
            issues.append({
                "gate": "manifest_integrity",
                "severity": "ERROR",
                "layer": lid,
                "detail": f"PNG size mismatch for '{rel_path}': actual=({aw},{ah}) vs manifest pixel_size={ps}",
            })
    return issues


def run_qa(layers_dir: Path, manifest_path: Path | None = None) -> Dict[str, Any]:
    m_path = manifest_path or (layers_dir / "manifest.json")
    if not m_path.is_file():
        err = {
            "gate": "manifest_integrity",
            "severity": "ERROR",
            "layer": "<manifest>",
            "detail": f"Missing manifest file: {m_path}",
        }
        return {
            "layers_dir": str(layers_dir),
            "layer_count": 0,
            "passed": False,
            "error_count": 1,
            "warning_count": 0,
            "errors": [err],
            "warnings": [],
        }

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    layers_meta = manifest.get("layers", [])

    all_issues: List[Dict[str, Any]] = []
    manifest_issues = check_manifest_integrity(layers_dir, manifest)
    all_issues.extend(manifest_issues)

    # Run pixel-level gates only when manifest & files are structurally intact so errors are never masked
    if not any(x["severity"] == "ERROR" for x in manifest_issues):
        all_issues.extend(check_detached_slivers(layers_dir, layers_meta))
        all_issues.extend(check_interior_pinholes(layers_dir, layers_meta))
        all_issues.extend(check_face_contour_notches(layers_dir, layers_meta))
        all_issues.extend(check_collar_shoulder_dark_stubs(layers_dir, layers_meta))
        all_issues.extend(check_thigh_hem_continuity(layers_dir, layers_meta))
        all_issues.extend(check_dark_hair_white_fringe(layers_dir, layers_meta))
        all_issues.extend(check_rest_silhouette_holes(layers_dir, manifest))

    errors = [x for x in all_issues if x["severity"] == "ERROR"]
    warnings = [x for x in all_issues if x["severity"] == "WARNING"]
    return {
        "layers_dir": str(layers_dir),
        "layer_count": len(layers_meta),
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pixel-level OpenRig2D layer integrity QA gate (strict by default).")
    parser.add_argument(
        "--layers-dir",
        type=Path,
        default=None,
        help="Directory containing layer PNGs and manifest.json (defaults to manifest parent or ./layers_v2)",
    )
    parser.add_argument("--manifest", type=Path, default=None, help="Optional override path for manifest.json")
    parser.add_argument("--json-report", type=Path, default=None, help="Optional JSON report output path")
    parser.add_argument("--strict", action="store_true", default=True, help="Exit non-zero on any ERROR (default: True)")
    parser.add_argument("--no-strict", dest="strict", action="store_false", help="Report errors without exiting non-zero")
    args = parser.parse_args()

    layers_dir = args.layers_dir
    if layers_dir is None:
        layers_dir = args.manifest.resolve().parent if args.manifest else (Path(__file__).resolve().parent / "layers_v2")

    report = run_qa(layers_dir, args.manifest)
    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for w in report["warnings"]:
        print(f"[WARN ] [{w['gate']}] {w['layer']}: {w['detail']}")
    for e in report["errors"]:
        print(f"[ERROR] [{e['gate']}] {e['layer']}: {e['detail']}", file=sys.stderr)

    status = "PASSED" if report["passed"] else "FAILED"
    print(
        f"[LayerForgeQA {status}] {layers_dir.name}: {report['layer_count']} layers, "
        f"{report['error_count']} error(s), {report['warning_count']} warning(s)."
    )
    return 1 if (args.strict and not report["passed"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
