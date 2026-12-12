"""Reusable OpenRig2D Layer Refinement & Analysis Toolkit (`layer_forge_ops.py`).

Absorbed & adapted for Python/OpenCV/OpenRig2D pipelines from pengx17/live2d-forge:
  1. `guided_filter_alpha`: O(N) He-Sun-Tang Guided Filter snapping jagged AI alpha edges
     back onto crisp original illustration strokes.
  2. `restore_orig_pigment`: Restores faded/haloed foreground RGB along semi-transparent edges.
  3. `remediate_backhair_fog`: Multi-scale Gaussian visible-hair color propagation + EDT AO
     to cure washed-out/foggy AI-inpainted back hair behind neck/body.
  4. `dissolve_internal_skin_seam`: Width-normalized skin profile seam dissolver for
     thighs, bare shoulders, or segmented limbs.
  5. `extract_hair_flow_field`: 2D Structure Tensor (Jxx/Jxy/Jyy) brushstroke tangent &
     coherence field for curl-aware hair physics authoring.
  6. `separate_iris_gloss_polar`: Polar-coordinate (r, theta) iris highlight extraction +
     seamless underlying iris inpainting for independent Additive gloss motion.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np


def guided_filter_alpha(
    rgba: np.ndarray,
    guide_rgb: np.ndarray,
    radius: int = 4,
    eps: float = 1e-3,
    band_px: int = 4,
) -> np.ndarray:
    """Snap semi-transparent alpha edges onto crisp original RGB strokes via Guided Filter.

    Only refines pixels within `band_px` of the alpha boundary so interior opaque art
    remains 100% untouched.
    """
    out = rgba.copy()
    alpha = out[:, :, 3].astype(np.float32) / 255.0
    guide = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(alpha, cv2.CV_32F, ksize)
    corr_Ip = cv2.boxFilter(guide * alpha, cv2.CV_32F, ksize)
    cov_Ip = corr_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    q = np.clip(mean_a * guide + mean_b, 0.0, 1.0)

    # Restrict update strictly to the silhouette edge band
    solid = (out[:, :, 3] > 235).astype(np.uint8)
    empty = (out[:, :, 3] < 15).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_px + 1, 2 * band_px + 1))
    interior = cv2.erode(solid, ker, iterations=1) > 0
    exterior = cv2.erode(empty, ker, iterations=1) > 0
    edge_band = ~(interior | exterior)

    refined = alpha.copy()
    refined[edge_band] = q[edge_band]
    out[:, :, 3] = np.clip(np.round(refined * 255.0), 0, 255).astype(np.uint8)
    return out


def restore_orig_pigment(
    rgba: np.ndarray,
    orig_rgb: np.ndarray,
    edge_band_px: int = 3,
    blend: float = 0.85,
) -> np.ndarray:
    """Restore faded/haloed foreground RGB along semi-transparent boundary pixels from orig_rgb."""
    out = rgba.copy()
    a = out[:, :, 3]
    fg = (a > 12).astype(np.uint8)
    solid = (a > 240).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge_band_px + 1, 2 * edge_band_px + 1))
    deep_solid = cv2.erode(solid, ker, iterations=1) > 0
    rim = (fg > 0) & (~deep_solid)
    if not rim.any():
        return out

    # Only restore where orig_rgb is darker/richer than washed-out white/gray fringe
    cur_f = out[:, :, :3].astype(np.float32)
    ori_f = orig_rgb.astype(np.float32)
    cur_lum = 0.299 * cur_f[:, :, 0] + 0.587 * cur_f[:, :, 1] + 0.114 * cur_f[:, :, 2]
    ori_lum = 0.299 * ori_f[:, :, 0] + 0.587 * ori_f[:, :, 1] + 0.114 * ori_f[:, :, 2]
    fringe = rim & (cur_lum > ori_lum + 8.0)
    if fringe.any():
        out[fringe, :3] = np.clip(
            cur_f[fringe] * (1.0 - blend) + ori_f[fringe] * blend, 0, 255
        ).astype(np.uint8)
    return out


def remediate_backhair_fog(
    back_hair_rgba: np.ndarray,
    occluders_mask: np.ndarray,
    ao_strength: float = 0.08,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Cure washed-out/foggy AI-inpainted back hair behind neck/torso using multi-scale
    Gaussian visible-hair pigment propagation + Euclidean Distance Transform AO.

    `occluders_mask`: bool/uint8 array (H, W), True where head/neck/torso occlude back hair.
    """
    out = back_hair_rgba.copy()
    h, w = out.shape[:2]
    occ = occluders_mask.astype(bool)
    bh_m = out[:, :, 3] > 20
    vis_hair = bh_m & (~occ)
    occ_hair = bh_m & occ

    if int(vis_hair.sum()) < 400 or int(occ_hair.sum()) < 150:
        return out, {"fog_pixels_fixed": 0, "skipped": True}

    rgb = out[:, :, :3].astype(np.float32)
    vis_f = vis_hair.astype(np.float32)

    # Multi-scale visible hair pigment propagation (local sigma=28, far sigma=85)
    den_loc = np.maximum(cv2.GaussianBlur(vis_f, (0, 0), 28.0), 1e-5)
    den_far = np.maximum(cv2.GaussianBlur(vis_f, (0, 0), 85.0), 1e-5)
    wl = np.clip(den_loc * 3.5, 0.0, 1.0)

    target = np.zeros_like(rgb)
    for c in range(3):
        ch_w = rgb[:, :, c] * vis_f
        loc_c = cv2.GaussianBlur(ch_w, (0, 0), 28.0) / den_loc
        far_c = cv2.GaussianBlur(ch_w, (0, 0), 85.0) / den_far
        target[:, :, c] = loc_c * wl + far_c * (1.0 - wl)

    # Distance inside occluder for subtle ambient occlusion darkening behind neck/body
    dist_occ = cv2.distanceTransform(occ.astype(np.uint8), cv2.DIST_L2, 5)
    ao = 1.0 - ao_strength * np.clip((dist_occ - 10.0) / 55.0, 0.0, 1.0)
    target *= ao[:, :, None]

    # Detect foggy pixels inside occluded region: significantly brighter or washed-out vs local target
    lum_cur = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    lum_tgt = 0.299 * target[:, :, 0] + 0.587 * target[:, :, 1] + 0.114 * target[:, :, 2]
    sat_cur = np.max(rgb, axis=2) - np.min(rgb, axis=2)
    sat_vis_med = float(np.median(sat_cur[vis_hair]))

    fog_mask = occ_hair & (
        (lum_cur > lum_tgt + 24.0)
        | ((lum_cur > lum_tgt + 14.0) & (sat_cur < 0.55 * max(sat_vis_med, 12.0)))
    )
    fog_cnt = int(fog_mask.sum())
    if fog_cnt > 0:
        fog_w = cv2.GaussianBlur(fog_mask.astype(np.float32), (0, 0), 4.0) * occ_hair.astype(np.float32)
        fog_w = np.clip(fog_w * 1.15, 0.0, 0.92)[:, :, None]
        blended = rgb * (1.0 - fog_w) + target * fog_w
        out[:, :, :3] = np.clip(np.round(blended), 0, 255).astype(np.uint8)

    return out, {"fog_pixels_fixed": fog_cnt, "vis_sat_median": round(sat_vis_med, 2)}


def dissolve_internal_skin_seam(
    rgba: np.ndarray,
    y_start: int,
    y_end: int,
    ref_y_start: int,
    ref_y_end: int,
    shade_top: float = 0.96,
) -> np.ndarray:
    """Dissolve a horizontal seam across a segmented limb/torso using width-normalized skin profile."""
    out = rgba.copy()
    h, w = out.shape[:2]
    y_start, y_end = max(0, y_start), min(h - 1, y_end)
    ref_rows = out[ref_y_start:ref_y_end, :, :3].astype(np.float32)
    ref_a = out[ref_y_start:ref_y_end, :, 3]

    prof = np.zeros((256, 3), dtype=np.float32)
    counts = np.zeros((256, 1), dtype=np.float32)
    for ry in range(ref_rows.shape[0]):
        rxs = np.where(ref_a[ry] > 200)[0]
        if len(rxs) < 16:
            continue
        rx0, rx1 = float(rxs[0]), float(rxs[-1])
        u_idx = np.clip(np.round((rxs - rx0) / max(rx1 - rx0, 1.0) * 255.0).astype(int), 0, 255)
        for iu, px_x in zip(u_idx, rxs):
            prof[iu] += ref_rows[ry, px_x]
            counts[iu] += 1.0
    good = np.where(counts[:, 0] > 0)[0]
    if len(good) < 4:
        return out
    for c in range(3):
        prof[:, c] = np.interp(np.arange(256), good, prof[good, c] / counts[good, 0])

    span = max(1, y_end - y_start)
    pad = max(6, span // 4)
    xs_row = np.arange(w, dtype=np.float64)
    for y in range(y_start, y_end + 1):
        xs = np.where(out[y, :, 3] > 128)[0]
        if len(xs) < 16:
            continue
        xl, xr = float(xs[0]), float(xs[-1])
        if y - y_start < pad:
            wt = (y - y_start) / float(pad)
        elif y_end - y < pad:
            wt = (y_end - y) / float(pad)
        else:
            wt = 1.0
        wt = wt * wt * (3.0 - 2.0 * wt)
        shade = shade_top + (1.0 - shade_top) * ((y - y_start) / float(span))
        u_idx = np.clip(np.round((xs_row - xl) / max(xr - xl, 1.0) * 255.0).astype(int), 0, 255)
        synth = np.clip(prof[u_idx] * shade, 0, 255)
        inside = out[y, :, 3] > 12
        out[y, inside, :3] = np.clip(
            out[y, inside, :3].astype(np.float32) * (1.0 - wt) + synth[inside] * wt, 0, 255
        ).astype(np.uint8)
    return out


def extract_hair_flow_field(
    hair_rgba: np.ndarray,
    grid_n: int = 32,
) -> Dict[str, Any] | None:
    """Compute a 2D Structure-Tensor brushstroke tangent & coherence flow field.

    Returns grid_n x grid_n unit tangent vectors (tx, ty pointing downward along strand growth),
    coherence [0..1], and global mean tangent angle (deg from vertical) for physics alignment.
    """
    a_mask = hair_rgba[:, :, 3] > 20
    if int(a_mask.sum()) < 400:
        return None
    ys, xs = np.where(a_mask)
    bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    if (bx1 - bx0) < 24 or (by1 - by0) < 24:
        return None

    rw, rh = 128, 128
    crop = hair_rgba[by0:by1, bx0:bx1]
    small = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_LINEAR)
    alp = small[:, :, 3].astype(np.float32) / 255.0
    lum = (
        0.299 * small[:, :, 0].astype(np.float32)
        + 0.587 * small[:, :, 1].astype(np.float32)
        + 0.114 * small[:, :, 2].astype(np.float32)
    ) / 255.0
    lum_sm = cv2.GaussianBlur(lum, (0, 0), 1.0)

    gx = cv2.Sobel(lum_sm, cv2.CV_32F, 1, 0, ksize=3) * 0.25
    gy = cv2.Sobel(lum_sm, cv2.CV_32F, 0, 1, ksize=3) * 0.25
    wt = np.where(alp > 0.12, alp * alp, 0.0).astype(np.float32)

    # Smooth structure tensor over strand scale (sigma=3.0)
    jxx = cv2.GaussianBlur(gx * gx * wt, (0, 0), 3.0)
    jxy = cv2.GaussianBlur(gx * gy * wt, (0, 0), 3.0)
    jyy = cv2.GaussianBlur(gy * gy * wt, (0, 0), 3.0)
    w_sm = cv2.GaussianBlur(wt, (0, 0), 3.0)

    # Downsample tensor to grid_n x grid_n
    gxx = cv2.resize(jxx, (grid_n, grid_n), interpolation=cv2.INTER_AREA)
    gxy = cv2.resize(jxy, (grid_n, grid_n), interpolation=cv2.INTER_AREA)
    gyy = cv2.resize(jyy, (grid_n, grid_n), interpolation=cv2.INTER_AREA)
    gw = cv2.resize(w_sm, (grid_n, grid_n), interpolation=cv2.INTER_AREA)

    # Minor eigenvector (orthogonal to luminance gradient) = brushstroke strand tangent!
    diff = gxx - gyy
    disc = np.sqrt(diff * diff + 4.0 * gxy * gxy)
    lam1 = 0.5 * (gxx + gyy + disc)
    lam2 = 0.5 * (gxx + gyy - disc)
    coherence = np.where(lam1 + lam2 > 1e-8, (lam1 - lam2) / (lam1 + lam2 + 1e-8), 0.0)

    # Gradient angle theta_grad = 0.5 * atan2(2*jxy, jxx - jyy); tangent = theta_grad + pi/2
    theta_t = 0.5 * np.arctan2(2.0 * gxy, diff) + 0.5 * np.pi
    tx = np.cos(theta_t)
    ty = np.sin(theta_t)
    # Orient consistently downward (ty >= 0) along gravity/strand growth
    flip = ty < 0
    tx = np.where(flip, -tx, tx)
    ty = np.where(flip, -ty, ty)

    valid = (gw > 0.08) & (coherence > 0.15)
    if valid.any():
        weights = gw[valid] * coherence[valid]
        mean_tx = float(np.sum(tx[valid] * weights) / np.sum(weights))
        mean_ty = float(np.sum(ty[valid] * weights) / np.sum(weights))
        mean_tilt_deg = float(np.degrees(np.arctan2(mean_tx, max(mean_ty, 1e-6))))
    else:
        mean_tilt_deg = 0.0

    return {
        "bbox": [bx0, by0, bx1, by1],
        "grid_n": grid_n,
        "tx": tx,
        "ty": ty,
        "coherence": coherence,
        "weight": gw,
        "mean_tilt_deg": round(mean_tilt_deg, 2),
        "mean_coherence": round(float(np.mean(coherence[valid])) if valid.any() else 0.0, 3),
    }


def separate_iris_gloss_polar(
    iris_rgba: np.ndarray,
    v_thresh: int = 224,
    chroma_max: float = 0.22,
    n_rad: int = 18,
    n_ang: int = 24,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Split specular gloss highlights off an iris RGBA and polar-inpaint the iris underneath.

    Returns `(clean_iris_rgba, gloss_rgba, stats)` so gloss can ride on an Additive layer
    with zero dark hole during gaze/iris jelly physics.
    """
    h, w = iris_rgba.shape[:2]
    a = iris_rgba[:, :, 3]
    inner = a > 120
    if int(inner.sum()) < 100:
        return iris_rgba.copy(), np.zeros_like(iris_rgba), {"gloss_pixels": 0}

    ys, xs = np.where(inner)
    cx, cy = float(xs.mean()), float(ys.mean())
    rx = max(4.0, 0.5 * (xs.max() - xs.min()))
    ry = max(4.0, 0.5 * (ys.max() - ys.min()))

    rgb = iris_rgba[:, :, :3].astype(np.float32)
    mx = np.max(rgb, axis=2)
    mn = np.min(rgb, axis=2)
    chroma = np.where(mx > 1.0, (mx - mn) / np.maximum(mx, 1.0), 0.0)
    gloss_core = inner & (mx >= float(v_thresh)) & (chroma <= chroma_max)
    gloss_px = int(gloss_core.sum())

    if gloss_px < 4 or gloss_px > int(0.18 * inner.sum()):
        return iris_rgba.copy(), np.zeros_like(iris_rgba), {"gloss_pixels": 0}

    # Soft feathered gloss layer
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hole = (cv2.dilate(gloss_core.astype(np.uint8), ker, iterations=1) > 0) & inner
    gloss_a = cv2.GaussianBlur(gloss_core.astype(np.float32) * 255.0, (0, 0), 0.8)
    gloss_rgba = np.zeros_like(iris_rgba)
    gloss_rgba[:, :, :3] = iris_rgba[:, :, :3]
    gloss_rgba[:, :, 3] = np.clip(np.round(gloss_a * (a.astype(np.float32) / 255.0)), 0, 255).astype(np.uint8)

    # Polar (r, theta) ring-average inpainting of the underlying iris
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx - cx) / rx
    ny = (yy - cy) / ry
    rad = np.sqrt(nx * nx + ny * ny)
    ang = (np.arctan2(ny, nx) + np.pi) / (2.0 * np.pi)  # [0, 1)
    r_bin = np.clip((rad * (n_rad - 1)).astype(int), 0, n_rad - 1)
    a_bin = np.clip((ang * n_ang).astype(int), 0, n_ang - 1)

    donor = inner & (~hole)
    rad_rgb = np.zeros((n_rad, 3), dtype=np.float32)
    rad_cnt = np.zeros(n_rad, dtype=np.float32)
    cell_rgb = np.zeros((n_rad, n_ang, 3), dtype=np.float32)
    cell_cnt = np.zeros((n_rad, n_ang), dtype=np.float32)

    dy_idx, dx_idx = np.where(donor)
    for y_i, x_i in zip(dy_idx, dx_idx):
        rb, ab = r_bin[y_i, x_i], a_bin[y_i, x_i]
        px = rgb[y_i, x_i]
        rad_rgb[rb] += px
        rad_cnt[rb] += 1.0
        cell_rgb[rb, ab] += px
        cell_cnt[rb, ab] += 1.0

    # Fallback global median iris tone if any radial ring is empty
    med_rgb = np.median(rgb[donor], axis=0) if donor.any() else np.array([120.0, 80.0, 80.0], dtype=np.float32)
    for rb in range(n_rad):
        if rad_cnt[rb] > 0:
            rad_rgb[rb] /= rad_cnt[rb]
        else:
            rad_rgb[rb] = med_rgb

    clean = iris_rgba.copy()
    hy_idx, hx_idx = np.where(hole)
    for y_i, x_i in zip(hy_idx, hx_idx):
        rb, ab = r_bin[y_i, x_i], a_bin[y_i, x_i]
        # Blend same-radius neighbor angular bins (mirror/adjacent) + radial ring mean
        acc = rad_rgb[rb] * 1.5
        w_tot = 1.5
        for dab in (-2, -1, 1, 2):
            nab = (ab + dab) % n_ang
            if cell_cnt[rb, nab] > 0:
                acc = acc + (cell_rgb[rb, nab] / cell_cnt[rb, nab])
                w_tot += 1.0
        clean[y_i, x_i, :3] = np.clip(np.round(acc / w_tot), 0, 255).astype(np.uint8)

    # Smooth transition along hole rim
    hole_blur = cv2.GaussianBlur(clean[:, :, :3].astype(np.float32), (0, 0), 1.2)
    rim_w = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 1.0)[:, :, None]
    clean[:, :, :3] = np.clip(
        np.round(clean[:, :, :3].astype(np.float32) * (1.0 - 0.35 * rim_w) + hole_blur * (0.35 * rim_w)),
        0,
        255,
    ).astype(np.uint8)

    return clean, gloss_rgba, {"gloss_pixels": gloss_px, "hole_pixels": int(hole.sum())}
