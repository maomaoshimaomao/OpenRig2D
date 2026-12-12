"""Clean-Room 2.5D/3D Procedural Rigging Math for OpenRig2D (100% Pure NumPy).

Includes:
  - VolumetricSkull3D: Shared 3D perspective head-dome + calibrated local parallax for face,
    eyes, brows, nose, mouth, ears (with eye-ear pitch inversion & C^inf far tuck), and 5-shell hair.
  - Lattice Jacobian non-inversion guard (`lattice_min_area_ratio`).
  - Commercial 3-phase asymmetric blink envelope (`asymmetric_blink_keyframes`).
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


def smoothstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(x):
    t = np.clip(x, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def affine_pts(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    arr = np.asarray(pts, dtype=np.float64)
    return (np.c_[arr, np.ones(len(arr))] @ M.T)[:, :2]


def lattice_min_area_ratio(base_pts: np.ndarray, new_pts: np.ndarray, cols: int, rows: int) -> Tuple[float, int]:
    """Check all 4 triangles per quad in a (cols x rows) warp lattice for Jacobian inversion."""
    tris = []
    stride = cols + 1
    for r in range(rows):
        for c in range(cols):
            i00 = r * stride + c
            i10 = i00 + 1
            i01 = i00 + stride
            i11 = i01 + 1
            tris.extend(((i00, i10, i11), (i00, i11, i01), (i00, i10, i01), (i10, i11, i01)))
    idx = np.asarray(tris, dtype=np.int32)

    def _areas(p: np.ndarray) -> np.ndarray:
        a, b, c = p[idx[:, 0]], p[idx[:, 1]], p[idx[:, 2]]
        return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))

    a0 = _areas(base_pts)
    a1 = _areas(new_pts)
    valid = np.abs(a0) > 1e-6
    ratios = a1[valid] / a0[valid]
    return float(np.min(ratios)) if len(ratios) else 1.0, int(np.sum(ratios <= 0.0))


def asymmetric_blink_keyframes(t_start: float, duration: float = 0.254, lag: float = 0.0) -> List[Tuple[float, float]]:
    """3-phase asymmetric commercial blink envelope (66ms snap close -> 48ms hold -> 140ms soft open)."""
    t0 = t_start + lag
    t_close = t0 + duration * 0.26
    t_hold = t_close + duration * 0.19
    t_open = t0 + duration
    return [
        (round(t0, 4), 1.0),
        (round(t_close, 4), 0.0),
        (round(t_hold, 4), 0.0),
        (round(t_open, 4), 1.0),
    ]


class VolumetricSkull3D:
    """Shared 3D Perspective Head-Dome + Local Parallax Architecture (pure analytical NumPy)."""

    def __init__(self, cfg: Dict | None = None):
        sk = (cfg or {}).get("skull", {})
        self.u0 = float(sk.get("u0", 633.0))
        self.v0 = float(sk.get("v0", 265.0))
        self.v_center = float(sk.get("v_center", 278.0))
        self.v_pivot = float(sk.get("v_pivot", 305.0))
        self.dome_yaw_far = float(sk.get("dome_yaw_far_compress", -0.105))
        self.dome_yaw_near = float(sk.get("dome_yaw_near_open", 0.025))
        self.dome_yaw_shift = float(sk.get("dome_yaw_shift_px", 4.5))
        self.dome_diag_cross = float(sk.get("dome_diagonal_cross", 0.040))
        self.orbit_left = tuple(float(v) for v in sk.get("orbit_left", (587.7, 291.2)))
        self.orbit_right = tuple(float(v) for v in sk.get("orbit_right", (673.4, 290.0)))
        self.scale = float(sk.get("head_scale", 1.0))

    def project_head_dome(self, pts: np.ndarray, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ax, ay = float(x) / 30.0, float(y) / 30.0
        un = (u - self.u0) / (165.0 * s)
        vn = (v - self.v0) / (155.0 * s)
        dx = np.zeros_like(u)
        dy = np.zeros_like(v)

        if abs(ax) > 1e-6:
            side_w = np.tanh(1.55 * ax * un)
            dx += (
                self.dome_yaw_far * (u - self.u0) * np.maximum(0.0, side_w) * abs(ax)
                + self.dome_yaw_near * (u - self.u0) * np.maximum(0.0, -side_w) * abs(ax)
                + (self.dome_yaw_shift * s) * ax
            )
            dy += -0.032 * (v - self.v0) * side_w * abs(ax) + (2.4 * s) * ax * un * smoothstep(((self.v0 + 15.0 * s) - v) / (140.0 * s))

        if ay > 1e-6:
            dx += (u - self.u0) * (0.032 * vn * ay)
            w_crown = smoothstep(((self.v0 - 17.0 * s) - v) / (138.0 * s))
            w_bow = np.exp(-((un / 0.78) ** 2)) * smoothstep((v - (self.v0 - 117.0 * s)) / (118.0 * s))
            w_lower = smoothstep((v - (self.v0 - 10.0 * s)) / (120.0 * s))
            dy += (8.0 * s) * ay * w_crown - (6.0 * s) * ay * w_bow - (2.0 * s) * ay * w_lower
        elif ay < -1e-6:
            ad = -ay
            dx += (u - self.u0) * (-0.022 * vn * ad)
            w_crown = smoothstep(((self.v0 - 23.0 * s) - v) / (128.0 * s))
            w_bow = np.exp(-((un / 0.78) ** 2)) * smoothstep((v - (self.v0 - 117.0 * s)) / (118.0 * s))
            w_lower = smoothstep((v - (self.v0 - 10.0 * s)) / (120.0 * s))
            dy += (1.8 * s) * ad * w_crown + (5.0 * s) * ad * w_bow - (1.6 * s) * ad * w_lower

        if abs(ax) > 1e-6 and abs(ay) > 1e-6:
            xy = ax * ay
            dx += +self.dome_diag_cross * (v - self.v0) * xy
            dy += -self.dome_diag_cross * (u - self.u0) * xy

        return np.c_[u + dx, v + dy]

    def project_faceskin(self, pts: np.ndarray, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ax, ay = float(x) / 30.0, float(y) / 30.0
        dx = np.zeros_like(u)
        dy = np.zeros_like(v)

        if abs(ax) > 1e-6:
            sgn = 1.0 if ax > 0.0 else -1.0
            t_yaw = abs(ax)
            diag_damp = 1.0 - 0.18 * abs(ay)
            dx += (14.0 * s) * ax * np.exp(-0.5 * (((u - self.u0) / (96.0 * s)) ** 2))
            temple_m = smoothstep((sgn * (u - self.u0) - 56.0 * s) / (40.0 * s)) * smoothstep(((self.v0 + 3.0 * s) - v) / (44.0 * s))
            dx -= sgn * ((4.0 * s) * t_yaw * diag_damp * temple_m)
            far_jaw_m = smoothstep((sgn * (u - self.u0) - 42.0 * s) / (42.0 * s)) * smoothstep((v - (self.v0 + 20.0 * s)) / (48.0 * s))
            dx -= sgn * ((7.5 * s) * t_yaw * diag_damp * far_jaw_m)

        if ay > 1e-6:
            w_chin = smoothstep((v - (self.v0 + 60.0 * s)) / (56.0 * s))
            w_fore = 1.0 - smoothstep((v - (self.v0 - 55.0 * s)) / (65.0 * s))
            dy += ((-7.6 * s) * (1.0 - 0.50 * w_fore) - (3.8 * s) * w_chin) * ay
            dx += (u - self.u0) * (0.022 * w_chin * ay)
        elif ay < -1e-6:
            ad = -ay
            w_chin = smoothstep((v - (self.v0 + 60.0 * s)) / (56.0 * s))
            w_fore = 1.0 - smoothstep((v - (self.v0 - 55.0 * s)) / (65.0 * s))
            w_jowl = np.exp(-0.5 * (((v - (self.v0 + 73.0 * s)) / (22.0 * s)) ** 2))
            dy += ((+6.6 * s) * (1.0 - 0.55 * w_fore) - (1.8 * s) * w_chin) * ad
            dx += (u - self.u0) * ((-0.005 * w_chin + 0.014 * w_jowl) * ad)

        if abs(ax) > 1e-6 and abs(ay) > 1e-6:
            sgn = 1.0 if ax > 0.0 else -1.0
            t_xy = abs(ax * ay)
            far_m = smoothstep((sgn * (u - self.u0) - 24.0 * s) / (48.0 * s))
            low_m = smoothstep((v - (self.v0 + 30.0 * s)) / (55.0 * s))
            if ay > 0.0:
                dy -= (3.2 * s) * t_xy * far_m * low_m
                dx -= sgn * ((2.6 * s) * t_xy * far_m * low_m)
            else:
                up_m = smoothstep(((self.v0 + 10.0 * s) - v) / (55.0 * s))
                dx -= sgn * ((2.2 * s) * t_xy * far_m * up_m)

        return np.c_[u + dx, v + dy]

    def interocular_roll(self, x: float, y: float) -> float:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return 0.0
        p0 = np.array([self.orbit_left, self.orbit_right], dtype=np.float64)
        p1 = self.project_faceskin(p0, x, y)
        a0 = math.atan2(p0[1, 1] - p0[0, 1], p0[1, 0] - p0[0, 0])
        a1 = math.atan2(p1[1, 1] - p1[0, 1], p1[1, 0] - p1[0, 0])
        return a1 - a0

    def project_orbit(self, pts: np.ndarray, uc: float, vc: float, side: float, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        c1 = self.project_faceskin(np.array([[uc, vc]], dtype=np.float64), x, y)[0]
        ay = float(y) / 30.0
        turn = (side * float(x)) / 30.0
        sx = (1.0 - 0.20 * (turn ** 1.05)) if turn >= 0.0 else (1.0 + 0.03 * (-turn))
        sy = 1.0 - 0.055 * abs(ay)
        db = self.interocular_roll(x, y)
        cb, sb = math.cos(db), math.sin(db)
        rel = pts - np.array([[uc, vc]], dtype=np.float64)
        rx, ry = rel[:, 0] * sx, rel[:, 1] * sy
        if abs(ay) > 1e-6:
            xn = np.clip(rel[:, 0] / (26.0 * s), -1.2, 1.2)
            arch = 1.0 - 0.72 * (xn * xn)
            ry = ry - ((1.6 * s) * ay * arch) + ((0.6 * s) * ay * side * xn)
        return np.c_[c1[0] + rx * cb - ry * sb, c1[1] + rx * sb + ry * cb]

    def project_brow(self, pts: np.ndarray, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        ax, ay = float(x) / 30.0, float(y) / 30.0
        out = self.project_faceskin(pts, x, y)
        out[:, 0] += (2.0 * s) * ax
        out[:, 1] += ((-2.4 * s) * ay if ay > 0.0 else (-1.6 * s) * ay)
        return out

    def project_nose(self, pts: np.ndarray, uc: float, vc: float, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        ax, ay = float(x) / 30.0, float(y) / 30.0
        c1 = self.project_faceskin(np.array([[uc, vc]], dtype=np.float64), x, y)[0]
        c1[0] += (3.8 * s) * ax
        c1[1] -= (2.0 * s) * ay
        db = self.interocular_roll(x, y)
        cb, sb = math.cos(db), math.sin(db)
        rel = pts - np.array([[uc, vc]], dtype=np.float64)
        return np.c_[c1[0] + rel[:, 0] * cb - rel[:, 1] * sb, c1[1] + rel[:, 0] * sb + rel[:, 1] * cb]

    def project_mouth(self, pts: np.ndarray, uc: float, vc: float, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        ax, ay = float(x) / 30.0, float(y) / 30.0
        c1 = self.project_faceskin(np.array([[uc, vc]], dtype=np.float64), x, y)[0]
        c1[0] += (1.6 * s) * ax
        c1[1] -= ((2.0 * s) * ay if ay > 0.0 else (1.2 * s) * ay)
        sx = 1.0 - 0.12 * abs(ax)
        sy = 1.0 - 0.05 * abs(ay)
        db = self.interocular_roll(x, y)
        cb, sb = math.cos(db), math.sin(db)
        rel = pts - np.array([[uc, vc]], dtype=np.float64)
        rx, ry = rel[:, 0] * sx, rel[:, 1] * sy
        return np.c_[c1[0] + rx * cb - ry * sb, c1[1] + rx * sb + ry * cb]

    def project_ear(self, pts: np.ndarray, side: float, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ay = float(y) / 30.0
        turn = (side * float(x)) / 30.0
        u_root = self.u0 + side * (62.0 * s)
        p_face_root = self.project_faceskin(np.array([[u_root, self.v0 + 35.0 * s]], dtype=np.float64), x, y)[0]
        g0 = 0.5 * math.sqrt(0.18)
        g1 = 0.5 * (1.0 + math.sqrt(1.18))
        gn = (0.5 * (math.sqrt(turn * turn + 0.18) + turn) - g0) / (g1 - g0)
        sx = 1.0 - 0.26 * gn
        h_tuck = turn * (0.5 + 0.5 * math.tanh(2.0 * (turn - 0.12)))
        dx_tuck = -side * ((16.5 * s) * h_tuck) - side * ((2.0 * s) * max(0.0, ay))
        dy_pitch = ((+3.6 * s) * ay) if ay >= 0.0 else ((+4.5 * s) * ay)
        if turn < 0.0 and ay > 0.0:
            dy_pitch += (1.6 * s) * (-turn) * ay
        return np.c_[float(p_face_root[0]) + (u - u_root) * sx + dx_tuck, v + dy_pitch]

    def project_hair_crown(self, pts: np.ndarray, x: float, y: float) -> np.ndarray:
        return pts.copy()

    def project_hair_fringe(self, pts: np.ndarray, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ax, ay = float(x) / 30.0, float(y) / 30.0
        w_tip = smoothstep((v - (self.v0 - 83.0 * s)) / (86.0 * s))
        w_mid = np.exp(-0.5 * (((u - self.u0) / (108.0 * s)) ** 2))
        dx = (11.5 * s) * ax * w_tip * w_mid
        dy = ((-5.0 * s) * ay if ay >= 0.0 else (-4.2 * s) * ay) * w_tip * np.exp(-0.5 * (((u - self.u0) / (92.0 * s)) ** 2))
        return np.c_[u + dx, v + dy]

    def project_hair_shadow(self, pts: np.ndarray, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        return 0.72 * self.project_faceskin(pts, x, y) + 0.28 * self.project_hair_fringe(pts, x, y)

    def project_hair_inner_side(self, pts: np.ndarray, x: float, y: float, side: float = 0.0) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ax, ay = float(x) / 30.0, float(y) / 30.0
        w_tip = smoothstep((v - (self.v0 - 79.0 * s)) / (88.0 * s))
        turn_rec = max(0.0, side * ax) if abs(side) > 0.5 else 0.0
        return np.c_[u + ((8.0 * s) * ax + side * (4.2 * s) * turn_rec) * w_tip, v + ((-1.8 * s) * ay) * w_tip]

    def project_hair_side_bob(self, pts: np.ndarray, x: float, y: float, side: float = 0.0, layer_tier: float = 0.0) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ax, ay = float(x) / 30.0, float(y) / 30.0
        w_bob = smoothstep((v - (self.v0 - 73.0 * s)) / (115.0 * s))
        turn = (side * ax) if abs(side) > 0.5 else 0.0
        dx = ((2.2 * s) * float(layer_tier) * ax) * w_bob
        if abs(side) > 0.5:
            if turn > 0.0 and layer_tier > 0.5:
                dx += side * ((2.6 * s) * turn) * w_bob
            elif turn <= 0.0 and layer_tier <= 0.0:
                dx += side * ((3.0 * s) * (-turn)) * w_bob
        drop_scale = (6.2 - 1.6 * float(layer_tier)) * s
        if ay > 0.0:
            dy = +(drop_scale * ay) * w_bob
            if abs(side) > 0.5:
                dx += side * ((2.4 * s) * ay) * w_bob
        else:
            dy = +((drop_scale - 0.8 * s) * ay) * w_bob
            if abs(side) > 0.5:
                dx -= side * ((1.8 * s) * (-ay)) * w_bob
        return np.c_[u + dx, v + dy]

    def project_mid_backhair(self, pts: np.ndarray, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ax, ay = float(x) / 30.0, float(y) / 30.0
        w_bk = smoothstep((v - (self.v0 - 60.0 * s)) / (110.0 * s))
        return np.c_[u - (7.5 * s) * ax * w_bk, v + ((10.5 * s) * ay if ay >= 0.0 else (10.0 * s) * ay) * w_bk]

    def project_backhair(self, pts: np.ndarray, x: float, y: float) -> np.ndarray:
        if abs(x) < 1e-6 and abs(y) < 1e-6:
            return pts.copy()
        s = self.scale
        u, v = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
        ax, ay = float(x) / 30.0, float(y) / 30.0
        w_bk = smoothstep((v - (self.v0 - 60.0 * s)) / (110.0 * s))
        return np.c_[u - (11.0 * s) * ax * w_bk, v + ((14.5 * s) * ay if ay >= 0.0 else (13.5 * s) * ay) * w_bk]
