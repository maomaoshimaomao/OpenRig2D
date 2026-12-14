"""Comprehensive Cross-Platform Regression & Hygiene Test Suite for OpenRig2D.

Covers:
  1. Synthetic 20-layer full pipeline compile (.op2d) -> runtime evaluation -> diagnostic sheet
  2. Inochi2D (.inx) binary container export + strict header/JSON/TEX_SECT/PNG verification
  3. P0-1 Strict Layer QA Gate (missing PNG, corrupt PNG, pixel_size mismatch, duplicate ID)
  4. P0-2 Zero-clobber atomic publish (failed build preserves existing output_dir untouched!)
  5. P0-3 Alpha-silhouette fingerprint fast-path (`textures` mode reuses mesh on pure RGB edit,
     auto-escalates to full rebuild on any alpha contour/silhouette change!)
  6. Anti-jitter physics guard (all chains have total input weight <= 100.0% & webcam-safe Idle!)
  7. Clean-Room Zero-Proprietary & Zero-PII Repo Hygiene Audit
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from openrig2d.inochi_exporter import export_inochi2d, read_inochi2d_header
from openrig2d.layer_qa import run_qa
from openrig2d.rig_compiler import compile_puppet
from openrig2d.runtime_eval import PuppetRenderer, PuppetRuntime, render_diagnostic_sheet
from openrig2d.synthetic_sample import generate_synthetic_demo
from openrig2d.transition_builder import export_transition_keyframes, import_transition_video, synthesize_preview_transition


def test_end_to_end_synthetic_and_inochi2d():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        layers_dir, cfg_path = generate_synthetic_demo(root / "src")
        model_dir = root / "model"

        res = compile_puppet(layers_dir, model_dir, config_path=cfg_path, atlas_size=1024)
        assert res["layers"] == 25, f"Expected 25 layers, got {res['layers']}"
        assert (model_dir / "puppet.json").is_file()
        assert (model_dir / "atlas_0.png").is_file()
        assert (model_dir / "base_fingerprint.json").is_file()
        assert (model_dir / "release_manifest.json").is_file()

        # Verify runtime evaluation & deformation response
        rt = PuppetRuntime(model_dir)
        rt.reset_params()
        m_rest = {m["id"]: m["positions"].copy() for m in rt.evaluate_meshes()}
        rt.set_param("ParamAngleX", 28.0)
        rt.set_param("ParamAngleY", 20.0)
        rt.step_physics(1.0 / 60.0)
        m_turn = {m["id"]: m["positions"].copy() for m in rt.evaluate_meshes()}
        disp = float(np.max(np.abs(m_turn["FaceSkin"] - m_rest["FaceSkin"])))
        assert disp > 5.0, f"FaceSkin did not deform under head turn (disp={disp})"

        # Verify GPU/Software rendering produces non-empty RGBA frame
        ren = PuppetRenderer(rt, 256, 256)
        frame = ren.render()
        ren.release()
        assert frame.shape == (256, 256, 4)
        assert int(np.std(frame[:, :, :3])) > 5, "Rendered frame looks blank!"

        # Verify diagnostic sheet generation
        diag = render_diagnostic_sheet(model_dir, root / "diag.png", tile_size=192)
        assert diag.is_file() and diag.stat().st_size > 1000

        # Verify Inochi2D .inx binary container structure & baked params
        inx_path = root / "demo.inx"
        inx_res = export_inochi2d(model_dir, inx_path)
        assert inx_res["parts"] == 25
        assert inx_res["params"] >= 8
        payload, tex_cnt = read_inochi2d_header(inx_path)
        assert tex_cnt == 1
        assert payload["nodes"]["type"] == "Node"
        assert len(payload["nodes"]["children"]) == 25
        assert any(p["name"] == "Head::Yaw-Pitch" and p["is_vec2"] for p in payload["param"])
        print("[PASS] test_end_to_end_synthetic_and_inochi2d")


def test_p0_1_strict_qa_gate():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        layers_dir, _ = generate_synthetic_demo(root / "src")
        assert run_qa(layers_dir)["passed"] is True

        # 1) Missing PNG
        missing = layers_dir / "FaceSkin.png"
        backup = missing.read_bytes()
        missing.unlink()
        rep = run_qa(layers_dir)
        assert not rep["passed"] and any("missing" in e["detail"].lower() for e in rep["errors"])

        # 2) Corrupt PNG
        missing.write_bytes(b"NOT_A_PNG_FILE")
        rep = run_qa(layers_dir)
        assert not rep["passed"] and any("corrupt" in e["detail"].lower() for e in rep["errors"])

        # 3) Size mismatch
        Image.new("RGBA", (12, 12), (255, 0, 0, 255)).save(missing)
        rep = run_qa(layers_dir)
        assert not rep["passed"] and any("size mismatch" in e["detail"].lower() for e in rep["errors"])

        # Restore + test duplicate layer id
        missing.write_bytes(backup)
        mpath = layers_dir / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["layers"].append(dict(mdata["layers"][0]))
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        rep = run_qa(layers_dir)
        assert not rep["passed"] and any("duplicate" in e["detail"].lower() for e in rep["errors"])
        print("[PASS] test_p0_1_strict_qa_gate")


def test_p0_2_atomic_zero_clobber_and_p0_3_alpha_fingerprint():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        layers_dir, cfg_path = generate_synthetic_demo(root / "src")
        model_dir = root / "model"

        compile_puppet(layers_dir, model_dir, config_path=cfg_path, atlas_size=1024)
        orig_puppet_bytes = (model_dir / "puppet.json").read_bytes()

        # P0-3a: Pure RGB tint change (same alpha silhouette) -> `textures` mode reuses mesh topology!
        face_p = layers_dir / "FaceSkin.png"
        arr = np.asarray(Image.open(face_p).convert("RGBA"), dtype=np.uint8).copy()
        arr[:, :, 0] = np.clip(arr[:, :, 0].astype(np.int32) - 10, 0, 255).astype(np.uint8)
        Image.fromarray(arr, "RGBA").save(face_p)

        res_tex = compile_puppet(layers_dir, model_dir, config_path=cfg_path, mode="textures", atlas_size=1024)
        assert res_tex.get("reused_mesh_topology") is True, f"Expected mesh reuse on RGB-only edit: {res_tex}"
        assert (model_dir / "puppet.json").read_bytes() == orig_puppet_bytes

        # P0-3b: Alpha silhouette change on FringeMiddle -> `textures` mode MUST auto-escalate to full rebuild!
        fringe_p = layers_dir / "FringeMiddle.png"
        farr = np.asarray(Image.open(fringe_p).convert("RGBA"), dtype=np.uint8).copy()
        farr[0:4, 0:4, :] = [78, 64, 96, 255]
        Image.fromarray(farr, "RGBA").save(fringe_p)
        res_esc = compile_puppet(layers_dir, model_dir, config_path=cfg_path, mode="textures", atlas_size=1024)
        assert res_esc["mode"] == "full_escalated_from_textures", f"Expected escalation, got {res_esc}"

        # P0-2: Failed build (corrupt PNG) must leave existing output_dir 100% untouched!
        good_puppet = (model_dir / "puppet.json").read_bytes()
        face_p.write_bytes(b"BROKEN")
        failed = False
        try:
            compile_puppet(layers_dir, model_dir, config_path=cfg_path, atlas_size=1024)
        except RuntimeError:
            failed = True
        assert failed, "Corrupt PNG should have failed QA"
        assert (model_dir / "puppet.json").read_bytes() == good_puppet
        assert not (model_dir / "_staging").exists()
        print("[PASS] test_p0_2_atomic_zero_clobber_and_p0_3_alpha_fingerprint")


def test_anti_jitter_physics_and_webcam_safe_idle():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        layers_dir, cfg_path = generate_synthetic_demo(root / "src")
        model_dir = root / "model"
        compile_puppet(layers_dir, model_dir, config_path=cfg_path, atlas_size=1024)
        data = json.loads((model_dir / "puppet.json").read_text(encoding="utf-8"))

        # Every physics chain must have normalized total input weight <= 100.01 and acceleration <= 1.60
        for ch in data["physics"]:
            total_w = sum(abs(float(i["weight"])) for i in ch["inputs"])
            assert total_w <= 100.05, f"Physics chain {ch['id']} weight sum {total_w} exceeds 100%!"
            for v in ch["vertices"]:
                assert float(v["acceleration"]) <= 1.61, f"Physics chain {ch['id']} acceleration too high!"

        # Idle_BreathBlink must NEVER drive ParamAngleX/Y/Z or ParamBodyAngle* (webcam-safe!)
        idle = data["motions"]["Idle_BreathBlink"]
        forbidden = {"ParamAngleX", "ParamAngleY", "ParamAngleZ", "ParamBodyAngleX", "ParamBodyAngleY", "ParamBodyAngleZ"}
        for curve in idle["curves"]:
            assert curve["param"] not in forbidden, f"Idle_BreathBlink fights webcam tracking on {curve['param']}"
        print("[PASS] test_anti_jitter_physics_and_webcam_safe_idle")


def test_clean_room_repo_hygiene():
    """Ensure ZERO proprietary runtime identifiers or personal host paths exist in tracked repo files."""
    banned_tokens = [
        "com." + "live2d",
        "UU" + "Serialize",
        "Live2D" + "CubismCore",
        "PSD2" + "Live",
        "." + "cmo3",
        "." + "moc3",
        "C:\\Users\\",
        "猫猫",
    ]
    scan_exts = {".py", ".js", ".html", ".css", ".json", ".toml", ".yml", ".yaml", ".md", ".txt"}
    skip_dirs = {".git", "builds", "outputs", "assets_private", "__pycache__", ".pytest_cache"}

    violations = []
    for p in REPO_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in skip_dirs for part in p.relative_to(REPO_ROOT).parts):
            continue
        if p.suffix.lower() not in scan_exts:
            continue
        if p.name == "test_openrig2d.py":
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for tok in banned_tokens:
            if tok.lower() in text.lower():
                violations.append(f"{p.relative_to(REPO_ROOT)} contains banned token '{tok}'")
    assert not violations, "Repo hygiene violations found:\n" + "\n".join(violations)
    print("[PASS] test_clean_room_repo_hygiene")


def test_skeletal_skinning_lbs():
    """Verify 2D Skeletal Linear Blend Skinning (LBS): weight normalization, smooth bone bend, and zero-NaN eval."""
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        layers_dir, cfg_path = generate_synthetic_demo(root / "src")
        model_dir = root / "model"
        compile_puppet(layers_dir, model_dir, config_path=cfg_path, atlas_size=1024)
        data = json.loads((model_dir / "puppet.json").read_text(encoding="utf-8"))

        skin_defs = [d for d in data["deformers"] if d["type"] == "skin"]
        assert len(skin_defs) >= 2, f"Expected SkinArm_L and SkinArm_R SkinDeformers, got {len(skin_defs)}"
        skinned_meshes = [m for m in data["meshes"] if "skin_weights" in m]
        assert len(skinned_meshes) >= 2, "Expected skinned arm meshes with per-vertex bone weights"
        for m in skinned_meshes:
            ws = np.asarray(m["skin_weights"], dtype=np.float32).reshape(-1, 2)
            sums = ws.sum(axis=1)
            assert np.allclose(sums, 1.0, atol=1e-3), f"Skin weights on {m['id']} do not sum to 1.0"

        rt = PuppetRuntime(model_dir)
        rt.reset_params()
        rest_arm = {m["id"]: m["positions"].copy() for m in rt.evaluate_meshes()}["Mesh_upperarm_screen_left"]
        rt.set_param("ParamArmL", 1.0)
        moved_arm = {m["id"]: m["positions"].copy() for m in rt.evaluate_meshes()}["Mesh_upperarm_screen_left"]
        disp = float(np.max(np.abs(moved_arm - rest_arm)))
        assert disp > 5.0 and np.all(np.isfinite(moved_arm)), f"Skinned arm failed to deform cleanly (disp={disp})"
        print("[PASS] test_skeletal_skinning_lbs")


def test_hybrid_transition_pipeline():
    """Verify Hybrid Start-End Transition Clips: keyframe export, chroma-key video import, and offline synth."""
    import cv2

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        layers_dir, cfg_path = generate_synthetic_demo(root / "src")
        model_dir = root / "model"
        compile_puppet(layers_dir, model_dir, config_path=cfg_path, atlas_size=1024)

        # 1. Export chroma-green Start & End keyframes
        kf_meta = export_transition_keyframes(
            model_dir, root / "kfs", param_id="ParamAngleZ", from_val=0.0, to_val=20.0, width=256, height=384, bg_mode="green"
        )
        assert Path(kf_meta["frame_start"]).is_file() and Path(kf_meta["frame_end"]).is_file()

        # 2. Build a synthetic 10-frame green-screen MP4 and import via chroma-key + despill -> WebP sprite sheet
        mp4 = root / "clip.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(mp4), fourcc, 15.0, (256, 384))
        img_a = np.asarray(Image.open(kf_meta["frame_start"]).convert("RGB"))
        img_b = np.asarray(Image.open(kf_meta["frame_end"]).convert("RGB"))
        for i in range(10):
            t = i / 9.0
            fr = np.clip(img_a * (1.0 - t) + img_b * t, 0, 255).astype(np.uint8)
            vw.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
        vw.release()

        imp = import_transition_video(
            model_dir, mp4, name="TiltDemo", param_id="ParamAngleZ", from_val=0.0, to_val=20.0, bg_mode="green", max_frames=10, max_frame_h=256
        )
        sheet_p = model_dir / imp["entry"]["atlas"]
        assert sheet_p.is_file() and sheet_p.stat().st_size > 1000
        # Verify alpha channel has both transparent background (0) and opaque character (255)!
        s_rgba = np.asarray(Image.open(sheet_p).convert("RGBA"))
        assert int((s_rgba[:, :, 3] == 0).sum()) > 1000 and int((s_rgba[:, :, 3] > 230).sum()) > 1000

        # 3. Verify offline zero-API preview transition synth
        syn = synthesize_preview_transition(model_dir, name="PosePreview", param_id="ParamArmPose", from_val=0.0, to_val=1.0, frames=8, frame_h=256)
        assert (model_dir / syn["entry"]["atlas"]).is_file()
        pdata = json.loads((model_dir / "puppet.json").read_text(encoding="utf-8"))
        assert "TiltDemo" in pdata["transitions"] and "PosePreview" in pdata["transitions"]
        print("[PASS] test_hybrid_transition_pipeline")


def main() -> int:
    test_end_to_end_synthetic_and_inochi2d()
    test_p0_1_strict_qa_gate()
    test_p0_2_atomic_zero_clobber_and_p0_3_alpha_fingerprint()
    test_anti_jitter_physics_and_webcam_safe_idle()
    test_skeletal_skinning_lbs()
    test_hybrid_transition_pipeline()
    test_clean_room_repo_hygiene()
    print("\nALL OPENRIG2D TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
