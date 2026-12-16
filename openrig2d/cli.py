"""Unified Cross-Platform CLI for OpenRig2D (Windows / macOS / Linux).

Commands:
  openrig2d demo         --out builds/demo          Generate GPLv3 synthetic character, compile .op2d + .inx + QA sheet
  openrig2d build        --layers ... --out ...     Compile layered PNGs -> .op2d (supports --mode qa|expressions|textures|full)
  openrig2d export-inx   --model ... --out ...      Export compiled .op2d -> Inochi2D .inx / .inp binary
  openrig2d diagnose     --model ... --out ...      Render 2x4 visual QA contact sheet
  openrig2d render-video --model ... --out ...      Render 1080p 60fps showcase MP4 (+ optional README GIF)
  openrig2d serve        --model ... --port 8765    Launch local HTTP server for WebGL2 Player & OBS Browser Source
"""
from __future__ import annotations

import argparse
import functools
import http.server
import json
import socketserver
import sys
import webbrowser
from pathlib import Path

from .glb_faceless import strip_face_features_glb
from .inochi_exporter import export_inochi2d
from .rig_compiler import compile_puppet
from .runtime_eval import render_diagnostic_sheet, render_showcase_video
from .synthetic_sample import generate_synthetic_demo
from .transition_builder import export_transition_keyframes, import_transition_video, synthesize_preview_transition


def _serve_web_player(model_dir: Path | None, port: int, open_browser: bool, model3d_path: Path | None = None):
    repo_root = Path(__file__).resolve().parent.parent
    web_dir = repo_root / "web_player"
    model_dir_res = model_dir.resolve() if model_dir else None
    model3d_dir = model3d_path.resolve().parent if model3d_path else None
    model3d_name = model3d_path.name if model3d_path else None

    class DualRootHandler(http.server.SimpleHTTPRequestHandler):
        def translate_path(self, path: str) -> str:
            clean = path.split("?", 1)[0].split("#", 1)[0]
            if model_dir_res and clean.startswith("/model/"):
                rel = clean[len("/model/") :].lstrip("/")
                return str(model_dir_res / rel)
            if model3d_dir and clean.startswith("/model3d/"):
                rel = clean[len("/model3d/") :].lstrip("/")
                return str(model3d_dir / rel)
            rel = clean.lstrip("/") or "index.html"
            return str(web_dir / rel)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            super().end_headers()

    if model3d_name and not model_dir_res:
        url = f"http://127.0.0.1:{port}/euclid3d.html?glb=/model3d/{model3d_name}&mode=native3d"
        obs_url = f"{url}&obs=1"
        print(f"[OpenRig2D] Serving Native 3D Anime Studio (Blendshapes + Spring Physics) at: {url}")
        print(f"[OpenRig2D] OBS / LiveHime Transparent URL:                                  {obs_url}")
    elif model3d_name:
        meta_file = model3d_path.with_suffix(".meta.json")
        meta_q = f"&meta=/model3d/{meta_file.name}" if meta_file.is_file() else ""
        url = f"http://127.0.0.1:{port}/euclid3d.html?face=/model/puppet.json&glb=/model3d/{model3d_name}{meta_q}"
        obs_url = f"{url}&obs=1"
        print(f"[OpenRig2D] Serving Euclid-3D (3D Body + 2D Face Projection) at: {url}")
        print(f"[OpenRig2D] OBS / LiveHime Transparent URL:                      {obs_url}")
    else:
        url = f"http://127.0.0.1:{port}/?model=/model/puppet.json"
        obs_url = f"http://127.0.0.1:{port}/?model=/model/puppet.json&obs=1"
        print(f"[OpenRig2D] Serving WebGL2 Puppet Player at: {url}")
        print(f"[OpenRig2D] OBS / LiveHime Transparent URL:  {obs_url}")
    print("[OpenRig2D] Press Ctrl+C to stop.")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    class ReusableThreadedServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with ReusableThreadedServer(("127.0.0.1", port), DualRootHandler) as httpd:
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[OpenRig2D] Server stopped.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="openrig2d", description="OpenRig2D — 100% Open-Source 2D Auto-Rigging & Real-Time Puppet Engine.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Generate GPLv3 synthetic character and build .op2d + .inx + QA sheet.")
    p_demo.add_argument("--out", type=Path, default=Path("builds/demo"), help="Output directory")
    p_demo.add_argument("--atlas-size", type=int, default=2048)

    p_build = sub.add_parser("build", help="Compile layered character PNGs into .op2d puppet.")
    p_build.add_argument("--layers", type=Path, required=True, help="Directory containing layer PNGs + manifest.json")
    p_build.add_argument("--out", type=Path, required=True, help="Output .op2d directory")
    p_build.add_argument("--config", type=Path, default=None, help="Optional character_rig_config.json path")
    p_build.add_argument("--mode", choices=["qa", "expressions", "textures", "rig", "full"], default="full")
    p_build.add_argument("--atlas-size", type=int, default=4096)
    p_build.add_argument("--skip-qa", action="store_true", help="Skip pixel QA errors (not recommended)")
    p_build.add_argument("--face-only", action="store_true", help="Compile ONLY 2D facial features (eyes/brows/mouth/blush) for 3D Euclid projection")

    p_sf3d = sub.add_parser("strip-face-3d", help="Strip 3D eyes/brows/mouth from a GLB to create a faceless 3D body + calibration meta.")
    p_sf3d.add_argument("--glb", type=Path, required=True, help="Source rigged GLB character path")
    p_sf3d.add_argument("--out", type=Path, required=True, help="Output faceless GLB path")
    p_sf3d.add_argument("--meta", type=Path, default=None, help="Optional calibration meta.json output path")

    p_inx = sub.add_parser("export-inx", help="Export compiled .op2d puppet to Inochi2D .inx / .inp binary.")
    p_inx.add_argument("--model", type=Path, required=True, help="Compiled .op2d directory")
    p_inx.add_argument("--out", type=Path, required=True, help="Target .inx or .inp file path")
    p_inx.add_argument("--no-bake-params", action="store_true", help="Export meshes only without baked param grids")

    p_diag = sub.add_parser("diagnose", help="Render 2x4 fail-closed visual QA contact sheet.")
    p_diag.add_argument("--model", type=Path, required=True, help="Compiled .op2d directory")
    p_diag.add_argument("--out", type=Path, required=True, help="Output PNG path")
    p_diag.add_argument("--tile-size", type=int, default=512)

    p_vid = sub.add_parser("render-video", help="Render 1080p 60fps showcase MP4 (+ optional README GIF).")
    p_vid.add_argument("--model", type=Path, required=True, help="Compiled .op2d directory")
    p_vid.add_argument("--out", type=Path, required=True, help="Output MP4 path")
    p_vid.add_argument("--gif", type=Path, default=None, help="Optional README preview GIF path")
    p_vid.add_argument("--width", type=int, default=1920)
    p_vid.add_argument("--height", type=int, default=1080)
    p_vid.add_argument("--fps", type=int, default=60)

    p_srv = sub.add_parser("serve", help="Start local WebGL2 Player + MediaPipe Webcam + OBS Browser Source server.")
    p_srv.add_argument("--model", type=Path, default=None, help="Compiled .op2d directory (full 2D or --face-only; optional if --model3d is native 3D)")
    p_srv.add_argument("--model3d", type=Path, default=None, help="Optional 3D .glb for Euclid-3D (with --model) or Native 3D Anime mode (standalone)")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--no-open", action="store_true", help="Do not auto-open browser")

    p_ekf = sub.add_parser("export-keyframes", help="Export pixel-aligned Start/End PNGs for AI video transition tools (Veo/Flow/Pollo/Kling).")
    p_ekf.add_argument("--model", type=Path, required=True, help="Compiled .op2d directory")
    p_ekf.add_argument("--out", type=Path, required=True, help="Output folder for frame_start.png & frame_end.png")
    p_ekf.add_argument("--param", required=True, help="Target parameter ID (e.g. ParamArmPose or ParamOutfit)")
    p_ekf.add_argument("--from-val", type=float, default=0.0)
    p_ekf.add_argument("--to-val", type=float, default=1.0)
    p_ekf.add_argument("--bg", choices=["green", "white", "dark"], default="green")
    p_ekf.add_argument("--width", type=int, default=768)
    p_ekf.add_argument("--height", type=int, default=1228)

    p_itr = sub.add_parser("import-transition", help="Import an AI Start-End video into .op2d as a transparent WebP Sprite Sheet.")
    p_itr.add_argument("--model", type=Path, required=True, help="Compiled .op2d directory")
    p_itr.add_argument("--video", type=Path, required=True, help="Input MP4/MOV/WebM transition video")
    p_itr.add_argument("--name", required=True, help="Transition clip ID (e.g. ArmRaiseR)")
    p_itr.add_argument("--param", required=True, help="Target parameter ID")
    p_itr.add_argument("--from-val", type=float, default=0.0)
    p_itr.add_argument("--to-val", type=float, default=1.0)
    p_itr.add_argument("--bg", choices=["green", "white", "dark"], default="green")
    p_itr.add_argument("--max-frames", type=int, default=24)
    p_itr.add_argument("--duration", type=float, default=0.72)

    p_str = sub.add_parser("synth-transition", help="Synthesize an offline zero-API transparent WebP transition preview clip.")
    p_str.add_argument("--model", type=Path, required=True, help="Compiled .op2d directory")
    p_str.add_argument("--name", required=True, help="Transition clip ID")
    p_str.add_argument("--param", required=True, help="Target parameter ID")
    p_str.add_argument("--from-val", type=float, default=0.0)
    p_str.add_argument("--to-val", type=float, default=1.0)
    p_str.add_argument("--frames", type=int, default=18)
    p_str.add_argument("--duration", type=float, default=0.55)

    args = parser.parse_args(argv)

    if args.cmd == "demo":
        src_dir = args.out / "source"
        model_dir = args.out / "model"
        layers_dir, cfg_path = generate_synthetic_demo(src_dir)
        res = compile_puppet(layers_dir, model_dir, config_path=cfg_path, atlas_size=args.atlas_size)
        inx_res = export_inochi2d(model_dir, args.out / "demo_character.inx")
        diag = render_diagnostic_sheet(model_dir, args.out / "diagnostic_sheet.png", tile_size=384)
        print(json.dumps({"build": res, "inochi2d": inx_res, "diagnostic": str(diag)}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "build":
        res = compile_puppet(
            args.layers,
            args.out,
            config_path=args.config,
            mode=args.mode,
            atlas_size=args.atlas_size,
            skip_qa=args.skip_qa,
            face_only=args.face_only,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "strip-face-3d":
        meta = strip_face_features_glb(args.glb, args.out, meta_out=args.meta)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "export-inx":
        res = export_inochi2d(args.model, args.out, bake_params=not args.no_bake_params)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "diagnose":
        out = render_diagnostic_sheet(args.model, args.out, tile_size=args.tile_size)
        print(json.dumps({"diagnostic": str(out)}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "render-video":
        res = render_showcase_video(
            args.model,
            args.out,
            width=args.width,
            height=args.height,
            fps=args.fps,
            gif_out=args.gif,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "serve":
        if args.model is None and args.model3d is None:
            parser.error("serve requires --model and/or --model3d")
        _serve_web_player(args.model, args.port, open_browser=not args.no_open, model3d_path=args.model3d)
        return 0

    if args.cmd == "export-keyframes":
        res = export_transition_keyframes(
            args.model, args.out, param_id=args.param, from_val=args.from_val, to_val=args.to_val,
            width=args.width, height=args.height, bg_mode=args.bg,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "import-transition":
        res = import_transition_video(
            args.model, args.video, name=args.name, param_id=args.param,
            from_val=args.from_val, to_val=args.to_val, bg_mode=args.bg,
            max_frames=args.max_frames, duration=args.duration,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "synth-transition":
        res = synthesize_preview_transition(
            args.model, name=args.name, param_id=args.param,
            from_val=args.from_val, to_val=args.to_val, frames=args.frames, duration=args.duration,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
