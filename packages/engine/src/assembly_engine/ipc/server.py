"""Local Sidecar Control RPC & Binary Stream Server (Python 3.12 + OCCT 7.9 + Windows SHM).

Architecture & Security Hardening:
- Control Channel (HTTP/JSON RPC on 127.0.0.1:<port>/rpc): tiny action transaction commands.
- Data Channel (Windows Shared Memory mmap): Seqlock-framed `ASMK v1` binary mesh & ~5KB pose buffers
  read directly by Tauri v2 Rust native shell (`src-tauri/src/shm.rs`), PLUS raw binary HTTP
  endpoints (`/stream/meshes`, `/stream/poses`) serving the exact same `ASMK` buffer for dev mode.
- CSRF / Origin Defense: strict Origin allowlist (no wildcard `*`), optional per-session
  `X-Asmk-Token` constant-time authentication, bounded request body size, export extension & root
  validation, and opt-in `--allow-debug-crash` guard on `simulate_crash`.
"""

from __future__ import annotations

import argparse
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import traceback
from typing import Any

from ..domain.math3d import Transform3D
from ..domain.modifiers import StockBridgeOp
from ..l0.workspace import AssemblyWorkspace

DEFAULT_ALLOWED_ORIGINS: frozenset[str] = frozenset(
    {
        "http://127.0.0.1:1420",
        "http://localhost:1420",
        "http://tauri.localhost",
        "https://tauri.localhost",
        "tauri://localhost",
    }
)
MAX_RPC_BODY_BYTES = 4 * 1024 * 1024  # 4 MB hard ceiling


def _validate_export_path(
    raw_path: str | Path,
    allowed_suffixes: tuple[str, ...],
    allowed_root: Path | None = None,
) -> Path:
    resolved = Path(raw_path).resolve()
    if resolved.suffix.lower() not in allowed_suffixes:
        raise ValueError(
            f"Export path {resolved.name!r} must end with one of {allowed_suffixes}"
        )
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(
                f"Export path {resolved} escapes allowed export directory {root_resolved}"
            )
    return resolved


def _validate_export_dir(raw_dir: str | Path | None, allowed_root: Path | None) -> Path | None:
    if raw_dir is None:
        return None
    resolved = Path(raw_dir).resolve()
    if allowed_root is not None:
        root_resolved = allowed_root.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError(
                f"Export directory {resolved} escapes allowed export root {root_resolved}"
            )
    return resolved


class EngineRPCDispatcher:
    """Thread-safe RPC command dispatcher wrapping AssemblyWorkspace."""

    def __init__(
        self,
        workspace: AssemblyWorkspace,
        *,
        demo_export_dir: Path | None = None,
        allow_debug_crash: bool = False,
        allowed_export_root: Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.demo_export_dir = demo_export_dir
        self.allow_debug_crash = allow_debug_crash
        self.allowed_export_root = allowed_export_root
        self._lock = threading.RLock()
        self.started_at = time.time()
        self.pid = os.getpid()

    def get_mesh_bundle_bytes(self) -> bytes:
        with self._lock:
            return self.workspace.get_mesh_bundle_bytes()

    def get_pose_stream_bytes(self) -> bytes:
        with self._lock:
            return self.workspace.get_pose_stream_bytes()

    def dispatch(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        p = params or {}
        with self._lock:
            ws = self.workspace
            if method == "health":
                return {
                    "ok": True,
                    "pid": self.pid,
                    "uptime_s": round(time.time() - self.started_at, 2),
                    "backend": ws.kernel.backend_name,
                    "native_capabilities": ws.kernel.native_capabilities(),
                    "debug_crash_enabled": self.allow_debug_crash,
                    "revision": ws.document.revision,
                    "shm": ws.shm.metadata(),
                }
            if method == "get_state":
                return ws.get_state_snapshot()
            if method == "load_demo":
                raw_dir = p.get("export_dir")
                export_dir = (
                    _validate_export_dir(raw_dir, self.allowed_export_root)
                    if raw_dir is not None
                    else self.demo_export_dir
                )
                return ws.load_demo_assembly(export_dir=export_dir)
            if method == "load_m2_gantry_demo":
                raw_dir = p.get("export_dir")
                export_dir = (
                    _validate_export_dir(raw_dir, self.allowed_export_root)
                    if raw_dir is not None
                    else self.demo_export_dir
                )
                return ws.load_m2_gantry_demo(
                    include_obstacle=bool(p.get("include_obstacle", False)),
                    export_dir=export_dir,
                )
            if method == "toggle_instance_visibility":
                return ws.toggle_instance_visibility(p["instance_id"], bool(p["visible"]))
            if method == "add_kinematic_joint":
                return ws.add_kinematic_joint(p["joint"])
            if method == "add_coupling":
                return ws.add_coupling(p["coupling"])
            if method == "add_interference_whitelist":
                return ws.add_interference_whitelist(p["entry"])
            if method == "solve_kinematics":
                drives = (
                    {str(k): float(v) for k, v in p["drive_targets"].items()}
                    if p.get("drive_targets")
                    else None
                )
                return ws.solve_kinematics(
                    drive_targets=drives,
                    commit_stm=bool(p.get("commit_stm", False)),
                )
            if method == "drag_kinematics":
                tgt = p["target_translation_mm"]
                return ws.drag_kinematics(
                    instance_id=p["instance_id"],
                    target_translation_mm=(float(tgt[0]), float(tgt[1]), float(tgt[2])),
                )
            if method == "sweep_kinematics":
                return ws.sweep_kinematics(
                    drive_joint_id=p.get("drive_joint_id"),
                    steps=int(p.get("steps", 21)),
                    range_min=float(p["range_min"]) if p.get("range_min") is not None else None,
                    range_max=float(p["range_max"]) if p.get("range_max") is not None else None,
                )
            if method == "apply_sweep_frame":
                return ws.apply_sweep_frame(int(p["step_index"]))
            if method == "verify_l3_static":
                return ws.verify_l3_static(
                    clearance_eps_mm=float(p.get("clearance_eps_mm", 0.25))
                )
            if method == "verify_l3_swept":
                return ws.verify_l3_swept(
                    drive_joint_id=p.get("drive_joint_id"),
                    steps=int(p.get("steps", 21)),
                    clearance_eps_mm=float(p.get("clearance_eps_mm", 0.25)),
                )
            if method == "verify_l3_corridor":
                ax = p.get("axis_world") or [0.0, 0.0, 1.0]
                return ws.verify_l3_corridor(
                    instance_id=p["instance_id"],
                    axis_world=(float(ax[0]), float(ax[1]), float(ax[2])),
                    retreat_distance_mm=float(p.get("retreat_distance_mm", 80.0)),
                    steps=int(p.get("steps", 24)),
                )
            if method == "list_motor_presets":
                return {"motor_presets": ws.list_motor_presets()}
            if method == "run_l4a_simulation":
                return ws.run_l4a_simulation(p.get("config"))
            if method == "apply_dynamics_frame":
                return ws.apply_dynamics_frame(int(p["frame_index"]))
            if method == "get_compute_capabilities":
                return ws.get_compute_capabilities()
            if method == "configure_remote_offload":
                return ws.configure_remote_offload(
                    remote_url=p.get("remote_url"),
                    enabled=bool(p.get("enabled", False)),
                    auth_token=p.get("auth_token"),
                )
            if method == "run_l4b_insertion":
                return ws.run_l4b_insertion(
                    config_dict=p.get("config"),
                    definition_id=p.get("definition_id"),
                    port_uuid=p.get("port_uuid"),
                    inject_l4a_deflection=bool(p.get("inject_l4a_deflection", False)),
                )
            if method == "run_l4b_monte_carlo":
                return ws.run_l4b_monte_carlo(
                    config_dict=p.get("config"),
                    num_trials=int(p.get("num_trials", 512)),
                    sigma_hole_um=float(p.get("sigma_hole_um", 6.0)),
                    sigma_peg_um=float(p.get("sigma_peg_um", 4.0)),
                    sigma_offset_mm=float(p.get("sigma_offset_mm", 0.25)),
                    sigma_tilt_mrad=float(p.get("sigma_tilt_mrad", 1.5)),
                    sigma_mu=float(p.get("sigma_mu", 0.03)),
                    seed=int(p.get("seed", 42)),
                    inject_l4a_deflection=bool(p.get("inject_l4a_deflection", False)),
                )
            if method == "export_openusd":
                out_path = p.get("output_path")
                if not out_path:
                    base_dir = self.demo_export_dir or Path.cwd() / ".cache" / "exports"
                    out_path = Path(base_dir) / f"assembly_rev{ws.document.revision}.usda"
                validated = _validate_export_path(
                    out_path, (".usda", ".usdc", ".usd"), self.allowed_export_root
                )
                return ws.export_openusd(validated)
            if method == "export_verification_report":
                out_path = p.get("output_path")
                if not out_path:
                    base_dir = self.demo_export_dir or Path.cwd() / ".cache" / "exports"
                    out_path = Path(base_dir) / f"verification_bill_rev{ws.document.revision}.json"
                validated = _validate_export_path(out_path, (".json",), self.allowed_export_root)
                return ws.export_verification_report(validated)
            if method == "import_step":
                step_path = Path(p["step_path"]).resolve()
                if step_path.suffix.lower() not in (".step", ".stp"):
                    raise ValueError(f"Only .step/.stp files may be imported, got {step_path.name!r}")
                tf = Transform3D.from_dict(p.get("transform")) if p.get("transform") else None
                return ws.import_step_part(
                    step_path,
                    name=p.get("name"),
                    transform=tf,
                    fixed=bool(p.get("fixed", False)),
                    color_hex=p.get("color_hex"),
                )
            if method == "hot_reload":
                return ws.hot_reload_step(
                    definition_id=p.get("definition_id"),
                    force=bool(p.get("force", False)),
                )
            if method == "move_instance":
                return ws.move_instance(
                    p["instance_id"],
                    Transform3D.from_dict(p["transform"]),
                )
            if method == "preview_snap":
                return {
                    "candidates": ws.preview_snap_targets(
                        p["child_instance_id"],
                        p["child_port_uuid"],
                        flipped=bool(p.get("flipped", False)),
                        step_rotation_deg=float(p.get("step_rotation_deg", 0.0)),
                    )
                }
            if method == "snap_mate":
                return ws.snap_mate(
                    parent_instance_id=p["parent_instance_id"],
                    parent_port_uuid=p["parent_port_uuid"],
                    child_instance_id=p["child_instance_id"],
                    child_port_uuid=p["child_port_uuid"],
                    flipped=bool(p.get("flipped", False)),
                    step_rotation_deg=float(p.get("step_rotation_deg", 0.0)),
                    axial_offset_mm=float(p.get("axial_offset_mm", 0.0)),
                )
            if method == "adjust_mate":
                return ws.adjust_mate(
                    p["mate_id"],
                    flip_toggle=bool(p.get("flip_toggle", False)),
                    delta_rotation_deg=float(p.get("delta_rotation_deg", 0.0)),
                    axial_offset_mm=(
                        float(p["axial_offset_mm"]) if p.get("axial_offset_mm") is not None else None
                    ),
                )
            if method == "create_port_from_face":
                return ws.create_port_from_face(
                    p["definition_id"],
                    int(p["face_id"]),
                    name=p.get("name"),
                    interface_type=str(p.get("interface_type") or "clamp-plane"),
                )
            if method == "update_port_stiffness":
                return ws.update_port_stiffness(
                    p["definition_id"],
                    p["port_uuid"],
                    k_diag=[float(v) for v in p["k_diag"]],
                    c_diag=[float(v) for v in p["c_diag"]] if p.get("c_diag") is not None else None,
                )
            if method == "add_modifier":
                return ws.add_modifier(
                    p["definition_id"],
                    p["modifier"],
                    target_instance_id=p.get("target_instance_id"),
                )
            if method == "project_holes_and_fasteners":
                return ws.project_holes_and_fasteners(
                    source_instance_id=p["source_instance_id"],
                    source_port_uuid=p["source_port_uuid"],
                    target_instance_id=p["target_instance_id"],
                    target_port_uuid=p.get("target_port_uuid"),
                    hole_kind=str(p.get("hole_kind") or "tapped"),
                    depth_mm=float(p["depth_mm"]) if p.get("depth_mm") is not None else None,
                    auto_fasteners=bool(p.get("auto_fasteners", True)),
                    include_washers=bool(p.get("include_washers", True)),
                    flange_thickness_mm=float(p.get("flange_thickness_mm", 10.0)),
                )
            if method == "create_stock_bridge":
                op = StockBridgeOp(
                    stock_kind=str(p.get("stock_kind") or "plate"),
                    port_a_instance_id=p.get("port_a_instance_id"),
                    port_a_uuid=p.get("port_a_uuid"),
                    port_b_instance_id=p.get("port_b_instance_id"),
                    port_b_uuid=p.get("port_b_uuid"),
                    width_mm=float(p.get("width_mm", 80.0)),
                    depth_mm=float(p.get("depth_mm", 80.0)),
                    thickness_mm=float(p.get("thickness_mm", 12.0)),
                    outer_diameter_mm=float(p.get("outer_diameter_mm", 40.0)),
                    inner_diameter_mm=float(p.get("inner_diameter_mm", 16.0)),
                )
                return ws.create_stock_bridge(op)
            if method == "toggle_modifier":
                return ws.toggle_modifier(p["definition_id"], p["op_id"], bool(p["enabled"]))
            if method == "remove_modifier":
                return ws.remove_modifier(p["definition_id"], p["op_id"])
            if method == "undo":
                return ws.undo()
            if method == "redo":
                return ws.redo()
            if method == "export_step_ap242":
                out_path = p.get("output_path")
                if not out_path:
                    base_dir = self.demo_export_dir or Path.cwd() / ".cache" / "exports"
                    out_path = Path(base_dir) / f"assembly_rev{ws.document.revision}.step"
                validated = _validate_export_path(
                    out_path, (".step", ".stp"), self.allowed_export_root
                )
                return ws.export_step_ap242(validated, instance_id=p.get("instance_id"))
            if method == "simulate_crash":
                if not self.allow_debug_crash:
                    raise PermissionError(
                        "simulate_crash is disabled unless server is started with --allow-debug-crash"
                    )

                def _die() -> None:
                    time.sleep(0.05)
                    os._exit(42)

                threading.Thread(target=_die, daemon=True).start()
                return {"scheduled": True, "pid": self.pid}
            raise ValueError(f"Unknown RPC method: {method!r}")


def create_http_server(
    host: str,
    port: int,
    dispatcher: EngineRPCDispatcher,
    *,
    auth_token: str | None = None,
    allowed_origins: frozenset[str] | set[str] | None = None,
) -> ThreadingHTTPServer:
    origins = frozenset(allowed_origins) if allowed_origins is not None else DEFAULT_ALLOWED_ORIGINS

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _check_host(self) -> bool:
            """Defend against DNS rebinding even when auth_token is omitted in local dev scripts."""
            host_hdr = (self.headers.get("Host") or "").strip().lower()
            if not host_hdr:
                return True
            if host_hdr.startswith("[::1]"):
                return True
            hostname = host_hdr.split(":", 1)[0]
            return hostname in ("127.0.0.1", "localhost")

        def _check_origin(self) -> tuple[bool, str | None]:
            origin = self.headers.get("Origin")
            if not origin:
                return True, None
            if origin in origins:
                return True, origin
            return False, None

        def _check_auth(self) -> bool:
            if not auth_token:
                return True
            supplied = self.headers.get("X-Asmk-Token") or ""
            return hmac.compare_digest(supplied, auth_token)

        def _cors_headers(self, matched_origin: str | None) -> None:
            if matched_origin:
                self.send_header("Access-Control-Allow-Origin", matched_origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Asmk-Token")

        def _send_json(self, code: int, payload: dict[str, Any], origin: str | None = None) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors_headers(origin)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_binary(self, data: bytes, origin: str | None = None) -> None:
            self.send_response(HTTPStatus.OK)
            self._cors_headers(origin)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:  # noqa: N802
            if not self._check_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Host not allowed"})
                return
            ok_origin, matched = self._check_origin()
            if not ok_origin:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Origin not allowed"})
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors_headers(matched)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Host not allowed"})
                return
            ok_origin, matched = self._check_origin()
            if not ok_origin:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Origin not allowed"})
                return
            if not self._check_auth():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Invalid X-Asmk-Token"}, matched)
                return

            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, dispatcher.dispatch("health"), matched)
                return
            if path == "/stream/meshes":
                self._send_binary(dispatcher.get_mesh_bundle_bytes(), matched)
                return
            if path == "/stream/poses":
                self._send_binary(dispatcher.get_pose_stream_bytes(), matched)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"}, matched)

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_host():
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Host not allowed"})
                return
            ok_origin, matched = self._check_origin()
            if not ok_origin:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": "Origin not allowed"})
                return
            if not self._check_auth():
                self._send_json(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "Invalid X-Asmk-Token"}, matched)
                return

            path = self.path.split("?", 1)[0]
            if path != "/rpc":
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"}, matched)
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "Invalid Content-Length"}, matched)
                return
            if length < 0 or length > MAX_RPC_BODY_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"ok": False, "error": f"Request body exceeds limit ({MAX_RPC_BODY_BYTES} bytes)"},
                    matched,
                )
                return
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
                method = str(req.get("method") or "")
                params = req.get("params") or {}
                result = dispatcher.dispatch(method, params)
                self._send_json(HTTPStatus.OK, {"ok": True, "result": result}, matched)
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"ok": False, "error": str(exc)}, matched)
            except Exception as exc:
                err_payload: dict[str, Any] = {"ok": False, "error": str(exc)}
                if dispatcher.allow_debug_crash:
                    err_payload["traceback"] = traceback.format_exc(limit=4)
                self._send_json(HTTPStatus.BAD_REQUEST, err_payload, matched)

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assembly Engine Local Microkernel Sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18420)
    parser.add_argument("--checkpoint", default=".cache/stm_checkpoint.json")
    parser.add_argument("--demo-dir", default=".cache/demo_steps")
    parser.add_argument("--mesh-tag", default="Local\\AsmEngineMeshSHM_v1")
    parser.add_argument("--pose-tag", default="Local\\AsmEnginePoseSHM_v1")
    parser.add_argument("--auth-token", default=os.environ.get("ASM_ENGINE_AUTH_TOKEN"))
    parser.add_argument(
        "--allow-debug-crash",
        action="store_true",
        default=os.environ.get("ASM_ENGINE_ALLOW_DEBUG_CRASH", "").lower() in ("1", "true", "yes"),
    )
    parser.add_argument("--export-root", default=os.environ.get("ASM_ENGINE_EXPORT_ROOT"))
    parser.add_argument("--no-autoload-demo", action="store_true")
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint).resolve()
    demo_dir = Path(args.demo_dir).resolve()
    export_root = Path(args.export_root).resolve() if args.export_root else None
    ws = AssemblyWorkspace(
        checkpoint_path=checkpoint,
        mesh_tag=args.mesh_tag,
        pose_tag=args.pose_tag,
    )

    recovered = ws.recover_from_checkpoint()
    if not recovered and not args.no_autoload_demo:
        ws.load_demo_assembly(export_dir=demo_dir)

    dispatcher = EngineRPCDispatcher(
        ws,
        demo_export_dir=demo_dir,
        allow_debug_crash=bool(args.allow_debug_crash),
        allowed_export_root=export_root,
    )
    server = create_http_server(
        args.host,
        args.port,
        dispatcher,
        auth_token=args.auth_token or None,
    )
    print(
        json.dumps(
            {
                "event": "kernel_ready",
                "host": args.host,
                "port": args.port,
                "pid": os.getpid(),
                "backend": ws.kernel.backend_name,
                "auth_enabled": bool(args.auth_token),
                "recovered_checkpoint": recovered,
                "shm": ws.shm.metadata(),
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        ws.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
