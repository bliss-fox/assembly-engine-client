"""Local Sidecar Control RPC & Binary Stream Server (Python 3.12 + OCCT 7.9 + Windows SHM).

Architecture:
- Control Channel (HTTP/JSON RPC on 127.0.0.1:<port>/rpc): tiny action transaction commands.
- Data Channel (Windows Shared Memory mmap): zero-copy `ASMK` binary mesh & ~5KB pose buffers
  read directly by Tauri v2 Rust native shell (`src-tauri/src/shm.rs`), PLUS raw binary HTTP
  endpoints (`/stream/meshes`, `/stream/poses`) serving the exact same `ASMK` buffer for browser dev mode.
- Crash Isolation: On restart, restores last committed STM checkpoint in <200ms automatically.
"""

from __future__ import annotations

import argparse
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


class EngineRPCDispatcher:
    """Thread-safe RPC command dispatcher wrapping AssemblyWorkspace."""

    def __init__(
        self,
        workspace: AssemblyWorkspace,
        *,
        demo_export_dir: Path | None = None,
    ) -> None:
        self.workspace = workspace
        self.demo_export_dir = demo_export_dir
        self._lock = threading.RLock()
        self.started_at = time.time()
        self.pid = os.getpid()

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
                    "revision": ws.document.revision,
                    "shm": ws.shm.metadata(),
                }
            if method == "get_state":
                return ws.get_state_snapshot()
            if method == "load_demo":
                export_dir = p.get("export_dir") or self.demo_export_dir
                return ws.load_demo_assembly(export_dir=export_dir)
            if method == "load_m2_gantry_demo":
                export_dir = p.get("export_dir") or self.demo_export_dir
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
                    out_path = str(Path(base_dir) / f"assembly_rev{ws.document.revision}.usda")
                return ws.export_openusd(out_path)
            if method == "export_verification_report":
                out_path = p.get("output_path")
                if not out_path:
                    base_dir = self.demo_export_dir or Path.cwd() / ".cache" / "exports"
                    out_path = str(Path(base_dir) / f"verification_bill_rev{ws.document.revision}.json")
                return ws.export_verification_report(out_path)
            if method == "import_step":
                tf = Transform3D.from_dict(p.get("transform")) if p.get("transform") else None
                return ws.import_step_part(
                    p["step_path"],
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
                    out_path = str(Path(base_dir) / f"assembly_rev{ws.document.revision}.step")
                return ws.export_step_ap242(out_path, instance_id=p.get("instance_id"))
            if method == "simulate_crash":
                # Schedules immediate abnormal exit so Tauri watchdog can demonstrate <0.2s auto-recovery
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
) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _cors_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self._cors_headers()
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_binary(self, data: bytes) -> None:
            self.send_response(HTTPStatus.OK)
            self._cors_headers()
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self) -> None:  # noqa: N802
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors_headers()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/health":
                self._send_json(HTTPStatus.OK, dispatcher.dispatch("health"))
                return
            if path == "/stream/meshes":
                self._send_binary(dispatcher.workspace.get_mesh_bundle_bytes())
                return
            if path == "/stream/poses":
                self._send_binary(dispatcher.workspace.get_pose_stream_bytes())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path != "/rpc":
                self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": f"Unknown path {path}"})
                return
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(body.decode("utf-8"))
                method = str(req.get("method") or "")
                params = req.get("params") or {}
                result = dispatcher.dispatch(method, params)
                self._send_json(HTTPStatus.OK, {"ok": True, "result": result})
            except Exception as exc:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "ok": False,
                        "error": str(exc),
                        "traceback": traceback.format_exc(limit=4),
                    },
                )

    return ThreadingHTTPServer((host, port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Assembly Engine Local Microkernel Sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18420)
    parser.add_argument("--checkpoint", default=".cache/stm_checkpoint.json")
    parser.add_argument("--demo-dir", default=".cache/demo_steps")
    parser.add_argument("--mesh-tag", default="Local\\AsmEngineMeshSHM_v1")
    parser.add_argument("--pose-tag", default="Local\\AsmEnginePoseSHM_v1")
    parser.add_argument("--no-autoload-demo", action="store_true")
    args = parser.parse_args(argv)

    checkpoint = Path(args.checkpoint).resolve()
    demo_dir = Path(args.demo_dir).resolve()
    ws = AssemblyWorkspace(
        checkpoint_path=checkpoint,
        mesh_tag=args.mesh_tag,
        pose_tag=args.pose_tag,
    )

    recovered = ws.recover_from_checkpoint()
    if not recovered and not args.no_autoload_demo:
        ws.load_demo_assembly(export_dir=demo_dir)

    dispatcher = EngineRPCDispatcher(ws, demo_export_dir=demo_dir)
    server = create_http_server(args.host, args.port, dispatcher)
    print(
        json.dumps(
            {
                "event": "kernel_ready",
                "host": args.host,
                "port": args.port,
                "pid": os.getpid(),
                "backend": ws.kernel.backend_name,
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
