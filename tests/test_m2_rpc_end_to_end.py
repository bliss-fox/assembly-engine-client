"""M2 End-to-End RPC & Zero-Reupload Pose Stream Integration Test."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import urllib.request

from assembly_engine.ipc.server import EngineRPCDispatcher, create_http_server
from assembly_engine.ipc.shm_stream import decode_pose_stream
from assembly_engine.l0.workspace import AssemblyWorkspace


def _rpc(port: int, method: str, params: dict | None = None) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/rpc",
        data=json.dumps({"method": method, "params": params or {}}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    assert data["ok"] is True, data
    return data["result"]


def test_m2_gantry_live_rpc_zero_mesh_reupload_pose_streaming(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    dispatcher = EngineRPCDispatcher(ws, demo_export_dir=tmp_path / "demo")
    srv = create_http_server("127.0.0.1", 0, dispatcher)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        st = _rpc(port, "load_m2_gantry_demo", {"include_obstacle": False})
        mesh_rev_initial = st["shm"]["mesh_revision"]

        # 1. Solve L2 kinematics via RPC -> pose revision increments, mesh revision MUST NOT change!
        s1 = _rpc(port, "solve_kinematics", {"drive_targets": {"jnt-rail-L1": 40.0}})
        assert s1["solve"]["converged"] is True
        assert s1["solve"]["reduction"]["virtual_redundant_count"] == 15
        assert s1["solve"]["reduction"]["actual_dof"] == 1
        assert s1["shm"]["mesh_revision"] == mesh_rev_initial  # Zero mesh re-upload during motion!
        assert s1["shm"]["pose_payload_bytes"] < 5120

        # Read live <5KB ASMK pose stream and verify gantry X = 45 + 40 = 85mm
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/stream/poses", timeout=5) as resp:
            pose_bytes = resp.read()
        _, poses = decode_pose_stream(pose_bytes)
        assert abs(poses["inst-gantry-bridge"]["translation_mm"][0] - 85.0) < 0.05

        # 2. Drag mechanism via RPC -> zero mesh re-upload!
        d1 = _rpc(
            port,
            "drag_kinematics",
            {"instance_id": "inst-gantry-bridge", "target_translation_mm": [115.0, 25.0, 30.0]},
        )
        assert d1["drag"]["solve"]["converged"] is True
        assert abs(d1["drag"]["achieved_position_mm"][0] - 115.0) < 0.3
        assert d1["shm"]["mesh_revision"] == mesh_rev_initial

        # 3. Run L3 Static + Swept + Corridor via RPC
        l3_static = _rpc(port, "verify_l3_static")["static_report"]
        assert l3_static["passed"] is True
        assert l3_static["whitelisted_count"] == 4

        l3_corridor = _rpc(
            port,
            "verify_l3_corridor",
            {"instance_id": "inst-gantry-bridge", "axis_world": [0.0, 0.0, 1.0], "retreat_distance_mm": 60.0},
        )["corridor_report"]
        assert l3_corridor["insertable"] is False
        assert l3_corridor["obstructions"][0]["blocking_instance_id"] == "inst-ballscrew"
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()
