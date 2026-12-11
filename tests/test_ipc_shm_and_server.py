"""M1 Tests: Windows Shared Memory (mmap) Zero-Copy ASMK Protocol & Local Sidecar RPC/Binary Server."""

from __future__ import annotations

import json
import mmap
from pathlib import Path
import threading
import urllib.request

from assembly_engine.ipc.server import EngineRPCDispatcher, create_http_server
from assembly_engine.ipc.shm_stream import decode_mesh_bundle, decode_pose_stream
from assembly_engine.l0.workspace import AssemblyWorkspace


def test_windows_shared_memory_zero_copy_roundtrip(tmp_path: Path) -> None:
    mesh_tag = "Local\\TestAsmMeshSHM_01"
    pose_tag = "Local\\TestAsmPoseSHM_01"
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json", mesh_tag=mesh_tag, pose_tag=pose_tag)
    try:
        ws.load_demo_assembly()
        meta = ws.shm.metadata()
        assert meta["mesh_payload_bytes"] > 1024
        assert 100 < meta["pose_payload_bytes"] < 5120  # Per-frame pose stream stays well under 5KB!

        # Open a SEPARATE mmap handle by tagname (simulating Tauri Rust process zero-copy read!)
        reader_mesh = mmap.mmap(-1, meta["mesh_capacity_bytes"], tagname=mesh_tag)
        reader_pose = mmap.mmap(-1, meta["pose_capacity_bytes"], tagname=pose_tag)
        try:
            mesh_rev, decoded_meshes = decode_mesh_bundle(reader_mesh[: meta["mesh_payload_bytes"]])
            assert mesh_rev == meta["mesh_revision"]
            assert "def-baseplate" in decoded_meshes
            assert "def-servo" in decoded_meshes
            assert decoded_meshes["def-servo"].vertex_count == ws._visual_meshes["def-servo"].vertex_count
            assert int(decoded_meshes["def-servo"].face_ids.max()) >= 6

            pose_rev, decoded_poses = decode_pose_stream(reader_pose[: meta["pose_payload_bytes"]])
            assert pose_rev == meta["pose_revision"]
            assert set(decoded_poses.keys()) == set(ws.document.instances.keys())
            assert decoded_poses["inst-baseplate"]["fixed"] is True
        finally:
            reader_mesh.close()
            reader_pose.close()
    finally:
        ws.close()


def test_local_rpc_and_binary_stream_server(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    ws.load_demo_assembly(export_dir=tmp_path / "demo")
    dispatcher = EngineRPCDispatcher(ws, demo_export_dir=tmp_path / "demo")
    srv = create_http_server("127.0.0.1", 0, dispatcher)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Health endpoint
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        assert health["backend"] in ("occt_7_9_ocp", "asm_kernel_cpp")

        # 2. Binary mesh stream endpoint
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/stream/meshes", timeout=5) as resp:
            mesh_bytes = resp.read()
        rev, meshes = decode_mesh_bundle(mesh_bytes)
        assert rev >= 1 and len(meshes) == 4

        # 3. Binary pose stream endpoint
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/stream/poses", timeout=5) as resp:
            pose_bytes = resp.read()
        p_rev, poses = decode_pose_stream(pose_bytes)
        assert p_rev >= 1 and len(poses) == 4

        # 4. JSON RPC get_state
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/rpc",
            data=json.dumps({"method": "get_state", "params": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            rpc_out = json.loads(resp.read().decode("utf-8"))
        assert rpc_out["ok"] is True
        assert len(rpc_out["result"]["recommendations"]) >= 1
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()
