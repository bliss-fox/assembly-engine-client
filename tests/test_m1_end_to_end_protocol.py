"""M1 End-to-End Test: Modifier Suppress/Enable/Delete, Live RPC Workflow & Cross-Runtime TS Binary Decoder Verification."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
import urllib.request

from assembly_engine.domain.modifiers import CutoutSlotOp, ModifierStatus
from assembly_engine.ipc.server import EngineRPCDispatcher, create_http_server
from assembly_engine.l0.workspace import AssemblyWorkspace


def _rpc(port: int, method: str, params: dict | None = None) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/rpc",
        data=json.dumps({"method": method, "params": params or {}}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    assert data["ok"] is True, data
    return data["result"]


def test_modifier_suppress_enable_delete_and_ts_binary_protocol_compat(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    ws.load_demo_assembly(export_dir=tmp_path / "demo")
    dispatcher = EngineRPCDispatcher(ws, demo_export_dir=tmp_path / "demo")
    srv = create_http_server("127.0.0.1", 0, dispatcher)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        state = _rpc(port, "get_state")
        plate_ports = state["document"]["definitions"]["def-baseplate"]["ports"]
        servo_ports = state["document"]["definitions"]["def-servo"]["ports"]
        top_port = next(p for p in plate_ports if p["z_axis"][2] > 0.9)
        flange_port = next(p for p in servo_ports if p["interface_type"] == "bolted-plane")

        # Snap motor onto baseplate via RPC
        _rpc(
            port,
            "snap_mate",
            {
                "parent_instance_id": "inst-baseplate",
                "parent_port_uuid": top_port["port_uuid"],
                "child_instance_id": "inst-servo",
                "child_port_uuid": flange_port["port_uuid"],
            },
        )

        # 1-Click project holes + auto fasteners via RPC
        proj = _rpc(
            port,
            "project_holes_and_fasteners",
            {
                "source_instance_id": "inst-servo",
                "source_port_uuid": flange_port["port_uuid"],
                "target_instance_id": "inst-baseplate",
                "target_port_uuid": top_port["port_uuid"],
                "hole_kind": "tapped",
                "auto_fasteners": True,
                "include_washers": True,
            },
        )
        op_id = proj["op_id"]
        fastener_ids = proj["fastener_instance_ids"]
        assert len(fastener_ids) == 8

        # Suppress modifier -> baseplate volume returns to 448,000 mm^3 & fasteners hidden!
        sup_state = _rpc(port, "toggle_modifier", {"definition_id": "def-baseplate", "op_id": op_id, "enabled": False})
        assert abs(sup_state["document"]["definitions"]["def-baseplate"]["geometry_cache"]["volume_mm3"] - 448000.0) < 1.0
        assert all(sup_state["document"]["instances"][fid]["visible"] is False for fid in fastener_ids)

        # Re-enable modifier -> holes cut again & fasteners visible!
        en_state = _rpc(port, "toggle_modifier", {"definition_id": "def-baseplate", "op_id": op_id, "enabled": True})
        assert en_state["document"]["definitions"]["def-baseplate"]["geometry_cache"]["volume_mm3"] < 447000.0
        assert all(en_state["document"]["instances"][fid]["visible"] is True for fid in fastener_ids)

        # Cross-language verification: run Node.js against the live /stream/meshes & /stream/poses binary buffers
        # using the exact ASMK v1 byte layout consumed by apps/desktop/src/ipc/binaryProtocol.ts!
        node_check = f"""
        async function main() {{
          const mBuf = await (await fetch("http://127.0.0.1:{port}/stream/meshes")).arrayBuffer();
          const pBuf = await (await fetch("http://127.0.0.1:{port}/stream/poses")).arrayBuffer();
          const mv = new DataView(mBuf);
          const pv = new DataView(pBuf);
          const mMagic = String.fromCharCode(mv.getUint8(0), mv.getUint8(1), mv.getUint8(2), mv.getUint8(3));
          const pMagic = String.fromCharCode(pv.getUint8(0), pv.getUint8(1), pv.getUint8(2), pv.getUint8(3));
          if (mMagic !== "ASMK" || pMagic !== "ASMK") throw new Error("Bad magic");
          const meshCount = mv.getUint32(16, true);
          const poseCount = pv.getUint32(16, true);
          const mTotal = mv.getUint32(20, true);
          const pTotal = pv.getUint32(20, true);
          if (mTotal !== mBuf.byteLength || pTotal !== pBuf.byteLength) throw new Error("Size mismatch");
          console.log(JSON.stringify({{ meshCount, poseCount, mTotal, pTotal }}));
        }}
        main().catch(e => {{ console.error(e); process.exit(1); }});
        """
        proc = subprocess.run(["node", "-e", node_check], capture_output=True, text=True, check=True)
        parsed = json.loads(proc.stdout.strip())
        assert parsed["meshCount"] >= 6  # 4 demo parts + ISO4762 M6 screw + ISO7089 M6 washer!
        assert parsed["poseCount"] == 12  # 4 demo parts + 8 hardware-instanced fasteners!
        assert parsed["pTotal"] < 5120  # Entire assembly pose stream < 5KB!

        # Delete modifier -> removes modifier & all 8 owned auto-fasteners cleanly
        del_state = _rpc(port, "remove_modifier", {"definition_id": "def-baseplate", "op_id": op_id})
        assert len(del_state["document"]["definitions"]["def-baseplate"]["modifiers"]) == 0
        assert all(fid not in del_state["document"]["instances"] for fid in fastener_ids)
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()
