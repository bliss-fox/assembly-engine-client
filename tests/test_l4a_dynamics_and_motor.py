"""M3 Tests: L4-A OCCT Inertia Extraction, ChLinkBushing Indeterminate Load Distribution & Motor τ(t)-ω(t) Envelope."""

from __future__ import annotations

import json
import math
from pathlib import Path
import threading
import urllib.request

from assembly_engine.ipc.server import EngineRPCDispatcher, create_http_server
from assembly_engine.l0.workspace import AssemblyWorkspace
from assembly_engine.l4a.motor_envelope import evaluate_motor_envelope, get_motor_preset


def test_l4a_occt_inertia_and_indeterminate_4_carriage_bushing_reactions() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)

        # Run full-cycle L4-A dynamics with off-center cantilever payload (+85mm in +Y, +90mm in +Z!)
        res = ws.run_l4a_simulation(
            {
                "motor_preset_id": "servo_400w_standard",
                "profile": "trapezoidal",
                "stroke_start_mm": 0.0,
                "stroke_end_mm": 110.0,
                "move_time_s": 0.45,
                "dwell_time_s": 0.15,
                "include_return_move": True,
                "steps": 41,
                "payload_mass_kg": 6.0,
                "payload_offset_local_mm": [0.0, 85.0, 90.0],
                "process_opposing_force_n": 30.0,
            }
        )["dynamics"]

        # 1. Exact OCCT mass & inertia tensor extracted for moving gantry + ballscrew + pulley
        assert res["moving_structure_mass_kg"] > 0.3
        assert abs(res["total_translating_mass_kg"] - (res["moving_structure_mass_kg"] + 6.0)) < 1e-4
        assert res["equivalent_motor_inertia_kg_m2"] > 0.0
        # Ballscrew lead 10mm * 0.5 belt ratio = 5.0 mm per motor revolution!
        assert abs(res["effective_lead_mm_per_motor_rev"] - 5.0) < 1e-4

        # 2. Statically Indeterminate Force Equilibrium Check across all 4 ChLinkBushing carriages!
        # Inspect static dwell frame: total vertical reaction sum(Fz) MUST equal total weight m*g!
        dwell_frame = next(f for f in res["frames"] if f["phase"] == "dwell")
        reactions = dwell_frame["bushing"]["reactions"]
        assert len(reactions) == 4  # jnt-rail-L1, L2, R1, R2

        sum_fz = sum(r["reaction_force_world_n"][2] for r in reactions)
        expected_weight_n = res["total_translating_mass_kg"] * 9.80665
        assert abs(sum_fz - expected_weight_n) < 0.05  # Exact Newton-Euler equilibrium!

        # Because payload hangs off-center at Y = +85mm (over the Right rail Y = +55mm!),
        # Right rail carriages (R1, R2) MUST carry significantly MORE vertical load than Left rail (L1, L2)!
        r_by_id = {r["support_id"]: r for r in reactions}
        fz_right = r_by_id["jnt-rail-R1"]["reaction_force_world_n"][2] + r_by_id["jnt-rail-R2"]["reaction_force_world_n"][2]
        fz_left = r_by_id["jnt-rail-L1"]["reaction_force_world_n"][2] + r_by_id["jnt-rail-L2"]["reaction_force_world_n"][2]
        assert fz_right > fz_left + 40.0  # Clear asymmetric cantilever load distribution!

        # 3. Real elastic cantilever tip deflection (Δx_tip, Δθ_tip) captured for M4 L4-B handoff!
        assert res["max_tip_deflection_um"] > 0.05
        assert res["l4b_handoff_deflection_mm"][2] < 0.0  # Gravity causes downward (-Z) cantilever sag!

        # 4. 400W Servo easily passes this duty cycle
        env = res["motor_envelope"]
        assert env["passed"] is True
        assert env["status"] == "pass"
        assert env["peak_speed_rpm"] > 2000.0
        assert env["rms_torque_nm"] > 0.02
        assert len(env["operating_points"]) == 41
    finally:
        ws.close()


def test_l4a_motor_envelope_detects_overload_and_speed_violation() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)

        # Aggressive ultra-fast heavy-load cycle on tiny 100W Compact Servo MUST trigger FAIL!
        res = ws.run_l4a_simulation(
            {
                "motor_preset_id": "servo_100w_compact",
                "profile": "triangular",
                "stroke_start_mm": 0.0,
                "stroke_end_mm": 110.0,
                "move_time_s": 0.18,  # Peak v = 1.22 m/s -> 14,667 rpm >> 6000 rpm limit + huge accel torque!
                "dwell_time_s": 0.05,
                "steps": 31,
                "payload_mass_kg": 25.0,
                "process_opposing_force_n": 350.0,
            }
        )["dynamics"]
        env = res["motor_envelope"]
        assert env["passed"] is False
        assert env["status"] == "fail"
        assert env["speed_violation_count"] > 0
        assert any("FAIL" in d for d in env["diagnostics"])

        # Direct unit test of contiguous overload duration crossing detection
        motor = get_motor_preset("servo_100w_compact")  # cont = 0.32 Nm, peak = 0.96 Nm, allow = 1.0 s
        times = [0.0, 0.5, 1.0, 1.5, 2.0]
        speeds = [1500.0] * 5
        torques = [0.10, 0.60, 0.60, 0.60, 0.10]  # Above 0.32 Nm for > 1.2s (> 1.0s allowed!)
        rep = evaluate_motor_envelope(motor, times, speeds, torques)
        assert rep.longest_overload_s > 1.0
        assert len(rep.overload_intervals) == 1
        assert rep.status in ("warning", "fail")
    finally:
        ws.close()


def test_l4a_rpc_and_timeline_scrub_zero_mesh_reupload(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    dispatcher = EngineRPCDispatcher(ws, demo_export_dir=tmp_path / "demo")
    srv = create_http_server("127.0.0.1", 0, dispatcher)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        def _rpc(method: str, params: dict | None = None) -> dict:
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

        st = _rpc("load_m2_gantry_demo")
        mesh_rev0 = st["shm"]["mesh_revision"]

        sim = _rpc("run_l4a_simulation", {"config": {"steps": 21, "motor_preset_id": "servo_400w_standard"}})
        assert sim["dynamics"]["motor_envelope"]["passed"] is True
        assert sim["shm"]["mesh_revision"] == mesh_rev0

        # Scrub timeline to mid-cycle frame #10 -> ZERO mesh re-upload, <5KB pose stream updated!
        fr = _rpc("apply_dynamics_frame", {"frame_index": 10})
        assert fr["frame"]["frame_index"] == 10
        assert len(fr["frame"]["bushing"]["reactions"]) == 4
        assert fr["shm"]["mesh_revision"] == mesh_rev0
        assert fr["shm"]["pose_payload_bytes"] < 5120
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()
