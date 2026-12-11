"""Regression Tests for P0/P1/P2 Hardening: Security, Seqlock SHM, STM Cache Rollback, L4 Physics & USD Instancing."""

from __future__ import annotations

import http.client
import json
import mmap
from pathlib import Path
import struct
import threading
import urllib.error
import urllib.request

import numpy as np
from pxr import Usd
import pytest

from assembly_engine.domain.modifiers import ChamferFilletOp, CutoutSlotOp, FaceOffsetOp, HolePatternOp
from assembly_engine.domain.ports import StiffnessMatrix6x6
from assembly_engine.export.verification_bill import build_verification_bill
from assembly_engine.ipc.server import EngineRPCDispatcher, create_http_server
from assembly_engine.ipc.shm_stream import (
    SEQ_OFFSET,
    SEQ_STRUCT,
    SharedMemoryChannel,
    decode_mesh_bundle,
    decode_pose_stream,
)
from assembly_engine.kernel.occt_backend import BRepKernel
from assembly_engine.l0.workspace import AssemblyWorkspace
from assembly_engine.l4a.bushing_solver import BushingSupportInput, solve_bushing_equilibrium
from assembly_engine.l4a.dynamics_engine import _rotational_inertia_about_axis
from assembly_engine.l4a.motor_envelope import evaluate_motor_envelope, get_motor_preset
from assembly_engine.l4b.contact_insertion import TightFitInsertionConfig, run_tight_fit_insertion
from assembly_engine.l4b.remote_offload import (
    create_offload_worker_server,
    dispatch_remote_l4b,
    probe_remote_compute_node,
    validate_remote_url,
)
from assembly_engine.l4b.roi_sdf import extract_port_roi_sdf


def test_rpc_server_origin_csrf_token_and_crash_guard(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    ws.load_demo_assembly(export_dir=tmp_path / "demo")
    export_root = tmp_path / "safe_exports"
    export_root.mkdir()
    dispatcher = EngineRPCDispatcher(
        ws,
        demo_export_dir=export_root,
        allow_debug_crash=False,
        allowed_export_root=export_root,
    )
    secret = "test-session-token-98765"
    srv = create_http_server("127.0.0.1", 0, dispatcher, auth_token=secret)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Cross-site Origin must be rejected with 403 Forbidden (no wildcard CORS)
        evil_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/health",
            headers={"Origin": "https://evil.example", "X-Asmk-Token": secret},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(evil_req, timeout=5)
        assert exc_info.value.code == 403

        # 2. Missing / wrong X-Asmk-Token must return 401 Unauthorized
        no_tok_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/rpc",
            data=json.dumps({"method": "get_state", "params": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(no_tok_req, timeout=5)
        assert exc_info.value.code == 401

        # 3. Allowed Origin + valid token succeeds and echoes exact Origin (never '*')
        ok_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/health",
            headers={"Origin": "http://127.0.0.1:1420", "X-Asmk-Token": secret},
        )
        with urllib.request.urlopen(ok_req, timeout=5) as resp:
            assert resp.headers.get("Access-Control-Allow-Origin") == "http://127.0.0.1:1420"
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True
        assert "native_capabilities" in health

        # 4. simulate_crash is blocked (403) when allow_debug_crash=False
        crash_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/rpc",
            data=json.dumps({"method": "simulate_crash", "params": {}}).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Asmk-Token": secret},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(crash_req, timeout=5)
        assert exc_info.value.code == 403

        # 5. Export path traversal outside allowed_export_root or bad extension is blocked (400)
        escape_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/rpc",
            data=json.dumps(
                {"method": "export_openusd", "params": {"output_path": str(tmp_path / "escaped.usda")}}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Asmk-Token": secret},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(escape_req, timeout=5)
        assert exc_info.value.code == 400

        # 6. load_demo cannot bypass allowed_export_root via arbitrary export_dir
        assert health["debug_crash_enabled"] is False
        dir_escape_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/rpc",
            data=json.dumps(
                {"method": "load_demo", "params": {"export_dir": str(tmp_path / "outside_dir")}}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Asmk-Token": secret},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(dir_escape_req, timeout=5)
        assert exc_info.value.code == 400
        err_body = json.loads(exc_info.value.read().decode("utf-8"))
        assert "traceback" not in err_body  # Production mode hides internal stack tracebacks!

        # 7. DNS Rebinding defense: non-loopback Host header is rejected with 403 Forbidden
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("GET", "/health", skip_host=True)
            conn.putheader("Host", "evil.attacker.com:18420")
            conn.putheader("X-Asmk-Token", secret)
            conn.endheaders()
            rebind_resp = conn.getresponse()
            assert rebind_resp.status == 403
            rebind_resp.read()
        finally:
            conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        ws.close()


def test_remote_offload_ssrf_and_token_auth() -> None:
    with pytest.raises(ValueError):
        validate_remote_url("file:///C:/Windows/System32")
    with pytest.raises(ValueError):
        validate_remote_url("ftp://192.168.1.50:18430")
    assert validate_remote_url("http://127.0.0.1:18430/") == "http://127.0.0.1:18430"

    token = "lan-secret-token-42"
    srv = create_offload_worker_server("127.0.0.1", 0, auth_token=token)
    port = srv.server_address[1]
    url = f"http://127.0.0.1:{port}"
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        unauth = probe_remote_compute_node(url)
        assert unauth["reachable"] is False

        authed = probe_remote_compute_node(url, auth_token=token)
        assert authed["reachable"] is True
        assert authed["auth_required"] is True

        res = dispatch_remote_l4b(
            url,
            "/compute/l4b/insert",
            {"config": TightFitInsertionConfig(n_steps=60).to_dict()},
            auth_token=token,
        )
        assert res["outcome"] == "inserted_smooth"
        assert res["executed_on"].startswith("remote_lan:")
    finally:
        srv.shutdown()
        srv.server_close()


def test_native_capabilities_reporting_is_honest() -> None:
    kernel = BRepKernel()
    caps = kernel.native_capabilities()
    if caps["occt"]:
        assert kernel.backend_name == "asm_kernel_cpp"
    else:
        assert kernel.backend_name == "occt_7_9_ocp"


def test_shm_seqlock_rejects_torn_packet_and_rotates_tag_on_growth() -> None:
    # Start with tiny 4KB capacity to force growth while an external reader holds the original mapping open!
    base_tag = "Local\\TestSeqlockGrowthMesh_v1"
    shm = SharedMemoryChannel(
        mesh_tag=base_tag,
        pose_tag="Local\\TestSeqlockGrowthPose_v1",
        mesh_capacity_bytes=4096,
        pose_capacity_bytes=4096,
    )
    ws = AssemblyWorkspace(shm_channel=shm)
    old_reader = mmap.mmap(-1, 4096, tagname=base_tag)
    try:
        ws.load_demo_assembly()
        meta = ws.shm.metadata()
        # Mesh bundle is >4KB, so channel must have rotated to a fresh generation tag without failing!
        assert meta["mesh_generation"] >= 2
        assert meta["mesh_tag"] != base_tag
        assert meta["mesh_tag"].endswith(f"_g{meta['mesh_generation']}")

        # Verify Seqlock commit_seq is even in the committed packet
        mesh_bytes = ws.get_mesh_bundle_bytes()
        commit_seq = struct.unpack_from("<I", mesh_bytes, SEQ_OFFSET)[0]
        assert commit_seq > 0 and (commit_seq % 2) == 0

        # Mutating commit_seq to odd must be rejected as a torn read!
        torn = bytearray(mesh_bytes)
        torn[SEQ_OFFSET : SEQ_OFFSET + 4] = SEQ_STRUCT.pack(commit_seq - 1)
        with pytest.raises(ValueError, match="Torn ASMK"):
            decode_mesh_bundle(bytes(torn))

        pose_bytes = ws.get_pose_stream_bytes()
        p_seq = struct.unpack_from("<I", pose_bytes, SEQ_OFFSET)[0]
        assert p_seq > 0 and (p_seq % 2) == 0
        torn_pose = bytearray(pose_bytes)
        torn_pose[SEQ_OFFSET : SEQ_OFFSET + 4] = SEQ_STRUCT.pack(p_seq - 1)
        with pytest.raises(ValueError, match="Torn ASMK"):
            decode_pose_stream(bytes(torn_pose))
    finally:
        old_reader.close()
        ws.close()


def test_stm_atomic_rollback_also_reverts_runtime_geometry_caches(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    try:
        ws.load_demo_assembly()
        base_ids_before = set(ws._base_shapes.keys())
        eval_ids_before = set(ws._evaluated_shapes.keys())
        mesh_ids_before = set(ws._visual_meshes.keys())
        rev_before = ws.document.revision

        def _failing_tx(doc):
            ws._base_shapes["def-dirty-leak"] = ws._base_shapes["def-baseplate"]
            ws._evaluated_shapes["def-dirty-leak"] = ws._evaluated_shapes["def-baseplate"]
            ws._visual_meshes["def-dirty-leak"] = ws._visual_meshes["def-baseplate"]
            raise RuntimeError("Simulated mid-transaction crash")

        with pytest.raises(RuntimeError, match="Simulated mid-transaction crash"):
            ws._execute_atomic("Dirty Cache Failure", _failing_tx)

        assert ws.document.revision == rev_before
        assert set(ws._base_shapes.keys()) == base_ids_before
        assert set(ws._evaluated_shapes.keys()) == eval_ids_before
        assert set(ws._visual_meshes.keys()) == mesh_ids_before
    finally:
        ws.close()


def test_l4a_actuator_moment_arm_damping_arbitrary_axis_inertia_and_overload_fail() -> None:
    # 1. Verify arbitrary-axis rotational inertia projection u^T I u (non-X axis!)
    inertia_3x3 = [[1.0, 0.0, 0.0], [0.0, 2.5, 0.0], [0.0, 0.0, 4.0]]
    assert abs(_rotational_inertia_about_axis(inertia_3x3, (0.0, 0.0, 1.0)) - 4.0) < 1e-12
    assert abs(_rotational_inertia_about_axis(inertia_3x3, (0.0, 1.0, 0.0)) - 2.5) < 1e-12

    # 2. Verify offset ballscrew drive line introduces real pitching moment on supports!
    stiff = StiffnessMatrix6x6.from_diagonal((2e5, 2e5, 0.0, 1e8, 1e8, 1e8))
    supports = [
        BushingSupportInput("front", "Front", (50.0, 0.0, 0.0), np.eye(3), stiff),
        BushingSupportInput("rear", "Rear", (-50.0, 0.0, 0.0), np.eye(3), stiff),
    ]
    # Drive along X (note: local z is free axis if rotated; here use world X as free drive axis with K_x=0)
    stiff_x_free = StiffnessMatrix6x6.from_diagonal((0.0, 2e5, 2e5, 1e8, 1e8, 1e8))
    supports_x = [
        BushingSupportInput("front", "Front", (50.0, 0.0, 0.0), np.eye(3), stiff_x_free),
        BushingSupportInput("rear", "Rear", (-50.0, 0.0, 0.0), np.eye(3), stiff_x_free),
    ]
    res_centered = solve_bushing_equilibrium(
        supports=supports_x,
        com_world_mm=np.array([0.0, 0.0, 80.0]),
        net_force_world_n=np.array([-200.0, 0.0, -50.0]),
        net_moment_about_com_nmm=np.zeros(3),
        free_drive_axis_world=np.array([1.0, 0.0, 0.0]),
        actuator_application_world_mm=np.array([0.0, 0.0, 80.0]),
    )
    res_offset_nut = solve_bushing_equilibrium(
        supports=supports_x,
        com_world_mm=np.array([0.0, 0.0, 80.0]),
        net_force_world_n=np.array([-200.0, 0.0, -50.0]),
        net_moment_about_com_nmm=np.zeros(3),
        free_drive_axis_world=np.array([1.0, 0.0, 0.0]),
        actuator_application_world_mm=np.array([0.0, 0.0, 10.0]),  # Nut 70mm below COM -> huge pitch moment!
    )
    # Front/rear vertical reaction asymmetry must grow substantially when nut is offset 70mm below COM!
    diff_centered = abs(res_centered.reactions[0].reaction_force_world_n[2] - res_centered.reactions[1].reaction_force_world_n[2])
    diff_offset = abs(res_offset_nut.reactions[0].reaction_force_world_n[2] - res_offset_nut.reactions[1].reaction_force_world_n[2])
    assert diff_offset > diff_centered + 50.0

    # 3. Verify 6x6 damping matrix C_6x6 alters viscoelastic transient step response vs static
    res_damped = solve_bushing_equilibrium(
        supports=supports_x,
        com_world_mm=np.array([0.0, 0.0, 80.0]),
        net_force_world_n=np.array([-200.0, 0.0, -50.0]),
        net_moment_about_com_nmm=np.zeros(3),
        free_drive_axis_world=np.array([1.0, 0.0, 0.0]),
        actuator_application_world_mm=np.array([0.0, 0.0, 10.0]),
        prev_u_vec=np.zeros(6),
        dt_s=0.005,
    )
    assert abs(res_damped.com_deflection_mm[2]) < abs(res_offset_nut.com_deflection_mm[2])

    # 4. Verify sustained contiguous overload exceeding motor allowed duration strictly FAILS!
    motor = get_motor_preset("servo_100w_compact")  # cont=0.32, peak=0.96, allowed_overload=1.0s
    # 2.0s at 0.50 N·m (above continuous 0.32 but below peak 0.96) + 8.0s idle so RMS stays below 0.32 N·m!
    times = [0.0, 2.0, 2.01, 10.0]
    speeds = [1000.0, 1000.0, 0.0, 0.0]
    torques = [0.50, 0.50, 0.0, 0.0]
    env = evaluate_motor_envelope(motor, times, speeds, torques)
    assert env.rms_torque_nm < 0.32
    assert env.longest_overload_s > motor.allowed_overload_duration_s
    assert env.status == "fail" and env.passed is False


def test_l4b_roi_3d_voxel_sdf_grid_is_actively_sampled_by_warp_kernel() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_demo_assembly()
        housing = ws.document.definitions["def-housing"]
        bore_port = next(p for p in housing.ports if p.interface_type == "bearing-bore")
        roi = extract_port_roi_sdf(
            ws.document,
            ws._evaluated_shapes,
            definition_id="def-housing",
            port_uuid=bore_port.port_uuid,
            hole_diameter_mm=14.018,
            hole_chamfer_mm=1.0,
            hole_depth_mm=24.0,
        )
        cfg = TightFitInsertionConfig(
            hole_diameter_mm=14.018,
            peg_diameter_mm=13.994,
            hole_chamfer_mm=1.0,
            peg_chamfer_mm=0.8,
            init_offset_x_mm=0.1,
            init_offset_y_mm=0.05,
            init_tilt_x_mrad=0.4,
            init_tilt_y_mrad=0.2,
            prefer_gpu=False,
            n_steps=80,
        )
        clean_res = run_tight_fit_insertion(cfg, roi_sdf=roi)
        assert clean_res["roi_sdf_grid_bound"] is True
        assert clean_res["outcome"] == "inserted_smooth"

        # Inject a solid internal plug obstacle inside the 3D ROI voxel SDF at z >= 5mm!
        zs = roi.grid_min_mm[2] + np.arange(roi.grid_shape[2], dtype=np.float32) * roi.grid_step_mm[2]
        blocked_grid = roi.sdf_grid.copy()
        for kz, zv in enumerate(zs):
            if zv >= 5.0:
                blocked_grid[:, :, kz] = np.minimum(blocked_grid[:, :, kz], -(zv - 5.0) - 2.0)
        roi.sdf_grid = blocked_grid

        blocked_res = run_tight_fit_insertion(cfg, roi_sdf=roi)
        assert blocked_res["passed"] is False
        assert blocked_res["final_depth_mm"] < 10.0
    finally:
        ws.close()


def test_openusd_uses_prototype_instancing_and_negative_face_offset_is_clean(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)

        # Verify auto-fasteners explicitly record owner_instance_id
        fasteners = [i for i in ws.document.instances.values() if i.owner_modifier_id is not None]
        assert len(fasteners) == 4
        assert all(f.owner_instance_id == "inst-gantry-bridge" for f in fasteners)

        # Export OpenUSD and verify /Assembly/Prototypes actually contains shared prototypes & instanceable prims!
        usd_file = tmp_path / "instanced_gantry.usda"
        usd_res = ws.export_openusd(usd_file)
        assert usd_res["prototype_count"] == 5  # 4 main parts + 1 shared M6 screw prototype (NOT 8!)

        stage = Usd.Stage.Open(str(usd_file))
        proto_scope = stage.GetPrimAtPath("/Assembly/Prototypes")
        assert proto_scope.IsValid()
        assert len(list(proto_scope.GetChildren())) == 5
        bridge = stage.GetPrimAtPath("/Assembly/inst_gantry_bridge")
        assert bridge.IsValid() and bridge.IsInstanceable()

        # Verify negative FaceOffsetOp trims cleanly without coplanar sliver failure
        ws.load_demo_assembly()
        plate = ws.document.definitions["def-baseplate"]
        top_port = next(p for p in plate.ports if p.z_axis[2] > 0.9)
        vol_before = plate.geometry_cache.volume_mm3
        ws.add_modifier(
            "def-baseplate",
            FaceOffsetOp(target_port_uuid=top_port.port_uuid, offset_mm=-3.0),
        )
        vol_after = ws.document.definitions["def-baseplate"].geometry_cache.volume_mm3
        # 200 * 140 * 3 = 84,000 mm^3 removed cleanly!
        assert abs((vol_before - vol_after) - 84000.0) < 50.0
        assert "[BRepCheck warning]" not in ws.document.definitions["def-baseplate"].modifiers[-1].diagnostic
    finally:
        ws.close()


def test_verification_caches_invalidate_on_mutation_and_dynamics_preview_does_not_mutate_stm(
    tmp_path: Path,
) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)
        pose_before = ws.document.instances["inst-gantry-bridge"].transform

        l3 = ws.verify_l3_static()["static_report"]
        assert l3["passed"] is True
        assert l3["verified_at_revision"] == ws.document.revision

        dyn = ws.run_l4a_simulation({"steps": 15, "payload_mass_kg": 6.0})["dynamics"]
        assert dyn["motor_envelope"]["passed"] is True

        # Scrub timeline frame #8 -> SHM pose stream updates, but STM document pose remains unpolluted!
        ws.apply_dynamics_frame(8)
        assert ws.document.instances["inst-gantry-bridge"].transform == pose_before
        _, live_poses = decode_pose_stream(ws.get_pose_stream_bytes())
        assert abs(live_poses["inst-gantry-bridge"]["translation_mm"][0] - pose_before.translation_mm[0]) > 5.0

        # Mutate assembly (enable travel obstacle!) -> cached L3/L4 results MUST be invalidated!
        ws.toggle_instance_visibility("inst-obstacle", True)
        assert ws._last_l3_static is None
        assert ws._last_dynamics is None

        # Even if an old report is passed directly into build_verification_bill, stale revision fails overall_passed!
        stale_bill = build_verification_bill(ws.document, l3_static=l3)
        assert "l3_static" in stale_bill["summary"]["stale_checks"]
        assert stale_bill["summary"]["overall_passed"] is False
    finally:
        ws.close()


def test_l4a_startup_frame_includes_breakaway_friction_and_process_force() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)
        dyn_with_proc = ws.run_l4a_simulation(
            {
                "profile": "trapezoidal",
                "steps": 21,
                "move_time_s": 0.4,
                "payload_mass_kg": 5.0,
                "process_opposing_force_n": 60.0,
                "preload_torque_nm": 0.08,
            }
        )["dynamics"]
        dyn_no_proc = ws.run_l4a_simulation(
            {
                "profile": "trapezoidal",
                "steps": 21,
                "move_time_s": 0.4,
                "payload_mass_kg": 5.0,
                "process_opposing_force_n": 0.0,
                "preload_torque_nm": 0.0,
            }
        )["dynamics"]
        # At t=0 (v=0, a>0), breakaway process force (60 N) + preload torque MUST appear in frame 0!
        f0_with = dyn_with_proc["frames"][0]
        f0_none = dyn_no_proc["frames"][0]
        assert f0_with["acceleration_mm_s2"] > 0.0
        assert (f0_with["axial_thrust_n"] - f0_none["axial_thrust_n"]) >= 55.0
        assert f0_with["motor_torque_nm"] > f0_none["motor_torque_nm"] + 0.08
    finally:
        ws.close()


def test_l4b_roi_clips_real_brep_triangles_rcc_coupling_and_modifier_validation() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_demo_assembly()
        housing = ws.document.definitions["def-housing"]
        bore_port = next(p for p in housing.ports if p.interface_type == "bearing-bore")

        roi = extract_port_roi_sdf(
            ws.document,
            ws._evaluated_shapes,
            definition_id="def-housing",
            port_uuid=bore_port.port_uuid,
            hole_diameter_mm=14.018,
            hole_chamfer_mm=1.0,
            hole_depth_mm=24.0,
        )
        assert roi.brep_roi_triangles > 0

        # Verify elevated RCC center kinematics executes smoothly
        res_rcc = run_tight_fit_insertion(
            TightFitInsertionConfig(
                hole_diameter_mm=14.018,
                peg_diameter_mm=13.994,
                hole_chamfer_mm=1.0,
                peg_chamfer_mm=0.8,
                init_offset_x_mm=0.25,
                init_offset_y_mm=0.15,
                rcc_height_mm=12.0,
                prefer_gpu=False,
                n_steps=80,
            ),
            roi_sdf=roi,
        )
        assert res_rcc["outcome"] == "inserted_smooth"

        # Verify invalid non-positive modifier dimensions raise clear ValueError cleanly
        plate_shape = ws._evaluated_shapes["def-baseplate"]
        plate_def = ws.document.definitions["def-baseplate"]
        with pytest.raises(ValueError, match="diameter_mm must be > 0"):
            ws.kernel.apply_modifier(
                plate_shape,
                HolePatternOp(positions_2d_mm=[(0.0, 0.0)], diameter_mm=0.0),
                plate_def.ports,
                plate_def.face_metadata,
                plate_def.edge_metadata,
            )
        with pytest.raises(ValueError, match="width_mm and length_mm must be > 0"):
            ws.kernel.apply_modifier(
                plate_shape,
                CutoutSlotOp(width_mm=-4.0, length_mm=10.0),
                plate_def.ports,
                plate_def.face_metadata,
                plate_def.edge_metadata,
            )
        with pytest.raises(ValueError, match="size_mm must be > 0"):
            ws.kernel.apply_modifier(
                plate_shape,
                ChamferFilletOp(size_mm=0.0, target_edge_ids=[1]),
                plate_def.ports,
                plate_def.face_metadata,
                plate_def.edge_metadata,
            )
    finally:
        ws.close()


def test_hot_reload_noop_preserves_revision_preserves_log_and_add_modifier_rolls_back_on_error(
    tmp_path: Path,
) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    try:
        ws.load_demo_assembly(export_dir=tmp_path / "steps")
        ws.verify_l3_static()
        rev0 = ws.document.revision
        assert ws._last_l3_static is not None

        # 1. No-op hot_reload (unchanged STEP files) MUST NOT bump revision or invalidate L3 cache!
        noop = ws.hot_reload_step(force=False)
        assert noop["reloaded"] == []
        assert ws.document.revision == rev0
        assert ws._last_l3_static is not None

        # 2. Forced hot_reload on part with ZERO modifiers MUST preserve reload inheritance_log!
        forced = ws.hot_reload_step("def-baseplate", force=True)
        assert len(forced["reloaded"]) == 1
        assert len(ws.document.definitions["def-baseplate"].inheritance_log) >= 1

        # 3. Explicitly adding an invalid modifier MUST raise & atomically roll back STM (never commit FAILED op!)
        rev_before_bad = ws.document.revision
        mods_before = len(ws.document.definitions["def-baseplate"].modifiers)
        with pytest.raises(ValueError, match="diameter_mm must be > 0"):
            ws.add_modifier(
                "def-baseplate",
                HolePatternOp(positions_2d_mm=[(0.0, 0.0)], diameter_mm=0.0),
            )
        assert ws.document.revision == rev_before_bad
        assert len(ws.document.definitions["def-baseplate"].modifiers) == mods_before
    finally:
        ws.close()
