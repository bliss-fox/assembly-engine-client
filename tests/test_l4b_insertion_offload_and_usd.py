"""M4 Tests: L4-B Local Port ROI SDF, NVIDIA Warp GPU/CPU Tight-Fit Jamming, Monte Carlo Yield, LAN Offload & OpenUSD."""

from __future__ import annotations

import json
from pathlib import Path
import threading

from pxr import Usd, UsdGeom
import warp as wp

from assembly_engine.l0.workspace import AssemblyWorkspace
from assembly_engine.l4b.remote_offload import create_offload_worker_server


def test_l4b_lazy_port_roi_sdf_and_gpu_cpu_tight_fit_physics() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_demo_assembly()
        housing = ws.document.definitions["def-housing"]
        bore_port = next(p for p in housing.ports if p.interface_type == "bearing-bore")

        # 1. STRICT LAZY CHECK: LocalPortSDF MUST be empty before L4-B is triggered!
        assert housing.geometry_cache.local_port_sdf_rois == []

        # 2. Case A: Smooth guide-chamfer self-centering on Ø14 H7/h6 tight fit (24µm clearance!)
        smooth = ws.run_l4b_insertion(
            definition_id="def-housing",
            port_uuid=bore_port.port_uuid,
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 1.0,
                "peg_chamfer_mm": 0.8,
                "init_offset_x_mm": 0.35,
                "init_offset_y_mm": 0.25,
                "init_tilt_x_mrad": 0.8,
                "init_tilt_y_mrad": 0.5,
                "friction_mu": 0.12,
                "prefer_gpu": True,
            },
        )["insertion"]

        # Verify lazy ROI recorded ONLY on def-housing!
        assert len(housing.geometry_cache.local_port_sdf_rois) == 1
        assert ws.document.definitions["def-baseplate"].geometry_cache.local_port_sdf_rois == []
        assert smooth["roi"]["voxel_count"] > 10000

        # Verify RTX GPU used when CUDA is available
        if wp.is_cuda_available():
            assert smooth["device"] == "cuda:0"
        assert smooth["outcome"] == "inserted_smooth"
        assert smooth["passed"] is True
        assert smooth["final_depth_mm"] > 18.0
        assert smooth["final_lateral_error_um"] < 50.0  # Self-centered from 430µm -> <50µm!
        assert len(smooth["trace"]) >= 20

        # 3. Case B: Remove guide chamfers -> SAME 0.43mm offset hits flat shoulder (MISSED CHAMFER!)
        miss = ws.run_l4b_insertion(
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 0.0,
                "peg_chamfer_mm": 0.0,
                "init_offset_x_mm": 0.35,
                "init_offset_y_mm": 0.25,
                "init_tilt_x_mrad": 0.8,
                "init_tilt_y_mrad": 0.5,
                "friction_mu": 0.14,
                "prefer_gpu": True,
            }
        )["insertion"]
        assert miss["passed"] is False
        assert miss["outcome"] == "missed_chamfer"

        # 4. Case C: High angular tilt + high friction inside tight bore -> 2-POINT WHITNEY JAMMING!
        jam = ws.run_l4b_insertion(
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 1.0,
                "peg_chamfer_mm": 0.8,
                "init_offset_x_mm": 0.05,
                "init_offset_y_mm": 0.0,
                "init_tilt_x_mrad": 14.0,  # Severe angular misalignment!
                "init_tilt_y_mrad": 8.0,
                "friction_mu": 0.36,
                "k_tilt_nmm_rad": 5.0e5,
                "prefer_gpu": True,
            }
        )["insertion"]
        assert jam["passed"] is False
        assert jam["outcome"] == "jammed"
        assert jam["jam_depth_mm"] is not None

        # 5. Case D: CPU fallback mode (`prefer_gpu=False`) reproduces identical smooth insertion!
        cpu_res = ws.run_l4b_insertion(
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 1.0,
                "peg_chamfer_mm": 0.8,
                "init_offset_x_mm": 0.35,
                "init_offset_y_mm": 0.25,
                "init_tilt_x_mrad": 0.8,
                "init_tilt_y_mrad": 0.5,
                "friction_mu": 0.12,
                "prefer_gpu": False,
            }
        )["insertion"]
        assert cpu_res["device"] == "cpu"
        assert cpu_res["outcome"] == "inserted_smooth"
    finally:
        ws.close()


def test_l4a_to_l4b_handoff_monte_carlo_and_lan_remote_offload() -> None:
    # Start a real LAN Heavy-Compute Offload Worker on an ephemeral port
    worker_srv = create_offload_worker_server("127.0.0.1", 0)
    worker_port = worker_srv.server_address[1]
    worker_url = f"http://127.0.0.1:{worker_port}"
    worker_thread = threading.Thread(target=worker_srv.serve_forever, daemon=True)
    worker_thread.start()

    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)
        # Run L4-A dynamics first to produce real cantilever elastic sag (Δx, Δθ)
        ws.run_l4a_simulation({"steps": 21, "payload_mass_kg": 6.0})

        # 1. Local GPU batched Monte Carlo yield: compare small chamfer (0.2mm) vs generous guide chamfer (1.2mm)!
        mc_tight = ws.run_l4b_monte_carlo(
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 0.15,
                "peg_chamfer_mm": 0.15,
                "init_offset_x_mm": 0.25,
                "init_offset_y_mm": 0.15,
                "init_tilt_x_mrad": 1.0,
                "init_tilt_y_mrad": 0.5,
                "friction_mu": 0.15,
            },
            num_trials=256,
            sigma_offset_mm=0.22,
            sigma_tilt_mrad=1.0,
            inject_l4a_deflection=True,
        )["monte_carlo"]

        mc_chamfered = ws.run_l4b_monte_carlo(
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 1.2,
                "peg_chamfer_mm": 1.0,
                "init_offset_x_mm": 0.25,
                "init_offset_y_mm": 0.15,
                "init_tilt_x_mrad": 1.0,
                "init_tilt_y_mrad": 0.5,
                "friction_mu": 0.15,
            },
            num_trials=256,
            sigma_offset_mm=0.22,
            sigma_tilt_mrad=1.0,
            inject_l4a_deflection=True,
        )["monte_carlo"]

        assert mc_tight["num_trials"] == 256
        assert mc_chamfered["yield_pct"] > mc_tight["yield_pct"] + 25.0  # Guide chamfer dramatically boosts yield!

        # 2. Enable LAN Heavy-Compute Offload switch -> executes transparently on remote worker!
        caps = ws.configure_remote_offload(remote_url=worker_url, enabled=True)
        assert caps["remote_offload_enabled"] is True
        assert caps["remote_status"]["reachable"] is True

        remote_mc = ws.run_l4b_monte_carlo(
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 1.2,
                "peg_chamfer_mm": 1.0,
            },
            num_trials=512,
        )["monte_carlo"]
        assert remote_mc["num_trials"] == 512
        assert remote_mc["executed_on"].startswith("remote_lan:")
        assert remote_mc["yield_pct"] > 70.0
    finally:
        ws.close()
        worker_srv.shutdown()
        worker_srv.server_close()


def test_openusd_stage_export_and_full_l0_l4_verification_bill(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)
        ws.solve_kinematics(drive_targets={"jnt-rail-L1": 35.0})
        ws.verify_l3_static()
        ws.run_l4a_simulation({"steps": 15, "motor_preset_id": "servo_400w_standard"})
        ws.run_l4b_insertion(inject_l4a_deflection=True)

        # 1. Export real Pixar OpenUSD (.usda) stage & verify by re-opening with pxr.Usd!
        usd_file = tmp_path / "gantry_verified.usda"
        usd_res = ws.export_openusd(usd_file)
        assert usd_file.exists()
        assert usd_res["format"] == "OpenUSD"
        assert usd_res["exported_instances"] >= 8  # 4 main parts + 4 M6 screws!
        assert usd_res["total_triangles"] > 500

        stage = Usd.Stage.Open(str(usd_file))
        assert UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
        assert abs(UsdGeom.GetStageMetersPerUnit(stage) - 0.001) < 1e-9
        root = stage.GetPrimAtPath("/Assembly")
        assert root.IsValid()
        bridge_prim = stage.GetPrimAtPath("/Assembly/inst_gantry_bridge")
        assert bridge_prim.IsValid()
        assert len(bridge_prim.GetAttribute("assemblyEngine:portUuids").Get()) >= 4

        # 2. Export complete structured L0-L4 Engineering Verification Bill JSON
        bill_file = tmp_path / "verification_bill.json"
        bill_res = ws.export_verification_report(bill_file)
        assert bill_file.exists()
        parsed = json.loads(bill_file.read_text(encoding="utf-8"))
        assert parsed["summary"]["overall_passed"] is True
        checks = parsed["summary"]["checks"]
        assert checks["l1_zero_tnp_ports_healthy"] is True
        assert checks["l2_kinematics_consistent"] is True
        assert checks["l3_static_interference_clear"] is True
        assert checks["l4a_motor_envelope_pass"] is True
        assert checks["l4b_tight_fit_no_jamming"] is True
    finally:
        ws.close()
