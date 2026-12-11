"""End-to-End Full L0 -> L1 -> L2 -> L3 -> L4-A -> L4-B -> STEP/USD/Bill Integration Benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import time

from pxr import Usd

from assembly_engine.domain.modifiers import ChamferFilletOp, CutoutSlotOp, FaceOffsetOp
from assembly_engine.l0.workspace import AssemblyWorkspace


def test_complete_l0_to_l4b_engineering_closed_loop_and_deliverables(tmp_path: Path) -> None:
    """Verify the entire architecture closed loop from STEP import/edit through physics & standard delivery."""
    t_start = time.perf_counter()
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "stm_ckpt.json")
    try:
        # L0 / L1: Load dual-rail gantry backed by real external STEP AP242 files
        step_dir = tmp_path / "external_steps"
        ws.load_m2_gantry_demo(include_obstacle=False, export_dir=step_dir)

        # In-place lightweight edit on gantry bridge: add relief cutout slot + thicken saddle top
        bridge_def = ws.document.definitions["def-gantry-bridge"]
        top_port = next(p for p in bridge_def.ports if p.interface_type == "clamp-plane" and p.z_axis[2] > 0.9)
        ws.add_modifier(
            "def-gantry-bridge",
            CutoutSlotOp(
                shape="obround_slot",
                target_port_uuid=top_port.port_uuid,
                width_mm=8.0,
                length_mm=20.0,
                offset_2d_mm=(0.0, 0.0),
                depth_mm=10.0,
            ),
        )
        # External STEP hot-reload replays both HolePatternOp & CutoutSlotOp cleanly with zero broken ports!
        reload_res = ws.hot_reload_step("def-gantry-bridge", force=True)
        assert reload_res["reloaded"][0]["status"] == "reloaded"
        assert all(p.health != "broken" for p in ws.document.definitions["def-gantry-bridge"].ports)

        # L2: Virtual-constraint-tolerant SE(3) kinematics (15 virtual constraints -> 1 DOF)
        l2 = ws.solve_kinematics(drive_targets={"jnt-rail-L1": 55.0})["solve"]
        assert l2["converged"] is True
        assert l2["reduction"]["virtual_redundant_count"] == 15
        assert l2["reduction"]["actual_dof"] == 1

        # L3: Static + full-travel swept interference with M6 nominal thread whitelist
        l3_static = ws.verify_l3_static()["static_report"]
        assert l3_static["passed"] is True
        assert l3_static["whitelisted_count"] == 4

        l3_swept = ws.verify_l3_swept(drive_joint_id="jnt-rail-L1", steps=11)["swept_report"]
        assert l3_swept["passed"] is True

        # L4-A: Whole-machine OCCT inertia + ChLinkBushing indeterminate reactions + 400W Servo τ-ω check
        l4a = ws.run_l4a_simulation(
            {
                "motor_preset_id": "servo_400w_standard",
                "profile": "s_curve",
                "move_time_s": 0.5,
                "dwell_time_s": 0.1,
                "steps": 21,
                "payload_mass_kg": 4.0,
                "payload_offset_local_mm": [0.0, 75.0, 85.0],
            }
        )["dynamics"]
        assert l4a["motor_envelope"]["passed"] is True
        assert l4a["max_tip_deflection_um"] > 0.0

        # L4-B: Tight-fit SDF contact insertion injecting L4-A elastic deflection + 256-trial GPU Monte Carlo
        l4b = ws.run_l4b_insertion(
            definition_id="def-gantry-bridge",
            port_uuid=top_port.port_uuid,
            inject_l4a_deflection=True,
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 1.0,
                "peg_chamfer_mm": 0.8,
                "init_offset_x_mm": 0.25,
                "init_offset_y_mm": 0.20,
                "init_tilt_x_mrad": 0.8,
                "init_tilt_y_mrad": 0.4,
                "friction_mu": 0.12,
            },
        )["insertion"]
        assert l4b["passed"] is True
        assert l4b["l4a_deflection_injected"] is True

        mc = ws.run_l4b_monte_carlo(
            num_trials=256,
            inject_l4a_deflection=True,
            config_dict={
                "hole_diameter_mm": 14.018,
                "peg_diameter_mm": 13.994,
                "hole_chamfer_mm": 1.2,
                "peg_chamfer_mm": 1.0,
                "init_offset_x_mm": 0.20,
                "init_offset_y_mm": 0.15,
            },
        )["monte_carlo"]
        assert mc["num_trials"] == 256
        assert mc["yield_pct"] >= 90.0

        # Standard Bidirectional Deliverables: STEP AP242 + OpenUSD (.usda) + Engineering Verification Bill (JSON)
        out_step = tmp_path / "deliverables" / "gantry_final_ap242.step"
        out_usd = tmp_path / "deliverables" / "gantry_final.usda"
        out_bill = tmp_path / "deliverables" / "gantry_verification_bill.json"

        step_res = ws.export_step_ap242(out_step)
        usd_res = ws.export_openusd(out_usd)
        bill_res = ws.export_verification_report(out_bill)

        assert out_step.exists() and step_res["file_size_bytes"] > 10000
        assert out_usd.exists() and Usd.Stage.Open(str(out_usd)).GetDefaultPrim().IsValid()
        assert out_bill.exists() and bill_res["overall_passed"] is True

        parsed_bill = json.loads(out_bill.read_text(encoding="utf-8"))
        assert all(v is True for v in parsed_bill["summary"]["checks"].values())

        elapsed_s = time.perf_counter() - t_start
        assert elapsed_s < 90.0
    finally:
        ws.close()
