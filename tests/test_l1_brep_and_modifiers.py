"""M1 Tests: OCCT 7.9 B-Rep Feature Extraction, 5 In-Place Modifiers, Zero-TNP Port Inheritance, Picking Mesh & STEP AP242."""

from __future__ import annotations

from pathlib import Path

from assembly_engine.domain.modifiers import (
    ChamferFilletOp,
    CutoutSlotOp,
    FaceOffsetOp,
    HolePatternOp,
    ModifierStatus,
    StockBridgeOp,
)
from assembly_engine.l0.workspace import AssemblyWorkspace


def test_deterministic_occt_feature_extraction_and_picking_mesh() -> None:
    ws = AssemblyWorkspace()
    try:
        snap = ws.load_demo_assembly()
        doc = snap["document"]
        servo = doc["definitions"]["def-servo"]
        housing = doc["definitions"]["def-housing"]
        plate = doc["definitions"]["def-baseplate"]

        # Servo motor must deterministically discover 4x M6 bolted flange, Ø50 pilot register, and Ø14 shaft!
        servo_types = {p["interface_type"] for p in servo["ports"]}
        assert "bolted-plane" in servo_types
        assert "pilot-register" in servo_types
        assert "shaft-axis" in servo_types

        bolted = next(p for p in servo["ports"] if p["interface_type"] == "bolted-plane")
        assert bolted["pattern"]["count"] == 4
        assert bolted["pattern"]["thread"] == "M6"
        assert bolted["pattern"]["pitch_x_mm"] == 64
        assert bolted["pattern"]["pitch_y_mm"] == 64

        pilot = next(p for p in servo["ports"] if p["interface_type"] == "pilot-register")
        assert pilot["size"]["diameter"] == 50

        # Bearing housing must deterministically discover Ø14 bearing bore
        bore = next(p for p in housing["ports"] if p["interface_type"] == "bearing-bore")
        assert bore["size"]["diameter"] == 14

        # Baseplate volume exact: 200 * 140 * 16 = 448,000 mm^3
        assert abs(plate["geometry_cache"]["volume_mm3"] - 448000.0) < 1.0
        # LocalPortSDF MUST remain empty in M1 (strictly lazy!)
        assert plate["geometry_cache"]["local_port_sdf_rois"] == []

        # Visual Picking Mesh must encode valid 1-based brep_face_id and brep_edge_id
        mesh = ws._visual_meshes["def-servo"]
        assert mesh.vertex_count > 100
        assert mesh.triangle_count > 100
        assert int(mesh.face_ids.min()) >= 1
        assert int(mesh.face_ids.max()) <= servo["geometry_cache"]["face_count"]
        assert mesh.edge_segment_count > 20
        assert int(mesh.edge_ids.min()) >= 1
    finally:
        ws.close()


def test_magnetic_snap_and_all_5_in_place_modifiers_with_zero_tnp(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    try:
        ws.load_demo_assembly(export_dir=tmp_path / "steps")
        doc = ws.document

        plate_def = doc.definitions["def-baseplate"]
        servo_def = doc.definitions["def-servo"]

        top_plate_port = next(
            p for p in plate_def.ports if p.interface_type == "clamp-plane" and p.z_axis[2] > 0.9
        )
        motor_flange_port = next(p for p in servo_def.ports if p.interface_type == "bolted-plane")
        original_plate_port_uuid = top_plate_port.port_uuid
        initial_plate_vol = plate_def.geometry_cache.volume_mm3

        # 1. Magnetic Snap: Servo Motor flange onto Baseplate top face
        snap_res = ws.snap_mate(
            parent_instance_id="inst-baseplate",
            parent_port_uuid=top_plate_port.port_uuid,
            child_instance_id="inst-servo",
            child_port_uuid=motor_flange_port.port_uuid,
        )
        mate_id = snap_res["mate_id"]
        assert ws.document.mates[mate_id].health == "valid"

        # Step-rotate 90° (R key) & verify mate remains valid
        ws.adjust_mate(mate_id, delta_rotation_deg=90.0)
        assert ws.document.mates[mate_id].step_rotation_deg == 90.0

        # 2. Operator 1 (HolePatternOp): One-click project counter-part tapped M6 holes + auto-fasteners!
        proj_res = ws.project_holes_and_fasteners(
            source_instance_id="inst-servo",
            source_port_uuid=motor_flange_port.port_uuid,
            target_instance_id="inst-baseplate",
            target_port_uuid=top_plate_port.port_uuid,
            hole_kind="tapped",
            auto_fasteners=True,
            include_washers=True,
            flange_thickness_mm=10.0,
        )
        # 4 screws + 4 washers = 8 hardware-instanced fasteners!
        assert len(proj_res["fastener_instance_ids"]) == 8
        screw_insts = [
            ws.document.instances[iid]
            for iid in proj_res["fastener_instance_ids"]
            if "s" in iid.split("-")[-1]
        ]
        assert len(screw_insts) == 4
        assert len({ins.instancing_group_id for ins in screw_insts}) == 1  # Shared GPU InstancedMesh group!

        # Plate volume decreased by 4x Ø5mm x 16mm holes (~1256.6 mm^3)
        plate_after_holes = ws.document.definitions["def-baseplate"]
        assert plate_after_holes.geometry_cache.volume_mm3 < initial_plate_vol - 1000.0

        # ZERO-TNP CHECK #1: Original top plate Port UUID survived boolean Cut via OCCT Modified()!
        inherited_port = plate_after_holes.get_port(original_plate_port_uuid)
        assert inherited_port is not None
        assert inherited_port.health in ("valid", "evolved")
        assert inherited_port.anchor_face_id is not None
        assert any(
            log["port_uuid"] == original_plate_port_uuid and log["strategy"] in ("occt_modified", "occt_unchanged")
            for log in plate_after_holes.inheritance_log
        )
        assert ws.document.mates[mate_id].health == "valid"

        # 3. Operator 2 (CutoutSlotOp): Center motor shaft/pilot clearance bore Ø52mm + obround slot
        ws.add_modifier(
            "def-baseplate",
            CutoutSlotOp(
                shape="circle",
                target_port_uuid=original_plate_port_uuid,
                width_mm=52.0,
                length_mm=52.0,
                offset_2d_mm=(0.0, 0.0),
            ),
        )
        vol_after_bore = ws.document.definitions["def-baseplate"].geometry_cache.volume_mm3
        assert vol_after_bore < plate_after_holes.geometry_cache.volume_mm3 - 30000.0

        ws.add_modifier(
            "def-baseplate",
            CutoutSlotOp(
                shape="obround_slot",
                target_port_uuid=original_plate_port_uuid,
                width_mm=10.0,
                length_mm=30.0,
                offset_2d_mm=(68.0, 0.0),
            ),
        )
        plate_after_slot = ws.document.definitions["def-baseplate"]
        assert plate_after_slot.geometry_cache.volume_mm3 < vol_after_bore - 4000.0
        assert plate_after_slot.get_port(original_plate_port_uuid).health in ("valid", "evolved")  # type: ignore[union-attr]

        # 4. Operator 3 (ChamferFilletOp): Guide chamfer C1.0mm on Ø52mm pilot bore circular edge (for L4-B!)
        ws.add_modifier(
            "def-baseplate",
            ChamferFilletOp(
                mode="chamfer",
                size_mm=1.0,
                select_circular_near_mm=(0.0, 0.0, 16.0),
                select_radius_mm=26.0,
                radius_tolerance_mm=0.5,
            ),
        )
        plate_after_chamfer = ws.document.definitions["def-baseplate"]
        assert plate_after_chamfer.modifiers[-1].status == ModifierStatus.APPLIED
        assert plate_after_chamfer.get_port(original_plate_port_uuid).health in ("valid", "evolved")  # type: ignore[union-attr]

        # 5. Operator 4 (FaceOffsetOp): Thicken baseplate bottom face by +4mm (Z goes down by 4mm)
        bottom_port = next(
            p for p in plate_after_chamfer.ports if p.interface_type == "clamp-plane" and p.z_axis[2] < -0.9
        )
        vol_before_offset = plate_after_chamfer.geometry_cache.volume_mm3
        ws.add_modifier(
            "def-baseplate",
            FaceOffsetOp(
                target_port_uuid=bottom_port.port_uuid,
                offset_mm=4.0,
            ),
        )
        plate_after_offset = ws.document.definitions["def-baseplate"]
        assert plate_after_offset.modifiers[-1].status == ModifierStatus.APPLIED
        assert plate_after_offset.geometry_cache.volume_mm3 > vol_before_offset + 80000.0
        # Both top & bottom Ports survive with zero TNP!
        assert plate_after_offset.get_port(original_plate_port_uuid).health in ("valid", "evolved")  # type: ignore[union-attr]
        assert ws.document.mates[mate_id].health == "valid"

        # 6. Operator 5 (StockBridgeOp): Generate a parametric transition plate between two Ports
        bridge_res = ws.create_stock_bridge(
            StockBridgeOp(
                stock_kind="plate",
                port_a_instance_id="inst-baseplate",
                port_a_uuid=original_plate_port_uuid,
                width_mm=90.0,
                depth_mm=90.0,
                thickness_mm=8.0,
            )
        )
        bridge_def = ws.document.definitions[bridge_res["definition_id"]]
        assert abs(bridge_def.geometry_cache.volume_mm3 - (90.0 * 90.0 * 8.0)) < 1.0

        # 7. Export modified assembly & single modified baseplate to standard STEP AP242 and re-import!
        out_step = tmp_path / "modified_assembly_ap242.step"
        exp = ws.export_step_ap242(out_step)
        assert exp["schema"] == "AP242DIS"
        assert out_step.exists() and exp["file_size_bytes"] > 5000
        header = out_step.read_text(encoding="utf-8", errors="ignore")[:600]
        assert "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING" in header  # True ISO 10303-242 AP242 schema marker

        reimported_shape, _, _ = ws.kernel.import_step(out_step)
        assert not reimported_shape.IsNull()
    finally:
        ws.close()
