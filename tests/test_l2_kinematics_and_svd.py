"""M2 Tests: L2 QR/SVD Virtual Constraint Reduction, Over-Constraint Localization, Phase Couplings, Centering & Drag."""

from __future__ import annotations

import math

from assembly_engine.domain.kinematics import KinematicJoint
from assembly_engine.domain.math3d import Transform3D
from assembly_engine.domain.ports import PortDatum
from assembly_engine.domain.scene_graph import (
    AssemblyDocument,
    PartDefinition,
    PartInstance,
    SourceAssetRef,
)
from assembly_engine.l0.workspace import AssemblyWorkspace
from assembly_engine.l2.kinematics_solver import solve_mechanism


def test_dual_rail_4_carriage_virtual_constraints_and_phase_couplings() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)

        # Solve at s = 0 mm -> inspect QR/SVD virtual constraint reduction
        r0 = ws.solve_kinematics(drive_targets={"jnt-rail-L1": 0.0})["solve"]
        assert r0["converged"] is True
        assert r0["status"] == "solved"
        assert r0["max_residual_mm"] < 1e-4

        red = r0["reduction"]
        assert red["is_consistent"] is True
        assert red["overconstraint_conflict_count"] == 0
        # 4 parallel prismatic rails = 20 eqs on gantry (15 redundant virtual equations!)
        assert red["virtual_redundant_count"] == 15
        # Entire coupled gantry + ballscrew + motor pulley has exact 1 free DOF!
        assert red["actual_dof"] == 1

        # Sweep 0 -> 100mm across 11 steps: verify continuous multi-turn ballscrew (lead=10mm) & 2:1 belt phase!
        sweep = ws.sweep_kinematics(drive_joint_id="jnt-rail-L1", steps=11, range_min=0.0, range_max=100.0)["sweep"]
        assert sweep["all_converged"] is True
        assert sweep["virtual_redundant_count"] == 15
        assert sweep["actual_dof_free"] == 1

        mid = sweep["frames"][5]  # s = 50.0 mm -> 5 rev screw = 1800 deg, 10 rev motor = 3600 deg
        assert abs(mid["joint_coordinates"]["jnt-rail-L1"] - 50.0) < 1e-3
        assert abs(mid["joint_coordinates"]["jnt-screw-rev"] - 1800.0) < 0.2
        assert abs(mid["joint_coordinates"]["jnt-motor-rev"] - 3600.0) < 0.4

        end = sweep["frames"][10]  # s = 100.0 mm -> 10 rev screw = 3600 deg, 20 rev motor = 7200 deg
        assert abs(end["joint_coordinates"]["jnt-rail-L1"] - 100.0) < 1e-3
        assert abs(end["joint_coordinates"]["jnt-screw-rev"] - 3600.0) < 0.3
        assert abs(end["joint_coordinates"]["jnt-motor-rev"] - 7200.0) < 0.6

        # Apply frame 10 and verify auto-fasteners moved rigidly with gantry bridge!
        ws.apply_sweep_frame(10)
        bridge_x = ws.document.instances["inst-gantry-bridge"].transform.translation_mm[0]
        assert abs(bridge_x - 145.0) < 1e-2  # initial X=45 + 100mm travel
        screw_fasteners = [
            inst for inst in ws.document.instances.values() if inst.owner_modifier_id is not None
        ]
        assert len(screw_fasteners) == 4
        # Screws were at local X = ±22mm -> world X should be 145 ± 22 = 123 or 167 mm!
        xs = sorted(round(ins.transform.translation_mm[0], 1) for ins in screw_fasteners)
        assert xs == [123.0, 123.0, 167.0, 167.0]

        # Command beyond hard stroke limit [0, 110mm] -> clamped cleanly at 110.0mm!
        r_lim = ws.solve_kinematics(drive_targets={"jnt-rail-L1": 165.0})["solve"]
        assert r_lim["status"] == "limit_clamped"
        assert abs(r_lim["joint_coordinates"]["jnt-rail-L1"] - 110.0) < 1e-3
        assert any(h["bound"] == "max" and h["clamped_to"] == 110.0 for h in r_lim["hard_limit_hits"])
    finally:
        ws.close()


def test_overconstraint_conflict_localization_on_skewed_rail() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)

        # Misalign 4th rail port R2 laterally by +3.0 mm (contradictory geometric over-constraint!)
        base_def = ws.document.definitions["def-gantry-base"]
        r2_port = base_def.get_port("port-base-rail-R2")
        assert r2_port is not None
        ox, oy, oz = r2_port.origin_mm
        r2_port.origin_mm = (ox, oy + 3.0, oz)

        res = ws.solve_kinematics(drive_targets={"jnt-rail-L1": 20.0})["solve"]
        assert res["converged"] is False
        assert res["status"] == "overconstrained_conflict"
        red = res["reduction"]
        assert red["is_consistent"] is False
        assert red["overconstraint_conflict_count"] >= 1

        # Exact conflict localization must identify base <-> bridge and rail joints!
        all_involved_joints = {
            cid for c in red["overconstraint_conflicts"] for cid in c["involved_constraint_ids"]
        }
        all_pairs = {
            tuple(pair) for c in red["overconstraint_conflicts"] for pair in c["involved_part_pairs"]
        }
        assert "jnt-rail-R2" in all_involved_joints
        assert ("inst-gantry-base", "inst-gantry-bridge") in all_pairs
        assert max(c["residual_mm"] for c in red["overconstraint_conflicts"]) > 1.0
    finally:
        ws.close()


def test_interactive_viewport_drag_projects_onto_1dof_manifold() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)
        ws.solve_kinematics(drive_targets={"jnt-rail-L1": 10.0})

        # User drags gantry bridge in 3D with huge off-axis mouse drift (X=95, Y=+40, Z=+35)
        drag = ws.drag_kinematics(
            instance_id="inst-gantry-bridge",
            target_translation_mm=(95.0, 40.0, 35.0),
        )["drag"]
        assert drag["solve"]["converged"] is True
        ax, ay, az = drag["achieved_position_mm"]
        # Bridge slides smoothly to X=95 (s=50mm) while staying strictly locked on Y=0, Z=0 rail!
        assert abs(ax - 95.0) < 0.2
        assert abs(ay) < 1e-3
        assert abs(az) < 1e-3
        # Coupled ballscrew rotated by ~50/10 * 360 = 1800 deg!
        assert abs(drag["solve"]["joint_coordinates"]["jnt-screw-rev"] - 1800.0) < 2.0
    finally:
        ws.close()


def test_three_marker_symmetric_centering_joint_purified_from_ondsel() -> None:
    """Verify purified 3-marker CenteringConstraint: dot(nC, pA - pC) + dot(nC, pB - pC) = 0."""
    doc = AssemblyDocument(name="Symmetric Gripper Centering Test")

    def _make_part(did: str, iid: str, x_pos: float, fixed: bool) -> str:
        p = PortDatum.create(
            port_uuid=f"p-{iid}",
            name=f"Axis {iid}",
            interface_type="rail-carriage",
            origin_mm=(0.0, 0.0, 0.0),
            x_axis=(0.0, 1.0, 0.0),
            z_axis=(1.0, 0.0, 0.0),
            size={"rail_width": 10},
        )
        doc.definitions[did] = PartDefinition(
            definition_id=did,
            name=iid,
            source=SourceAssetRef(kind="parametric_stock"),
            ports=[p],
        )
        doc.instances[iid] = PartInstance(
            instance_id=iid,
            definition_id=did,
            name=iid,
            transform=Transform3D((x_pos, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)),
            fixed=fixed,
        )
        return p.port_uuid

    p_base = _make_part("d-base", "base", 0.0, True)
    p_left = _make_part("d-left", "jaw_left", -15.0, False)
    p_right = _make_part("d-right", "jaw_right", 15.0, False)

    j_left = KinematicJoint.create(
        joint_id="j-left",
        joint_type="prismatic",
        parent_instance_id="base",
        parent_port_uuid=p_base,
        child_instance_id="jaw_left",
        child_port_uuid=p_left,
        limit_min=-50.0,
        limit_max=-5.0,
        is_driven=True,
    )
    j_right = KinematicJoint.create(
        joint_id="j-right",
        joint_type="prismatic",
        parent_instance_id="base",
        parent_port_uuid=p_base,
        child_instance_id="jaw_right",
        child_port_uuid=p_right,
        limit_min=5.0,
        limit_max=50.0,
    )
    j_center = KinematicJoint.create(
        joint_id="j-center",
        joint_type="centering",
        parent_instance_id="jaw_left",
        parent_port_uuid=p_left,
        child_instance_id="jaw_right",
        child_port_uuid=p_right,
        center_instance_id="base",
        center_port_uuid=p_base,
        axial_offset_mm=0.0,
    )
    doc.kinematic_joints = {j.joint_id: j for j in (j_left, j_right, j_center)}

    # Drive left jaw to -32.5 mm -> symmetric centering forces right jaw to +32.5 mm!
    res = solve_mechanism(doc, drive_targets={"j-left": -32.5})
    assert res.converged is True
    assert res.reduction.actual_dof == 1  # 2 prismatic jaws - 1 centering constraint = 1 DOF!
    assert abs(res.poses["jaw_left"].translation_mm[0] - (-32.5)) < 1e-4
    assert abs(res.poses["jaw_right"].translation_mm[0] - 32.5) < 1e-4
