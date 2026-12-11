"""M2 Tests: L3 Two-Stage FCL/Coal BVH + OCCT Exact B-Rep Interference, Thread/Press-Fit Whitelist, Swept Envelope & Axial Corridor."""

from __future__ import annotations

from assembly_engine.domain.kinematics import InterferenceWhitelistEntry
from assembly_engine.domain.math3d import Transform3D
from assembly_engine.l0.workspace import AssemblyWorkspace


def test_l3_static_and_exact_nominal_thread_whitelist_plus_negative_head_crash() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)

        # 1. Clean seated M6 screws in tapped M6 holes: FCL catches overlap -> OCCT certifies exact annular thread zone!
        rep = ws.verify_l3_static()["static_report"]
        assert rep["passed"] is True
        assert rep["interference_count"] == 0
        assert rep["whitelisted_count"] == 4  # All 4 M6 screws certified as whitelisted_thread!

        wl_pairs = [p for p in rep["pairs"] if p["status"] == "whitelisted_thread"]
        assert len(wl_pairs) == 4
        for p in wl_pairs:
            assert p["interference_volume_mm3"] > 20.0
            assert p["outside_whitelist_volume_mm3"] < 0.2
            assert "M6" in p["whitelist_reason"]

        # 2. Negative safety check: sink one M6 screw 5mm too deep so its socket head crashes into the gantry saddle!
        screw_id = next(
            iid for iid, inst in ws.document.instances.items() if inst.owner_modifier_id is not None
        )
        old_tf = ws.document.instances[screw_id].transform
        tx, ty, tz = old_tf.translation_mm
        ws.document.instances[screw_id].transform = Transform3D(
            (tx, ty, tz - 5.0), old_tf.quaternion_xyzw
        )

        rep_crash = ws.verify_l3_static()["static_report"]
        assert rep_crash["passed"] is False
        assert rep_crash["interference_count"] == 1
        bad = next(p for p in rep_crash["pairs"] if p["status"] == "interference")
        assert screw_id in (bad["instance_a_id"], bad["instance_b_id"])
        assert bad["outside_whitelist_volume_mm3"] > 50.0  # Screw head volume outside thread annulus!
    finally:
        ws.close()


def test_l3_swept_travel_envelope_collision_and_press_fit_whitelist() -> None:
    ws = AssemblyWorkspace()
    try:
        # 1. Clean gantry travel 0% -> 100% (obstacle hidden): ZERO failures!
        ws.load_m2_gantry_demo(include_obstacle=False)
        clean = ws.verify_l3_swept(drive_joint_id="jnt-rail-L1", steps=15)["swept_report"]
        assert clean["passed"] is True
        assert clean["interference_count"] == 0
        assert clean["whitelisted_count"] == 4

        # 2. Reveal obstacle bracket at X=148mm (clear at s=0mm, collides mid-travel!)
        ws.toggle_instance_visibility("inst-obstacle", True)
        ws.solve_kinematics(drive_targets={"jnt-rail-L1": 0.0})

        # Static check at s=0mm is still clean (bridge is at X=45mm, obstacle at X=148mm)
        static_at_zero = ws.verify_l3_static()["static_report"]
        assert static_at_zero["passed"] is True

        # Full 0% -> 100% swept envelope check MUST catch the mid-stroke collision!
        swept_hit = ws.verify_l3_swept(drive_joint_id="jnt-rail-L1", steps=15)["swept_report"]
        assert swept_hit["passed"] is False
        assert swept_hit["interference_count"] >= 1
        hit = next(
            p
            for p in swept_hit["pairs"]
            if p["status"] == "interference"
            and {"inst-gantry-bridge", "inst-obstacle"} == {p["instance_a_id"], p["instance_b_id"]}
        )
        assert hit["interference_volume_mm3"] > 1000.0
        assert hit["fraction"] is not None and 0.4 <= hit["fraction"] <= 1.0

        # 3. Verify explicit design press-fit whitelist behavior on a small intentional overlap
        # Sink obstacle by 0.25mm into bed (14 * 28 * 0.25 = 98 mm^3 overlap)
        ws.move_instance("inst-obstacle", Transform3D((148.0, 32.0, 13.75), (0.0, 0.0, 0.0, 1.0)))
        before_wl = ws.verify_l3_static()["static_report"]
        assert before_wl["passed"] is False

        # Declare press-fit whitelist with budget 150 mm^3 (98 mm^3 <= 150 mm^3)
        ws.add_interference_whitelist(
            InterferenceWhitelistEntry.create(
                instance_a_id="inst-gantry-base",
                instance_b_id="inst-obstacle",
                kind="press_fit",
                max_volume_mm3=150.0,
                fit_grade="H7/p6",
            )
        )
        after_wl = ws.verify_l3_static()["static_report"]
        assert after_wl["passed"] is True
        assert any(p["status"] == "whitelisted_press_fit" for p in after_wl["pairs"])
    finally:
        ws.close()


def test_l3_axial_insertion_corridor_clear_and_blocked() -> None:
    ws = AssemblyWorkspace()
    try:
        ws.load_m2_gantry_demo(include_obstacle=False)

        # 1. REAL PHYSICAL CHECK: Trying to lift closed-nut Gantry Bridge straight up +Z while
        # the solid ballscrew shaft is still inside its nut bore MUST detect obstruction by inst-ballscrew!
        blocked_by_screw = ws.verify_l3_corridor(
            instance_id="inst-gantry-bridge",
            axis_world=(0.0, 0.0, 1.0),
            retreat_distance_mm=80.0,
            steps=24,
        )["corridor_report"]
        assert blocked_by_screw["insertable"] is False
        assert blocked_by_screw["obstructions"][0]["blocking_instance_id"] == "inst-ballscrew"

        # 2. Once the ballscrew is withdrawn/removed, lifting Gantry Bridge along +Z IS completely clear!
        ws.toggle_instance_visibility("inst-ballscrew", False)
        clear_corridor = ws.verify_l3_corridor(
            instance_id="inst-gantry-bridge",
            axis_world=(0.0, 0.0, 1.0),
            retreat_distance_mm=80.0,
            steps=20,
        )["corridor_report"]
        assert clear_corridor["insertable"] is True
        assert len(clear_corridor["obstructions"]) == 0

        # 3. Place overhead blocking bracket directly above gantry bridge at Z = 72mm!
        ws.toggle_instance_visibility("inst-obstacle", True)
        ws.move_instance("inst-obstacle", Transform3D((45.0, 32.0, 72.0), (0.0, 0.0, 0.0, 1.0)))

        blocked_corridor = ws.verify_l3_corridor(
            instance_id="inst-gantry-bridge",
            axis_world=(0.0, 0.0, 1.0),
            retreat_distance_mm=80.0,
            steps=24,
        )["corridor_report"]
        assert blocked_corridor["insertable"] is False
        assert len(blocked_corridor["obstructions"]) >= 1
        blocker = blocked_corridor["obstructions"][0]
        assert blocker["blocking_instance_id"] == "inst-obstacle"
        # Saddle top is at Z=48, obstacle bottom at Z=72 -> hits around ~24mm lift!
        assert 20.0 <= blocker["distance_along_axis_mm"] <= 35.0
    finally:
        ws.close()
