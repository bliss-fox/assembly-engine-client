"""M1 Tests: L0 STM Atomic Transactions, Rollback, Undo/Redo, Crash Recovery & External STEP Hot-Reload."""

from __future__ import annotations

from pathlib import Path

import pytest

from assembly_engine.domain.math3d import Transform3D
from assembly_engine.domain.modifiers import CutoutSlotOp, HolePatternOp, ModifierStatus
from assembly_engine.l0.workspace import AssemblyWorkspace


def test_stm_atomic_rollback_undo_redo_and_crash_recovery(tmp_path: Path) -> None:
    ckpt = tmp_path / "stm_checkpoint.json"
    step_dir = tmp_path / "steps"
    ws = AssemblyWorkspace(checkpoint_path=ckpt)
    try:
        ws.load_demo_assembly(export_dir=step_dir)
        rev_after_load = ws.document.revision
        plate = ws.document.definitions["def-baseplate"]
        top_port = next(p for p in plate.ports if p.z_axis[2] > 0.9)

        # Valid transaction commits
        ws.add_modifier(
            "def-baseplate",
            HolePatternOp(
                target_port_uuid=top_port.port_uuid,
                positions_2d_mm=[(-20.0, 0.0), (20.0, 0.0)],
                hole_kind="tapped",
                thread_spec="M6",
                diameter_mm=5.0,
            ),
        )
        rev_after_mod = ws.document.revision
        assert rev_after_mod == rev_after_load + 1
        assert len(ws.document.definitions["def-baseplate"].modifiers) == 1

        # Failing transaction MUST roll back atomically (zero partial mutation!)
        with pytest.raises(ValueError):
            ws.snap_mate(
                parent_instance_id="inst-baseplate",
                parent_port_uuid=top_port.port_uuid,
                child_instance_id="inst-shaft",
                child_port_uuid=ws.document.definitions["def-shaft"].ports[0].port_uuid,
            )
        assert ws.document.revision == rev_after_mod
        assert len(ws.document.mates) == 0

        # Multi-step Undo & Redo
        ws.undo()
        assert len(ws.document.definitions["def-baseplate"].modifiers) == 0
        ws.redo()
        assert len(ws.document.definitions["def-baseplate"].modifiers) == 1
        vol_before_crash = ws.document.definitions["def-baseplate"].geometry_cache.volume_mm3
    finally:
        ws.close()

    # Simulate sidecar crash & cold restart into brand-new AssemblyWorkspace -> recovers exact STM state!
    ws2 = AssemblyWorkspace(checkpoint_path=ckpt)
    try:
        assert ws2.recover_from_checkpoint() is True
        assert ws2.document.revision == rev_after_mod
        assert len(ws2.document.definitions["def-baseplate"].modifiers) == 1
        assert abs(ws2.document.definitions["def-baseplate"].geometry_cache.volume_mm3 - vol_before_crash) < 1.0
    finally:
        ws2.close()


def test_external_step_hot_reload_replays_modifier_stack(tmp_path: Path) -> None:
    ws = AssemblyWorkspace(checkpoint_path=tmp_path / "ckpt.json")
    try:
        # 1. Create external STEP plate 160x120x14mm on disk and import non-destructively
        ext_step = tmp_path / "adapter_plate.step"
        plate_v1 = ws.kernel.make_plate_stock(160.0, 120.0, 14.0)
        ws.kernel.export_step_ap242([(plate_v1, Transform3D())], ext_step)

        imp = ws.import_step_part(ext_step, name="Adapter Plate", fixed=True)
        def_id = imp["definition_id"]
        defn = ws.document.definitions[def_id]
        top_port = next(p for p in defn.ports if p.z_axis[2] > 0.9)
        top_uuid = top_port.port_uuid

        # 2. Add two non-destructive modifiers: 4x M6 holes + center Ø30 clearance cutout
        ws.add_modifier(
            def_id,
            HolePatternOp(
                target_port_uuid=top_uuid,
                positions_2d_mm=[(-30.0, -30.0), (-30.0, 30.0), (30.0, -30.0), (30.0, 30.0)],
                hole_kind="tapped",
                thread_spec="M6",
                diameter_mm=5.0,
            ),
        )
        ws.add_modifier(
            def_id,
            CutoutSlotOp(
                shape="circle",
                target_port_uuid=top_uuid,
                width_mm=30.0,
                length_mm=30.0,
            ),
        )
        vol_v1 = ws.document.definitions[def_id].geometry_cache.volume_mm3
        # Expected ~ 160*120*14 - (4 * pi * 2.5^2 + pi * 15^2) * 14 = 268800 - 10995.6 = 257804 mm^3
        assert 256000.0 < vol_v1 < 259500.0

        # 3. External CAD modifies the plate STEP on disk: enlarges to 180x130x14mm!
        plate_v2 = ws.kernel.make_plate_stock(180.0, 130.0, 14.0)
        ws.kernel.export_step_ap242([(plate_v2, Transform3D())], ext_step)

        # 4. Hot-reload! Engine detects SHA256 change, reloads STEP, preserves Port UUID, and replays Modifier Stack!
        res = ws.hot_reload_step(def_id)
        assert len(res["reloaded"]) == 1
        assert res["reloaded"][0]["status"] == "reloaded"

        updated = ws.document.definitions[def_id]
        assert all(m.status == ModifierStatus.APPLIED for m in updated.modifiers)
        rebound_port = updated.get_port(top_uuid)
        assert rebound_port is not None and rebound_port.health in ("valid", "evolved")
        # Expected new volume ~ 180*130*14 - 10995.6 = 316604 mm^3
        assert 314000.0 < updated.geometry_cache.volume_mm3 < 319000.0

        # 5. External CAD breaks geometry radically (replaces plate with tiny cylinder rotated away) -> explicit warning!
        broken_v3 = ws.kernel.make_bushing_stock(10.0, 4.0, 4.0)
        ws.kernel.export_step_ap242([(broken_v3, Transform3D())], ext_step)
        res_broken = ws.hot_reload_step(def_id)
        assert res_broken["reloaded"][0]["status"] == "warning"
        assert len(res_broken["reloaded"][0]["warnings"]) >= 1
    finally:
        ws.close()
