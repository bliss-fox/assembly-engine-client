"""L3 Unified Two-Stage Verification Engine (FCL/Coal BVH Broadphase + OCCT 7.9 Narrowphase + Whitelist)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any

from OCP.TopoDS import TopoDS_Shape

from ..domain.math3d import Transform3D
from ..domain.scene_graph import AssemblyDocument
from ..kernel.occt_backend import VisualPickingMesh
from ..l2.kinematics_solver import SweepResult
from .broadphase_fcl import CorridorStepHit, FCLBroadphaseEngine
from .narrowphase_occt import NarrowphasePairResult, evaluate_narrowphase_pair


@dataclass
class StaticVerificationReport:
    passed: bool
    broadphase_candidate_count: int
    interference_count: int
    whitelisted_count: int
    touching_count: int
    elapsed_ms: float
    pairs: list[NarrowphasePairResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "broadphase_candidate_count": self.broadphase_candidate_count,
            "interference_count": self.interference_count,
            "whitelisted_count": self.whitelisted_count,
            "touching_count": self.touching_count,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "pairs": [p.to_dict() for p in self.pairs],
        }


@dataclass
class SweptVerificationReport:
    passed: bool
    drive_joint_id: str
    frames_checked: int
    broadphase_candidate_count: int
    interference_count: int
    whitelisted_count: int
    elapsed_ms: float
    pairs: list[NarrowphasePairResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "drive_joint_id": self.drive_joint_id,
            "frames_checked": self.frames_checked,
            "broadphase_candidate_count": self.broadphase_candidate_count,
            "interference_count": self.interference_count,
            "whitelisted_count": self.whitelisted_count,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "pairs": [p.to_dict() for p in self.pairs],
        }


@dataclass
class CorridorReport:
    instance_id: str
    axis_world: tuple[float, float, float]
    retreat_distance_mm: float
    insertable: bool
    elapsed_ms: float
    obstructions: list[CorridorStepHit]

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "axis_world": [round(float(v), 5) for v in self.axis_world],
            "retreat_distance_mm": round(self.retreat_distance_mm, 3),
            "insertable": self.insertable,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "obstructions": [o.to_dict() for o in self.obstructions],
        }


class L3VerificationEngine:
    """Two-stage L3 verification engine: Stage 1 native C++ FCL BVH -> Stage 2 OCCT 7.9 B-Rep + Whitelist."""

    def __init__(self) -> None:
        self.broadphase = FCLBroadphaseEngine()

    def verify_static(
        self,
        doc: AssemblyDocument,
        evaluated_shapes: dict[str, TopoDS_Shape],
        visual_meshes: dict[str, VisualPickingMesh],
        *,
        poses: dict[str, Transform3D] | None = None,
        clearance_eps_mm: float = 0.25,
    ) -> StaticVerificationReport:
        t0 = time.perf_counter()
        pose_map = poses or {iid: inst.transform for iid, inst in doc.instances.items()}
        candidates = self.broadphase.check_static_broadphase(
            doc, visual_meshes, poses=pose_map, clearance_eps_mm=clearance_eps_mm
        )
        results: list[NarrowphasePairResult] = []
        for cand in candidates:
            res = evaluate_narrowphase_pair(
                doc,
                evaluated_shapes,
                pose_map,
                cand.instance_a_id,
                cand.instance_b_id,
            )
            results.append(res)

        results.sort(key=lambda r: (0 if r.is_failure else 1, -r.interference_volume_mm3, r.min_distance_mm))
        int_cnt = sum(1 for r in results if r.status == "interference")
        wl_cnt = sum(1 for r in results if r.status in ("whitelisted_thread", "whitelisted_press_fit"))
        touch_cnt = sum(1 for r in results if r.status == "touching")
        return StaticVerificationReport(
            passed=(int_cnt == 0),
            broadphase_candidate_count=len(candidates),
            interference_count=int_cnt,
            whitelisted_count=wl_cnt,
            touching_count=touch_cnt,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            pairs=results,
        )

    def verify_swept_travel(
        self,
        doc: AssemblyDocument,
        evaluated_shapes: dict[str, TopoDS_Shape],
        visual_meshes: dict[str, VisualPickingMesh],
        sweep: SweepResult,
        *,
        clearance_eps_mm: float = 0.25,
    ) -> SweptVerificationReport:
        t0 = time.perf_counter()
        candidates = self.broadphase.check_swept_broadphase(
            doc, visual_meshes, sweep.frames, clearance_eps_mm=clearance_eps_mm, substeps_per_segment=2
        )
        frame_by_idx = {f.step_index: f for f in sweep.frames}
        results: list[NarrowphasePairResult] = []

        for cand in candidates:
            frame = frame_by_idx.get(cand.frame_index or 0, sweep.frames[0])
            eval_poses = dict(frame.poses)
            if cand.pose_a is not None:
                eval_poses[cand.instance_a_id] = cand.pose_a
            if cand.pose_b is not None:
                eval_poses[cand.instance_b_id] = cand.pose_b
            res = evaluate_narrowphase_pair(
                doc,
                evaluated_shapes,
                eval_poses,
                cand.instance_a_id,
                cand.instance_b_id,
                frame_index=cand.frame_index,
                fraction=cand.fraction,
            )
            results.append(res)

        results.sort(key=lambda r: (0 if r.is_failure else 1, -r.interference_volume_mm3, r.min_distance_mm))
        int_cnt = sum(1 for r in results if r.status == "interference")
        wl_cnt = sum(1 for r in results if r.status in ("whitelisted_thread", "whitelisted_press_fit"))
        return SweptVerificationReport(
            passed=(int_cnt == 0),
            drive_joint_id=sweep.drive_joint_id,
            frames_checked=len(sweep.frames),
            broadphase_candidate_count=len(candidates),
            interference_count=int_cnt,
            whitelisted_count=wl_cnt,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            pairs=results,
        )

    def verify_insertion_corridor(
        self,
        doc: AssemblyDocument,
        evaluated_shapes: dict[str, TopoDS_Shape],
        visual_meshes: dict[str, VisualPickingMesh],
        *,
        instance_id: str,
        axis_world: tuple[float, float, float],
        retreat_distance_mm: float = 80.0,
        steps: int = 24,
        poses: dict[str, Transform3D] | None = None,
    ) -> CorridorReport:
        t0 = time.perf_counter()
        # Exclude auto-fasteners owned by this part (removed before lifting part, or moving with it)
        inst = doc.instances[instance_id]
        defn = doc.definitions[inst.definition_id]
        owned_mod_ids = {m.op_id for m in defn.modifiers}
        ignore_ids = {
            iid
            for iid, other in doc.instances.items()
            if other.owner_modifier_id in owned_mod_ids
        }
        hits = self.broadphase.check_axial_corridor(
            doc,
            visual_meshes,
            instance_id=instance_id,
            axis_world=axis_world,
            retreat_distance_mm=retreat_distance_mm,
            steps=steps,
            poses=poses,
            ignore_instance_ids=ignore_ids,
        )
        return CorridorReport(
            instance_id=instance_id,
            axis_world=axis_world,
            retreat_distance_mm=retreat_distance_mm,
            insertable=(len(hits) == 0),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            obstructions=hits,
        )
