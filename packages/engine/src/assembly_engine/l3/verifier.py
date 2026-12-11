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
            doc, visual_meshes, sweep.frames, clearance_eps_mm=clearance_eps_mm, substeps_per_segment=3
        )
        frame_by_idx = {f.step_index: f for f in sweep.frames}
        severity_rank = {
            "interference": 4,
            "whitelisted_thread": 3,
            "whitelisted_press_fit": 3,
            "touching": 2,
            "clear": 1,
        }
        worst_by_pair: dict[tuple[str, str], NarrowphasePairResult] = {}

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
            pair = (res.instance_a_id, res.instance_b_id)
            prev = worst_by_pair.get(pair)
            if prev is None:
                worst_by_pair[pair] = res
            else:
                r_new = (severity_rank.get(res.status, 0), res.interference_volume_mm3, -res.min_distance_mm)
                r_old = (severity_rank.get(prev.status, 0), prev.interference_volume_mm3, -prev.min_distance_mm)
                if r_new > r_old:
                    worst_by_pair[pair] = res

        results = sorted(
            worst_by_pair.values(),
            key=lambda r: (0 if r.is_failure else 1, -r.interference_volume_mm3, r.min_distance_mm),
        )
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
            if other.owner_instance_id == instance_id
            or (other.owner_instance_id is None and other.owner_modifier_id in owned_mod_ids)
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
        # Stage 2 OCCT B-Rep confirmation on FCL corridor hits to eliminate tessellation false positives!
        import numpy as np
        from ..domain.math3d import unit_vec3

        pose_map = dict(poses or {iid: ins.transform for iid, ins in doc.instances.items()})
        base_tf = pose_map[instance_id]
        u_axis = unit_vec3(axis_world)
        confirmed_by_blocker: dict[str, CorridorStepHit] = {}
        for h in hits:
            if h.blocking_instance_id in confirmed_by_blocker:
                # Representative hits are sorted by ascending distance; earliest confirmed hit wins!
                continue
            shifted_p = np.asarray(base_tf.translation_mm, dtype=np.float64) + h.distance_along_axis_mm * u_axis
            shifted_tf = Transform3D(
                translation_mm=(float(shifted_p[0]), float(shifted_p[1]), float(shifted_p[2])),
                quaternion_xyzw=base_tf.quaternion_xyzw,
            )
            step_poses = dict(pose_map)
            step_poses[instance_id] = shifted_tf
            narrow = evaluate_narrowphase_pair(
                doc,
                evaluated_shapes,
                step_poses,
                instance_id,
                h.blocking_instance_id,
            )
            if narrow.status == "interference":
                confirmed_by_blocker[h.blocking_instance_id] = CorridorStepHit(
                    distance_along_axis_mm=h.distance_along_axis_mm,
                    blocking_instance_id=h.blocking_instance_id,
                    bvh_distance_mm=narrow.min_distance_mm,
                    witness_point_mm=narrow.witness_point_a_mm or h.witness_point_mm,
                )
        confirmed_hits = sorted(
            confirmed_by_blocker.values(),
            key=lambda x: (x.distance_along_axis_mm, x.blocking_instance_id),
        )
        return CorridorReport(
            instance_id=instance_id,
            axis_world=axis_world,
            retreat_distance_mm=retreat_distance_mm,
            insertable=(len(confirmed_hits) == 0),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            obstructions=confirmed_hits,
        )
