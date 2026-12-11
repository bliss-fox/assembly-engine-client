"""L3 Stage 1: Native C++ FCL/Coal BVH Broadphase, Full-Travel Swept Envelope & Axial Insertion Corridor."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import fcl
import numpy as np

from ..domain.math3d import Transform3D, mat3_to_quat_xyzw, unit_vec3
from ..domain.scene_graph import AssemblyDocument
from ..kernel.occt_backend import VisualPickingMesh
from ..l2.kinematics_solver import SweepFrame


@dataclass(frozen=True)
class BroadphaseCandidate:
    instance_a_id: str
    instance_b_id: str
    bvh_colliding: bool
    bvh_distance_mm: float
    nearest_point_a_mm: tuple[float, float, float] | None = None
    nearest_point_b_mm: tuple[float, float, float] | None = None
    frame_index: int | None = None
    fraction: float | None = None
    pose_a: Transform3D | None = None
    pose_b: Transform3D | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_a_id": self.instance_a_id,
            "instance_b_id": self.instance_b_id,
            "bvh_colliding": self.bvh_colliding,
            "bvh_distance_mm": round(self.bvh_distance_mm, 4),
            "nearest_point_a_mm": [round(v, 3) for v in self.nearest_point_a_mm] if self.nearest_point_a_mm else None,
            "nearest_point_b_mm": [round(v, 3) for v in self.nearest_point_b_mm] if self.nearest_point_b_mm else None,
            "frame_index": self.frame_index,
            "fraction": round(self.fraction, 4) if self.fraction is not None else None,
        }


@dataclass(frozen=True)
class CorridorStepHit:
    distance_along_axis_mm: float
    blocking_instance_id: str
    bvh_distance_mm: float
    witness_point_mm: tuple[float, float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "distance_along_axis_mm": round(self.distance_along_axis_mm, 3),
            "blocking_instance_id": self.blocking_instance_id,
            "bvh_distance_mm": round(self.bvh_distance_mm, 4),
            "witness_point_mm": [round(v, 3) for v in self.witness_point_mm] if self.witness_point_mm else None,
        }


def _fcl_transform_from_tf3d(tf: Transform3D) -> fcl.Transform:
    rot = tf.rotation_matrix().astype(np.float64)
    trans = np.asarray(tf.translation_mm, dtype=np.float64)
    return fcl.Transform(rot, trans)


def _interpolate_transform(tf0: Transform3D, tf1: Transform3D, alpha: float) -> Transform3D:
    p0 = np.asarray(tf0.translation_mm, dtype=np.float64)
    p1 = np.asarray(tf1.translation_mm, dtype=np.float64)
    p = (1.0 - alpha) * p0 + alpha * p1
    q0 = np.asarray(tf0.quaternion_xyzw, dtype=np.float64)
    q1 = np.asarray(tf1.quaternion_xyzw, dtype=np.float64)
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    q = (1.0 - alpha) * q0 + alpha * q1
    n = float(np.linalg.norm(q))
    q = q / max(n, 1e-12)
    return Transform3D(
        translation_mm=(float(p[0]), float(p[1]), float(p[2])),
        quaternion_xyzw=(float(q[0]), float(q[1]), float(q[2]), float(q[3])),
    )


class FCLBroadphaseEngine:
    """Caches native C++ FCL BVHModel triangle hierarchies per PartDefinition for microsecond L3 queries."""

    def __init__(self) -> None:
        self._bvh_cache: dict[tuple[str, int], fcl.BVHModel] = {}

    def get_bvh_model(
        self,
        definition_id: str,
        shape_revision: int,
        mesh: VisualPickingMesh,
    ) -> fcl.BVHModel:
        key = (definition_id, shape_revision)
        cached = self._bvh_cache.get(key)
        if cached is not None:
            return cached
        # Evict older revisions of same definition
        for old_key in [k for k in self._bvh_cache if k[0] == definition_id]:
            self._bvh_cache.pop(old_key, None)

        verts = np.ascontiguousarray(mesh.positions, dtype=np.float64)
        tris = np.ascontiguousarray(mesh.indices.reshape(-1, 3), dtype=np.int32)
        bvh = fcl.BVHModel()
        bvh.beginModel(int(tris.shape[0]), int(verts.shape[0]))
        bvh.addSubModel(verts, tris)
        bvh.endModel()
        self._bvh_cache[key] = bvh
        return bvh

    def _build_collision_objects(
        self,
        doc: AssemblyDocument,
        visual_meshes: dict[str, VisualPickingMesh],
        poses: dict[str, Transform3D],
    ) -> dict[str, fcl.CollisionObject]:
        objs: dict[str, fcl.CollisionObject] = {}
        for iid, inst in doc.instances.items():
            if not inst.visible:
                continue
            defn = doc.definitions.get(inst.definition_id)
            mesh = visual_meshes.get(inst.definition_id)
            if defn is None or mesh is None or mesh.triangle_count == 0:
                continue
            bvh = self.get_bvh_model(
                inst.definition_id, defn.geometry_cache.shape_revision, mesh
            )
            tf = poses.get(iid, inst.transform)
            objs[iid] = fcl.CollisionObject(bvh, _fcl_transform_from_tf3d(tf))
        return objs

    def check_static_broadphase(
        self,
        doc: AssemblyDocument,
        visual_meshes: dict[str, VisualPickingMesh],
        *,
        poses: dict[str, Transform3D] | None = None,
        clearance_eps_mm: float = 0.25,
    ) -> list[BroadphaseCandidate]:
        """Find all visible instance pairs within `clearance_eps_mm` (or colliding) via native FCL BVH."""
        pose_map = poses or {iid: inst.transform for iid, inst in doc.instances.items()}
        objs = self._build_collision_objects(doc, visual_meshes, pose_map)
        ids = sorted(objs.keys())

        col_req = fcl.CollisionRequest(num_max_contacts=1, enable_contact=True)
        dist_req = fcl.DistanceRequest(enable_nearest_points=True)
        candidates: list[BroadphaseCandidate] = []

        for i in range(len(ids)):
            id_a = ids[i]
            obj_a = objs[id_a]
            for j in range(i + 1, len(ids)):
                id_b = ids[j]
                obj_b = objs[id_b]

                col_res = fcl.CollisionResult()
                fcl.collide(obj_a, obj_b, col_req, col_res)
                if col_res.is_collision:
                    pt = None
                    if col_res.contacts:
                        pos = col_res.contacts[0].pos
                        pt = (float(pos[0]), float(pos[1]), float(pos[2]))
                    candidates.append(
                        BroadphaseCandidate(
                            instance_a_id=id_a,
                            instance_b_id=id_b,
                            bvh_colliding=True,
                            bvh_distance_mm=0.0,
                            nearest_point_a_mm=pt,
                            nearest_point_b_mm=pt,
                        )
                    )
                    continue

                dist_res = fcl.DistanceResult()
                dist = float(fcl.distance(obj_a, obj_b, dist_req, dist_res))
                if dist <= clearance_eps_mm:
                    pa = tuple(float(v) for v in dist_res.nearest_points[0])
                    pb = tuple(float(v) for v in dist_res.nearest_points[1])
                    candidates.append(
                        BroadphaseCandidate(
                            instance_a_id=id_a,
                            instance_b_id=id_b,
                            bvh_colliding=False,
                            bvh_distance_mm=dist,
                            nearest_point_a_mm=(pa[0], pa[1], pa[2]),
                            nearest_point_b_mm=(pb[0], pb[1], pb[2]),
                        )
                    )
        return candidates

    def check_swept_broadphase(
        self,
        doc: AssemblyDocument,
        visual_meshes: dict[str, VisualPickingMesh],
        frames: list[SweepFrame],
        *,
        clearance_eps_mm: float = 0.25,
        substeps_per_segment: int = 3,
    ) -> list[BroadphaseCandidate]:
        """Sweep 0% -> 100% trajectory (with multi-substep interpolation) to capture swept collisions.

        For each pair that hits `bvh_colliding=True` across multiple frames, retains up to 3
        representative colliding samples (first, middle, last hit) so an initial grazing mesh
        touch cannot mask a deeper solid penetration later in the travel!
        """
        if not frames:
            return []

        colliding_by_pair: dict[tuple[str, str], list[BroadphaseCandidate]] = {}
        closest_clear_by_pair: dict[tuple[str, str], BroadphaseCandidate] = {}

        def _scan_pose_map(
            pose_map: dict[str, Transform3D], frame_idx: int, frac: float
        ) -> None:
            hits = self.check_static_broadphase(
                doc, visual_meshes, poses=pose_map, clearance_eps_mm=clearance_eps_mm
            )
            for h in hits:
                pair = (h.instance_a_id, h.instance_b_id)
                annotated = BroadphaseCandidate(
                    instance_a_id=h.instance_a_id,
                    instance_b_id=h.instance_b_id,
                    bvh_colliding=h.bvh_colliding,
                    bvh_distance_mm=h.bvh_distance_mm,
                    nearest_point_a_mm=h.nearest_point_a_mm,
                    nearest_point_b_mm=h.nearest_point_b_mm,
                    frame_index=frame_idx,
                    fraction=frac,
                    pose_a=pose_map.get(h.instance_a_id),
                    pose_b=pose_map.get(h.instance_b_id),
                )
                if annotated.bvh_colliding:
                    colliding_by_pair.setdefault(pair, []).append(annotated)
                else:
                    prev = closest_clear_by_pair.get(pair)
                    if prev is None or annotated.bvh_distance_mm < prev.bvh_distance_mm:
                        closest_clear_by_pair[pair] = annotated

        for idx, frame in enumerate(frames):
            _scan_pose_map(frame.poses, frame.step_index, frame.fraction)
            if idx + 1 < len(frames) and substeps_per_segment > 1:
                nxt = frames[idx + 1]
                for s in range(1, substeps_per_segment):
                    alpha = s / substeps_per_segment
                    interp_poses = {
                        iid: _interpolate_transform(frame.poses[iid], nxt.poses[iid], alpha)
                        for iid in frame.poses
                        if iid in nxt.poses
                    }
                    interp_frac = frame.fraction + (nxt.fraction - frame.fraction) * alpha
                    _scan_pose_map(interp_poses, frame.step_index, interp_frac)

        selected: list[BroadphaseCandidate] = []
        for pair, hits in colliding_by_pair.items():
            if len(hits) <= 3:
                selected.extend(hits)
            else:
                # Representative first, middle (typically peak overlap), and last colliding frames
                selected.extend([hits[0], hits[len(hits) // 2], hits[-1]])

        for pair, cand in closest_clear_by_pair.items():
            if pair not in colliding_by_pair:
                selected.append(cand)

        return sorted(
            selected,
            key=lambda c: (0 if c.bvh_colliding else 1, c.bvh_distance_mm, c.instance_a_id, c.instance_b_id),
        )

    def check_axial_corridor(
        self,
        doc: AssemblyDocument,
        visual_meshes: dict[str, VisualPickingMesh],
        *,
        instance_id: str,
        axis_world: tuple[float, float, float],
        retreat_distance_mm: float = 80.0,
        steps: int = 24,
        start_offset_mm: float = 0.8,
        poses: dict[str, Transform3D] | None = None,
        ignore_instance_ids: set[str] | None = None,
    ) -> list[CorridorStepHit]:
        """Sweep `instance_id` along its axial insertion/extraction corridor to detect assembly obstructions."""
        if instance_id not in doc.instances:
            raise ValueError(f"Unknown instance_id: {instance_id!r}")
        pose_map = dict(poses or {iid: inst.transform for iid, inst in doc.instances.items()})
        objs = self._build_collision_objects(doc, visual_meshes, pose_map)
        if instance_id not in objs:
            raise ValueError(f"Instance {instance_id!r} has no visible collision mesh")

        u_axis = unit_vec3(axis_world)
        base_tf = pose_map[instance_id]
        base_p = np.asarray(base_tf.translation_mm, dtype=np.float64)
        base_r = base_tf.rotation_matrix().astype(np.float64)
        inst = doc.instances[instance_id]
        defn = doc.definitions[inst.definition_id]
        moving_bvh = self.get_bvh_model(
            inst.definition_id, defn.geometry_cache.shape_revision, visual_meshes[inst.definition_id]
        )

        # Ignore self & fasteners physically owned by / bolted to this moving part when lifting it out
        ignored = set(ignore_instance_ids or set())
        ignored.add(instance_id)

        col_req = fcl.CollisionRequest(num_max_contacts=1, enable_contact=True)
        n_steps = max(2, int(steps))
        hits_by_blocker: dict[str, list[CorridorStepHit]] = {}

        for s_idx in range(n_steps):
            frac = s_idx / (n_steps - 1)
            d_mm = start_offset_mm + (retreat_distance_mm - start_offset_mm) * frac
            shifted_p = base_p + d_mm * u_axis
            moving_obj = fcl.CollisionObject(moving_bvh, fcl.Transform(base_r, shifted_p))

            for other_id, other_obj in objs.items():
                if other_id in ignored:
                    continue
                col_res = fcl.CollisionResult()
                fcl.collide(moving_obj, other_obj, col_req, col_res)
                if col_res.is_collision:
                    pt = None
                    if col_res.contacts:
                        pos = col_res.contacts[0].pos
                        pt = (float(pos[0]), float(pos[1]), float(pos[2]))
                    hits_by_blocker.setdefault(other_id, []).append(
                        CorridorStepHit(
                            distance_along_axis_mm=d_mm,
                            blocking_instance_id=other_id,
                            bvh_distance_mm=0.0,
                            witness_point_mm=pt,
                        )
                    )

        # Retain up to 3 representative colliding depths (first, middle, last) per blocker so a
        # grazing tessellation touch at the first step cannot mask deeper solid penetration!
        representative_hits: list[CorridorStepHit] = []
        for blocker_hits in hits_by_blocker.values():
            if len(blocker_hits) <= 3:
                representative_hits.extend(blocker_hits)
            else:
                representative_hits.extend(
                    [blocker_hits[0], blocker_hits[len(blocker_hits) // 2], blocker_hits[-1]]
                )
        representative_hits.sort(key=lambda h: (h.distance_along_axis_mm, h.blocking_instance_id))
        return representative_hits
