"""L2 Nonlinear SE(3) Mechanism Solver (SVD-Damped Virtual-Constraint Tolerant + Hard Limits + Drag + Sweep).

Solves arbitrary closed-loop, parallel redundant, and phase-coupled mechanisms in memory without
`Singular Matrix Error`:
- Damped SVD pseudo-inverse Levenberg-Marquardt on SE(3) (never inverts singular J^T J);
- Active-set stroke / angle hard limits (`[limit_min, limit_max]`);
- Multi-turn continuous unwrapped angles for ballscrew (`lead`) and belt/gear (`ratio`) phase coupling;
- Real-time interactive viewport drag projection onto valid kinematic nullspace;
- Full `0% -> 100%` travel sweep producing frames for live slider playback and L3 swept collision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.linalg import svd

from ..domain.math3d import Transform3D, compose_transform
from ..domain.scene_graph import AssemblyDocument
from .constraint_graph import CompiledConstraintSystem, RigidClusterReport, compile_constraint_system
from .jacobian_reducer import (
    CHAR_LENGTH_MM,
    JacobianReductionReport,
    analyze_jacobian_and_reduce,
    compute_se3_jacobian,
    evaluate_constraints,
    measure_joint_coordinate,
    perturb_poses_se3,
    poses_from_doc,
    poses_to_transform3d,
)


@dataclass
class MechanismSolveResult:
    converged: bool
    status: str  # "solved" | "overconstrained_conflict" | "limit_clamped" | "not_converged"
    iterations: int
    max_residual_mm: float
    poses: dict[str, Transform3D]
    joint_coordinates: dict[str, float]  # mm for prismatic, deg for revolute/normal_angle_limit
    hard_limit_hits: list[dict[str, Any]]
    reduction: JacobianReductionReport
    cluster_report: RigidClusterReport | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "converged": self.converged,
            "status": self.status,
            "iterations": self.iterations,
            "max_residual_mm": round(self.max_residual_mm, 6),
            "joint_coordinates": {k: round(float(v), 4) for k, v in self.joint_coordinates.items()},
            "hard_limit_hits": list(self.hard_limit_hits),
            "reduction": self.reduction.to_dict(),
            "cluster_report": self.cluster_report.to_dict() if self.cluster_report else None,
        }


@dataclass
class DragResult:
    instance_id: str
    solved: MechanismSolveResult
    achieved_position_mm: tuple[float, float, float]
    target_position_mm: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "achieved_position_mm": [round(v, 4) for v in self.achieved_position_mm],
            "target_position_mm": [round(v, 4) for v in self.target_position_mm],
            "solve": self.solved.to_dict(),
        }


@dataclass
class SweepFrame:
    step_index: int
    fraction: float  # 0.0 -> 1.0
    command_value: float
    converged: bool
    max_residual_mm: float
    joint_coordinates: dict[str, float]
    poses: dict[str, Transform3D] = field(repr=False)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "fraction": round(self.fraction, 4),
            "command_value": round(self.command_value, 4),
            "converged": self.converged,
            "max_residual_mm": round(self.max_residual_mm, 6),
            "joint_coordinates": {k: round(float(v), 4) for k, v in self.joint_coordinates.items()},
        }


@dataclass
class SweepResult:
    drive_joint_id: str
    drive_joint_type: str
    units: str
    limit_min: float
    limit_max: float
    steps: int
    all_converged: bool
    virtual_redundant_count: int
    actual_dof_free: int
    frames: list[SweepFrame]

    def to_dict(self) -> dict[str, Any]:
        return {
            "drive_joint_id": self.drive_joint_id,
            "drive_joint_type": self.drive_joint_type,
            "units": self.units,
            "limit_min": round(self.limit_min, 4),
            "limit_max": round(self.limit_max, 4),
            "steps": self.steps,
            "all_converged": self.all_converged,
            "virtual_redundant_count": self.virtual_redundant_count,
            "actual_dof_free": self.actual_dof_free,
            "frames": [f.summary_dict() for f in self.frames],
        }


def _propagate_followers(
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    system: CompiledConstraintSystem,
) -> dict[str, Transform3D]:
    tf_map = poses_to_transform3d(poses)
    for follower_id, (host_id, rel_tf) in system.rigid_followers.items():
        if host_id in tf_map:
            tf_map[follower_id] = compose_transform(tf_map[host_id], rel_tf)
    return tf_map


def _format_joint_coordinates(
    system: CompiledConstraintSystem,
    raw_coords: dict[str, float],
) -> dict[str, float]:
    out: dict[str, float] = {}
    jmap = {j.joint_id: j for j in system.joints}
    for jid, val in raw_coords.items():
        j = jmap.get(jid)
        if j and j.joint_type in ("revolute", "cylindrical", "normal_angle_limit"):
            out[jid] = math.degrees(val)
        else:
            out[jid] = val
    return out


def solve_mechanism(
    doc: AssemblyDocument,
    *,
    drive_targets: dict[str, float] | None = None,
    initial_poses: dict[str, Transform3D] | None = None,
    angle_refs_rad: dict[str, float] | None = None,
    max_iters: int = 40,
    tol_mm: float = 1e-5,
    consistency_tol_mm: float = 0.05,
    collapse_rigid_clusters: bool = True,
    skip_free_reduction: bool = False,
) -> MechanismSolveResult:
    """Solve SE(3) constrained mechanism via SVD-damped Levenberg-Marquardt with QR/SVD virtual constraint reduction."""
    system = compile_constraint_system(doc, collapse_rigid_clusters=collapse_rigid_clusters)
    poses = poses_from_doc(doc)
    if initial_poses:
        for iid, tf in initial_poses.items():
            if iid in poses:
                poses[iid] = (
                    np.asarray(tf.translation_mm, dtype=np.float64).copy(),
                    tf.rotation_matrix().copy(),
                )

    # Check hard-limit clamping on commanded drive targets
    drives: dict[str, float] = {}
    hard_limit_hits: list[dict[str, Any]] = []
    jmap = {j.joint_id: j for j in system.joints}
    for jid, raw_val in (drive_targets or {}).items():
        j = jmap.get(jid)
        if j is None:
            continue
        val = float(raw_val)
        if j.limit_min is not None and val < j.limit_min:
            hard_limit_hits.append(
                {"joint_id": jid, "bound": "min", "requested": val, "clamped_to": j.limit_min}
            )
            val = j.limit_min
        elif j.limit_max is not None and val > j.limit_max:
            hard_limit_hits.append(
                {"joint_id": jid, "bound": "max", "requested": val, "clamped_to": j.limit_max}
            )
            val = j.limit_max
        drives[jid] = val

    # Track continuous unwrapped angles across iterations
    cur_refs = dict(angle_refs_rad or {})
    for j in system.joints:
        if j.joint_type in ("revolute", "cylindrical") and j.joint_id not in cur_refs:
            cur_refs[j.joint_id] = measure_joint_coordinate(doc, poses, j, angle_ref_rad=0.0)

    # Homotopy continuation for large single-call drive jumps with phase couplings (e.g. clicking 0% -> 100%
    # on a 10mm-lead ballscrew + 2:1 belt = 22 full motor turns = 7920° without ever crossing +/-pi unwrap!)
    if drives and system.couplings:
        max_substeps = 1
        for jid, tgt_val in drives.items():
            j = jmap.get(jid)
            if j is None:
                continue
            cur_raw = measure_joint_coordinate(doc, poses, j, angle_ref_rad=cur_refs.get(jid, 0.0))
            cur_user = math.degrees(cur_raw) if j.joint_type in ("revolute", "cylindrical") else cur_raw
            delta_u = abs(tgt_val - cur_user)
            step_budget = 60.0 if j.joint_type in ("revolute", "cylindrical") else 3.0
            max_substeps = max(max_substeps, int(math.ceil(delta_u / step_budget)))
        if max_substeps > 1:
            start_vals: dict[str, float] = {}
            for jid in drives:
                j = jmap[jid]
                raw = measure_joint_coordinate(doc, poses, j, angle_ref_rad=cur_refs.get(jid, 0.0))
                start_vals[jid] = math.degrees(raw) if j.joint_type in ("revolute", "cylindrical") else raw
            for sub in range(1, max_substeps):
                alpha = sub / max_substeps
                mid_drives = {jid: start_vals[jid] + (drives[jid] - start_vals[jid]) * alpha for jid in drives}
                sub_res = solve_mechanism(
                    doc,
                    drive_targets=mid_drives,
                    initial_poses=poses_to_transform3d(poses),
                    angle_refs_rad=cur_refs,
                    max_iters=25,
                    tol_mm=max(tol_mm * 10.0, 1e-4),
                    consistency_tol_mm=consistency_tol_mm,
                    collapse_rigid_clusters=collapse_rigid_clusters,
                    skip_free_reduction=True,
                )
                for iid, tf in sub_res.poses.items():
                    if iid in poses:
                        poses[iid] = (
                            np.asarray(tf.translation_mm, dtype=np.float64).copy(),
                            tf.rotation_matrix().copy(),
                        )
                for jid, val_u in sub_res.joint_coordinates.items():
                    j = jmap.get(jid)
                    if j and j.joint_type in ("revolute", "cylindrical"):
                        cur_refs[jid] = math.radians(val_u)

    n_vars = 6 * len(system.moving_ids)
    lam = 1e-6
    iters = 0

    for it in range(max_iters):
        iters = it + 1
        jac, g, metas, coords = compute_se3_jacobian(
            doc,
            system,
            poses,
            drive_targets=drives,
            angle_refs_rad=cur_refs,
            include_active_limits=True,
        )
        for j in system.joints:
            if j.joint_type in ("revolute", "cylindrical") and j.joint_id in coords:
                cur_refs[j.joint_id] = coords[j.joint_id]

        err_norm = float(np.max(np.abs(g))) if len(g) > 0 else 0.0
        if err_norm <= tol_mm or n_vars == 0 or len(g) == 0:
            break

        # SVD-damped minimum-norm least-squares step: handles rank-deficient / virtual-constraint J seamlessly!
        u_m, s_v, vt_m = svd(jac, full_matrices=False)
        s_max = float(s_v[0]) if len(s_v) > 0 else 1.0
        s_cut = max(s_max, 1.0) * 1e-9
        # Damped Tikhonov filter sigma / (sigma^2 + lam)
        inv_s = np.where(s_v > s_cut, s_v / (s_v * s_v + lam), 0.0)
        dq = -(vt_m.T @ (inv_s * (u_m.T @ g)))

        # Trust-region step cap so large initial offsets never explode or cross +/-pi angle branch
        max_trans = max(float(np.max(np.abs(dq[0::6]))), float(np.max(np.abs(dq[1::6]))), float(np.max(np.abs(dq[2::6]))))
        max_rot = max(float(np.max(np.abs(dq[3::6]))), float(np.max(np.abs(dq[4::6]))), float(np.max(np.abs(dq[5::6]))))
        scale = 1.0
        if max_trans > 60.0:
            scale = min(scale, 60.0 / max_trans)
        if max_rot > 0.9:
            scale = min(scale, 0.9 / max_rot)
        dq *= scale

        cand_poses = perturb_poses_se3(poses, system.moving_ids, dq)
        g_cand, _, _ = evaluate_constraints(
            doc,
            system,
            cand_poses,
            drive_targets=drives,
            angle_refs_rad=cur_refs,
            include_active_limits=True,
        )
        cost_old = float(np.dot(g, g))
        cost_new = float(np.dot(g_cand, g_cand)) if len(g_cand) == len(g) else cost_old * 2.0

        if cost_new < cost_old or abs(cost_old - cost_new) < 1e-14:
            poses = cand_poses
            lam = max(1e-9, lam * 0.3)
            if float(np.linalg.norm(dq)) < 1e-8:
                break
        else:
            lam = min(1e3, lam * 5.0)

    # Final evaluation WITHOUT temporary drive rows to measure the mechanism's TRUE intrinsic DOF & virtual constraints!
    if skip_free_reduction:
        g_full, _, coords_final = evaluate_constraints(
            doc,
            system,
            poses,
            drive_targets=drives,
            angle_refs_rad=cur_refs,
            include_active_limits=True,
        )
        max_res = float(np.max(np.abs(g_full))) if len(g_full) > 0 else 0.0
        reduction = JacobianReductionReport(
            total_variables=n_vars,
            total_equations=len(g_full),
            numerical_rank=n_vars,
            actual_dof=0,
            independent_row_indices=[],
            virtual_redundant_constraints=[],
            overconstraint_conflicts=[],
            singular_values=[],
            max_residual_mm=max_res,
            nullspace_basis=np.zeros((n_vars, 0), dtype=np.float64),
        )
    else:
        jac_free, g_free, metas_free, coords_final = compute_se3_jacobian(
            doc,
            system,
            poses,
            drive_targets=None,
            angle_refs_rad=cur_refs,
            include_active_limits=False,
        )
        reduction = analyze_jacobian_and_reduce(
            jac_free,
            g_free,
            metas_free,
            consistency_tol_mm=consistency_tol_mm,
        )

        # Also measure full residual including drives & active limits
        g_full, _, _ = evaluate_constraints(
            doc,
            system,
            poses,
            drive_targets=drives,
            angle_refs_rad=cur_refs,
            include_active_limits=True,
        )
        max_res = float(np.max(np.abs(g_full))) if len(g_full) > 0 else 0.0

    # Check if any joint hit its physical hard limit during free solve (do NOT flag as clamped when inside requested bounds!)
    for j in system.joints:
        if j.joint_id in coords_final and j.joint_id not in drives:
            val = coords_final[j.joint_id]
            val_user = math.degrees(val) if j.joint_type in ("revolute", "cylindrical") else val
            if j.limit_min is not None and val_user < j.limit_min - 1e-3:
                hard_limit_hits.append({"joint_id": j.joint_id, "bound": "min", "at": val_user})
            elif j.limit_max is not None and val_user > j.limit_max + 1e-3:
                hard_limit_hits.append({"joint_id": j.joint_id, "bound": "max", "at": val_user})

    if not reduction.is_consistent:
        status = "overconstrained_conflict"
        converged = False
    elif max_res <= max(tol_mm * 10.0, 1e-3):
        status = "limit_clamped" if hard_limit_hits else "solved"
        converged = True
    else:
        status = "not_converged"
        converged = False

    return MechanismSolveResult(
        converged=converged,
        status=status,
        iterations=iters,
        max_residual_mm=max_res,
        poses=_propagate_followers(poses, system),
        joint_coordinates=_format_joint_coordinates(system, coords_final),
        hard_limit_hits=hard_limit_hits,
        reduction=reduction,
        cluster_report=system.cluster_report,
    )


def solve_drag_step(
    doc: AssemblyDocument,
    *,
    instance_id: str,
    target_translation_mm: tuple[float, float, float],
    angle_refs_rad: dict[str, float] | None = None,
    max_iters: int = 120,
) -> DragResult:
    """Real-time interactive viewport drag: pull a moving body while staying strictly on the L2 kinematic manifold."""
    system = compile_constraint_system(doc, collapse_rigid_clusters=True)
    poses = poses_from_doc(doc)

    # If user dragged a rigid follower (e.g., carriage bolted to bridge), redirect drag to its cluster head
    drag_body_id = instance_id
    target_pt = np.asarray(target_translation_mm, dtype=np.float64)
    if drag_body_id in system.rigid_followers:
        host_id, rel_tf = system.rigid_followers[drag_body_id]
        r_host = poses[host_id][1]
        target_pt = target_pt - r_host @ np.asarray(rel_tf.translation_mm, dtype=np.float64)
        drag_body_id = host_id

    if drag_body_id not in system.moving_ids:
        # Grounded or unconstrained body — just run regular solve
        res = solve_mechanism(doc, angle_refs_rad=angle_refs_rad)
        pos_now = res.poses[instance_id].translation_mm if instance_id in res.poses else target_translation_mm
        return DragResult(
            instance_id=instance_id,
            solved=res,
            achieved_position_mm=pos_now,
            target_position_mm=target_translation_mm,
        )

    body_idx = system.moving_ids.index(drag_body_id)
    cur_refs = dict(angle_refs_rad or {})
    for j in system.joints:
        if j.joint_type in ("revolute", "cylindrical") and j.joint_id not in cur_refs:
            cur_refs[j.joint_id] = measure_joint_coordinate(doc, poses, j, angle_ref_rad=0.0)

    # Project drag displacement onto the valid kinematic nullspace, then snap back onto exact constraint manifold
    for _ in range(max_iters):
        jac, g, metas, coords = compute_se3_jacobian(
            doc, system, poses, angle_refs_rad=cur_refs, include_active_limits=True
        )
        for j in system.joints:
            if j.joint_type in ("revolute", "cylindrical") and j.joint_id in coords:
                cur_refs[j.joint_id] = coords[j.joint_id]

        # 1. Exact constraint restoration step dq_c = -J^+ g
        u_m, s_v, vt_m = svd(jac, full_matrices=True)
        s_max = float(s_v[0]) if len(s_v) > 0 else 1.0
        rank = int(np.sum(s_v > max(s_max, 1.0) * 1e-7))
        n_vars = jac.shape[1]

        dq_c = np.zeros(n_vars, dtype=np.float64)
        if rank > 0:
            inv_s = np.where(s_v[:rank] > 1e-9, s_v[:rank] / (s_v[:rank] ** 2 + 1e-7), 0.0)
            dq_c = -(vt_m[:rank, :].T @ (inv_s * (u_m[:, :rank].T @ g)))

        # 2. Nullspace drag projection: project desired translation of drag_body onto N = V[:, rank:]
        dq_drag = np.zeros(n_vars, dtype=np.float64)
        if rank < n_vars:
            null_b = vt_m[rank:, :].T  # (n_vars, dof)
            dp_des = target_pt - poses[drag_body_id][0]
            # Extract 3 x dof translation rows of dragged body in nullspace
            j_drag = null_b[6 * body_idx : 6 * body_idx + 3, :]  # (3, dof)
            # Damped least squares in nullspace coordinates alpha
            gram = j_drag.T @ j_drag + 1e-6 * np.eye(j_drag.shape[1])
            alpha = np.linalg.solve(gram, j_drag.T @ dp_des)
            dq_drag = null_b @ alpha
            # Cap single drag sub-step on BOTH translation and coupled rotation so high-ratio
            # ballscrew/belt pulleys never cross the +/-pi angle unwrap boundary in a single step!
            step_trans = float(np.linalg.norm(dq_drag[6 * body_idx : 6 * body_idx + 3]))
            max_rot = max(
                float(np.max(np.abs(dq_drag[3::6]))),
                float(np.max(np.abs(dq_drag[4::6]))),
                float(np.max(np.abs(dq_drag[5::6]))),
            )
            scale = 1.0
            if step_trans > 8.0:
                scale = min(scale, 8.0 / step_trans)
            if max_rot > 0.75:
                scale = min(scale, 0.75 / max_rot)
            dq_drag *= scale

        dq = dq_c + dq_drag
        if float(np.linalg.norm(dq)) < 1e-6:
            break
        poses = perturb_poses_se3(poses, system.moving_ids, dq)

    # Final exact manifold solve preserving achieved drag pose & enforcing active hard limits
    final_tf_seed = poses_to_transform3d(poses)
    solved = solve_mechanism(doc, initial_poses=final_tf_seed, angle_refs_rad=cur_refs)
    achieved = solved.poses[instance_id].translation_mm if instance_id in solved.poses else target_translation_mm
    return DragResult(
        instance_id=instance_id,
        solved=solved,
        achieved_position_mm=achieved,
        target_position_mm=target_translation_mm,
    )


def sweep_mechanism(
    doc: AssemblyDocument,
    *,
    drive_joint_id: str | None = None,
    steps: int = 21,
    range_min: float | None = None,
    range_max: float | None = None,
) -> SweepResult:
    """Evaluate 0% -> 100% full-travel kinematic trajectory across a driven joint's stroke."""
    joints = list(doc.kinematic_joints.values())
    drive_joint = None
    if drive_joint_id is not None:
        drive_joint = doc.kinematic_joints.get(drive_joint_id)
    if drive_joint is None:
        drive_joint = next((j for j in joints if j.is_driven and j.enabled), None)
    if drive_joint is None:
        drive_joint = next(
            (j for j in joints if j.enabled and j.joint_type in ("prismatic", "revolute")), None
        )
    if drive_joint is None:
        raise ValueError("No driven prismatic or revolute kinematic joint found to sweep")

    units = "deg" if drive_joint.joint_type == "revolute" else "mm"
    lo = range_min if range_min is not None else (drive_joint.limit_min if drive_joint.limit_min is not None else 0.0)
    hi = range_max if range_max is not None else (
        drive_joint.limit_max if drive_joint.limit_max is not None else (360.0 if units == "deg" else 100.0)
    )
    n_steps = max(2, int(steps))

    frames: list[SweepFrame] = []
    prev_poses: dict[str, Transform3D] | None = None
    angle_refs_rad: dict[str, float] = {}
    virt_count = 0
    free_dof = 0

    for idx in range(n_steps):
        frac = idx / (n_steps - 1)
        cmd = lo + (hi - lo) * frac
        res = solve_mechanism(
            doc,
            drive_targets={drive_joint.joint_id: cmd},
            initial_poses=prev_poses,
            angle_refs_rad=angle_refs_rad,
            skip_free_reduction=(idx > 0),
        )
        prev_poses = res.poses
        # Update continuous unwrapped angle references for multi-turn ballscrew/belt tracking!
        for jid, val_user in res.joint_coordinates.items():
            j = doc.kinematic_joints.get(jid)
            if j and j.joint_type in ("revolute", "cylindrical"):
                angle_refs_rad[jid] = math.radians(val_user)
        if idx == 0:
            virt_count = len(res.reduction.virtual_redundant_constraints)
            free_dof = res.reduction.actual_dof

        frames.append(
            SweepFrame(
                step_index=idx,
                fraction=frac,
                command_value=cmd,
                converged=res.converged,
                max_residual_mm=res.max_residual_mm,
                joint_coordinates=res.joint_coordinates,
                poses=res.poses,
            )
        )

    return SweepResult(
        drive_joint_id=drive_joint.joint_id,
        drive_joint_type=drive_joint.joint_type,
        units=units,
        limit_min=lo,
        limit_max=hi,
        steps=n_steps,
        all_converged=all(f.converged for f in frames),
        virtual_redundant_count=virt_count,
        actual_dof_free=free_dof,
        frames=frames,
    )
