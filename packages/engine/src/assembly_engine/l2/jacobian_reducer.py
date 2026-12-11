"""L2 3D SE(3) Constraint Equations + Column-Pivoted QR / SVD Virtual Constraint Reducer.

Eliminates traditional CAD `Singular Matrix Error` by decomposing the central-difference SE(3) Jacobian J(q)
(automatically delegating rank-revealing QR/SVD to C++20 `asm_kernel` Eigen3 when compiled with Eigen support,
else falling back transparently to `scipy.linalg.qr` / `scipy.linalg.svd`):
- Linearly dependent rows whose residual lies within tolerance -> Virtual Redundant Constraints
  (e.g., dual parallel linear rails with 4 carriages: 15 redundant equations cleanly reduced!).
- Linearly dependent rows whose residual is non-zero in the left nullspace -> Over-Constraint
  Conflicts pinpointing the EXACT conflicting constraint IDs and part pairs!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
from scipy.linalg import qr, svd

try:
    import asm_kernel as _native_cpp_kernel  # type: ignore[import-not-found]
except Exception:
    _native_cpp_kernel = None

from ..domain.kinematics import KinematicCoupling, KinematicJoint
from ..domain.math3d import (
    Transform3D,
    make_orthonormal_frame,
    mat3_to_quat_xyzw,
    rotation_about_axis,
)
from ..domain.ports import PortDatum
from ..domain.scene_graph import AssemblyDocument
from .constraint_graph import CompiledConstraintSystem

# Characteristic length scaling rotational residuals (rad -> mm-equivalent) for well-conditioned QR/SVD
CHAR_LENGTH_MM = 50.0


@dataclass(frozen=True)
class EquationMeta:
    row_index: int
    constraint_id: str
    constraint_kind: str
    eq_name: str
    parent_instance_id: str
    child_instance_id: str
    is_drive: bool = False
    is_limit: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_index": self.row_index,
            "constraint_id": self.constraint_id,
            "constraint_kind": self.constraint_kind,
            "eq_name": self.eq_name,
            "parent_instance_id": self.parent_instance_id,
            "child_instance_id": self.child_instance_id,
            "is_drive": self.is_drive,
            "is_limit": self.is_limit,
        }


@dataclass(frozen=True)
class VirtualConstraintRecord:
    constraint_id: str
    constraint_kind: str
    eq_name: str
    parent_instance_id: str
    child_instance_id: str
    residual_mm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "constraint_kind": self.constraint_kind,
            "eq_name": self.eq_name,
            "parent_instance_id": self.parent_instance_id,
            "child_instance_id": self.child_instance_id,
            "residual_mm": round(self.residual_mm, 6),
        }


@dataclass(frozen=True)
class OverConstraintConflict:
    conflict_index: int
    residual_mm: float
    involved_constraint_ids: list[str]
    involved_part_pairs: list[tuple[str, str]]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_index": self.conflict_index,
            "residual_mm": round(self.residual_mm, 5),
            "involved_constraint_ids": list(self.involved_constraint_ids),
            "involved_part_pairs": [[a, b] for a, b in self.involved_part_pairs],
            "message": self.message,
        }


@dataclass
class JacobianReductionReport:
    total_variables: int
    total_equations: int
    numerical_rank: int
    actual_dof: int
    independent_row_indices: list[int]
    virtual_redundant_constraints: list[VirtualConstraintRecord]
    overconstraint_conflicts: list[OverConstraintConflict]
    singular_values: list[float]
    max_residual_mm: float
    nullspace_basis: np.ndarray = field(repr=False)

    @property
    def is_consistent(self) -> bool:
        return len(self.overconstraint_conflicts) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_variables": self.total_variables,
            "total_equations": self.total_equations,
            "numerical_rank": self.numerical_rank,
            "actual_dof": self.actual_dof,
            "independent_count": len(self.independent_row_indices),
            "virtual_redundant_count": len(self.virtual_redundant_constraints),
            "virtual_redundant_constraints": [v.to_dict() for v in self.virtual_redundant_constraints],
            "overconstraint_conflict_count": len(self.overconstraint_conflicts),
            "overconstraint_conflicts": [c.to_dict() for c in self.overconstraint_conflicts],
            "is_consistent": self.is_consistent,
            "max_residual_mm": round(self.max_residual_mm, 6),
            "singular_values": [round(float(s), 5) for s in self.singular_values[:16]],
        }


def so3_exp(omega: np.ndarray) -> np.ndarray:
    """Exponential map so(3) -> SO(3) via exact Rodrigues formula."""
    theta = float(np.linalg.norm(omega))
    if theta < 1e-12:
        wx, wy, wz = float(omega[0]), float(omega[1]), float(omega[2])
        return np.array(
            [
                [1.0, -wz, wy],
                [wz, 1.0, -wx],
                [-wy, wx, 1.0],
            ],
            dtype=np.float64,
        )
    axis = omega / theta
    return rotation_about_axis(axis, theta)


def so3_log(rot: np.ndarray) -> np.ndarray:
    """Logarithmic map SO(3) -> so(3) rotation vector (rad)."""
    tr = float(np.trace(rot))
    cos_t = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    theta = math.acos(cos_t)
    if theta < 1e-9:
        return 0.5 * np.array(
            [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]],
            dtype=np.float64,
        )
    if math.pi - theta < 1e-5:
        # Near 180° fallback using symmetric diagonal extraction
        diag = np.maximum(0.0, 0.5 * (np.diag(rot) + 1.0))
        axis = np.sqrt(diag)
        if rot[2, 1] - rot[1, 2] < 0:
            axis[0] = -axis[0]
        if rot[0, 2] - rot[2, 0] < 0:
            axis[1] = -axis[1]
        if rot[1, 0] - rot[0, 1] < 0:
            axis[2] = -axis[2]
        n = float(np.linalg.norm(axis))
        return (axis / max(n, 1e-12)) * theta
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array(
        [rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]],
        dtype=np.float64,
    )


def perturb_poses_se3(
    base_poses: dict[str, tuple[np.ndarray, np.ndarray]],
    moving_ids: list[str],
    dq: np.ndarray,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Apply tangent-space SE(3) perturbation dq = [dp_0, dw_0, dp_1, dw_1, ...] to body poses."""
    out = dict(base_poses)
    for idx, iid in enumerate(moving_ids):
        p, r = base_poses[iid]
        dp = dq[6 * idx : 6 * idx + 3]
        dw = dq[6 * idx + 3 : 6 * idx + 6]
        out[iid] = (p + dp, so3_exp(dw) @ r)
    return out


def poses_from_doc(doc: AssemblyDocument) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        iid: (
            np.asarray(inst.transform.translation_mm, dtype=np.float64).copy(),
            inst.transform.rotation_matrix().copy(),
        )
        for iid, inst in doc.instances.items()
    }


def poses_to_transform3d(poses: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict[str, Transform3D]:
    return {
        iid: Transform3D(
            translation_mm=(float(p[0]), float(p[1]), float(p[2])),
            quaternion_xyzw=mat3_to_quat_xyzw(r),
        )
        for iid, (p, r) in poses.items()
    }


def _port_world_frame(
    doc: AssemblyDocument,
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    instance_id: str,
    port_uuid: str,
) -> tuple[np.ndarray, np.ndarray]:
    inst = doc.instances[instance_id]
    port: PortDatum | None = doc.definitions[inst.definition_id].get_port(port_uuid)
    if port is None:
        raise ValueError(f"Port {port_uuid!r} not found on instance {instance_id!r}")
    x, y, z = make_orthonormal_frame(port.z_axis, port.x_axis)
    e_local = np.column_stack([x, y, z])
    o_local = np.asarray(port.origin_mm, dtype=np.float64)
    p_body, r_body = poses[instance_id]
    return p_body + r_body @ o_local, r_body @ e_local


def _unwrap_angle(measured_rad: float, ref_rad: float) -> float:
    diff = (measured_rad - ref_rad + math.pi) % (2.0 * math.pi) - math.pi
    return ref_rad + diff


def measure_joint_coordinate(
    doc: AssemblyDocument,
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    joint: KinematicJoint,
    *,
    angle_ref_rad: float = 0.0,
) -> float:
    """Measure scalar coordinate of a prismatic (mm), revolute (rad), or normal_angle_limit (rad) joint."""
    wa, ra = _port_world_frame(doc, poses, joint.parent_instance_id, joint.parent_port_uuid)
    wb, rb = _port_world_frame(doc, poses, joint.child_instance_id, joint.child_port_uuid)
    if joint.joint_type == "prismatic":
        return float(np.dot(ra[:, 2], wb - wa))
    if joint.joint_type in ("revolute", "cylindrical"):
        cos_v = float(np.dot(ra[:, 0], rb[:, 0]))
        sin_v = float(np.dot(ra[:, 1], rb[:, 0]))
        raw = math.atan2(sin_v, cos_v)
        return _unwrap_angle(raw, angle_ref_rad)
    if joint.joint_type == "normal_angle_limit":
        dot_z = max(-1.0, min(1.0, float(np.dot(ra[:, 2], rb[:, 2]))))
        return math.acos(dot_z)
    return 0.0


def evaluate_constraints(
    doc: AssemblyDocument,
    system: CompiledConstraintSystem,
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    drive_targets: dict[str, float] | None = None,
    angle_refs_rad: dict[str, float] | None = None,
    include_active_limits: bool = True,
) -> tuple[np.ndarray, list[EquationMeta], dict[str, float]]:
    """Evaluate all L2 joint, coupling, drive, and active hard-limit residual equations."""
    residuals: list[float] = []
    metas: list[EquationMeta] = []
    measured_coords: dict[str, float] = {}
    drives = drive_targets or {}
    refs = angle_refs_rad or {}

    def push(
        val: float,
        cid: str,
        ckind: str,
        eq_name: str,
        pid: str,
        cid_child: str,
        *,
        is_drive: bool = False,
        is_limit: bool = False,
    ) -> None:
        metas.append(
            EquationMeta(
                row_index=len(residuals),
                constraint_id=cid,
                constraint_kind=ckind,
                eq_name=eq_name,
                parent_instance_id=pid,
                child_instance_id=cid_child,
                is_drive=is_drive,
                is_limit=is_limit,
            )
        )
        residuals.append(float(val))

    joint_by_id = {j.joint_id: j for j in system.joints}

    for j in system.joints:
        if j.joint_type == "fixed":
            continue
        wa, ra = _port_world_frame(doc, poses, j.parent_instance_id, j.parent_port_uuid)
        wb, rb = _port_world_frame(doc, poses, j.child_instance_id, j.child_port_uuid)
        xa, ya, za = ra[:, 0], ra[:, 1], ra[:, 2]
        zb = rb[:, 2]
        delta = wb - wa

        if j.joint_type == "relative_fixed":
            # Target child port orientation relative to parent port
            rot_mate = np.eye(3, dtype=np.float64) if j.flipped else np.diag([1.0, -1.0, -1.0])
            rot_step = rotation_about_axis((0.0, 0.0, 1.0), math.radians(j.step_rotation_deg))
            r_target = ra @ (rot_step @ rot_mate)
            pos_err = delta - j.axial_offset_mm * za
            rot_err = so3_log(r_target.T @ rb) * CHAR_LENGTH_MM
            for k, lbl in enumerate(("pos_x", "pos_y", "pos_z")):
                push(pos_err[k], j.joint_id, j.joint_type, lbl, j.parent_instance_id, j.child_instance_id)
            for k, lbl in enumerate(("rot_x", "rot_y", "rot_z")):
                push(rot_err[k], j.joint_id, j.joint_type, lbl, j.parent_instance_id, j.child_instance_id)

        elif j.joint_type == "coincident":
            # Plane distance + anti-parallel/parallel normal alignment
            push(
                float(np.dot(za, delta) - j.axial_offset_mm),
                j.joint_id,
                j.joint_type,
                "plane_dist",
                j.parent_instance_id,
                j.child_instance_id,
            )
            push(
                float(np.dot(xa, zb)) * CHAR_LENGTH_MM,
                j.joint_id,
                j.joint_type,
                "normal_x",
                j.parent_instance_id,
                j.child_instance_id,
            )
            push(
                float(np.dot(ya, zb)) * CHAR_LENGTH_MM,
                j.joint_id,
                j.joint_type,
                "normal_y",
                j.parent_instance_id,
                j.child_instance_id,
            )

        elif j.joint_type in ("coaxial", "cylindrical"):
            push(float(np.dot(xa, delta)), j.joint_id, j.joint_type, "radial_x", j.parent_instance_id, j.child_instance_id)
            push(float(np.dot(ya, delta)), j.joint_id, j.joint_type, "radial_y", j.parent_instance_id, j.child_instance_id)
            push(float(np.dot(xa, zb)) * CHAR_LENGTH_MM, j.joint_id, j.joint_type, "axis_x", j.parent_instance_id, j.child_instance_id)
            push(float(np.dot(ya, zb)) * CHAR_LENGTH_MM, j.joint_id, j.joint_type, "axis_y", j.parent_instance_id, j.child_instance_id)
            measured_coords[j.joint_id] = measure_joint_coordinate(
                doc, poses, j, angle_ref_rad=refs.get(j.joint_id, 0.0)
            )

        elif j.joint_type == "revolute":
            pos_err = delta - j.axial_offset_mm * za
            for k, lbl in enumerate(("pos_x", "pos_y", "pos_z")):
                push(pos_err[k], j.joint_id, j.joint_type, lbl, j.parent_instance_id, j.child_instance_id)
            push(float(np.dot(xa, zb)) * CHAR_LENGTH_MM, j.joint_id, j.joint_type, "axis_x", j.parent_instance_id, j.child_instance_id)
            push(float(np.dot(ya, zb)) * CHAR_LENGTH_MM, j.joint_id, j.joint_type, "axis_y", j.parent_instance_id, j.child_instance_id)

            theta = measure_joint_coordinate(doc, poses, j, angle_ref_rad=refs.get(j.joint_id, 0.0))
            measured_coords[j.joint_id] = theta

            if j.joint_id in drives:
                target_rad = math.radians(drives[j.joint_id])
                if j.limit_min is not None:
                    target_rad = max(math.radians(j.limit_min), target_rad)
                if j.limit_max is not None:
                    target_rad = min(math.radians(j.limit_max), target_rad)
                push(
                    (theta - target_rad) * CHAR_LENGTH_MM,
                    j.joint_id,
                    "drive_revolute",
                    "drive_angle",
                    j.parent_instance_id,
                    j.child_instance_id,
                    is_drive=True,
                )
            elif include_active_limits:
                if j.limit_min is not None and theta < math.radians(j.limit_min) - 1e-6:
                    push(
                        (theta - math.radians(j.limit_min)) * CHAR_LENGTH_MM,
                        j.joint_id,
                        "limit_revolute",
                        "limit_min",
                        j.parent_instance_id,
                        j.child_instance_id,
                        is_limit=True,
                    )
                elif j.limit_max is not None and theta > math.radians(j.limit_max) + 1e-6:
                    push(
                        (theta - math.radians(j.limit_max)) * CHAR_LENGTH_MM,
                        j.joint_id,
                        "limit_revolute",
                        "limit_max",
                        j.parent_instance_id,
                        j.child_instance_id,
                        is_limit=True,
                    )

        elif j.joint_type == "prismatic":
            rot_mate = np.diag([1.0, -1.0, -1.0]) if j.flipped else np.eye(3, dtype=np.float64)
            rot_step = rotation_about_axis((0.0, 0.0, 1.0), math.radians(j.step_rotation_deg))
            r_target = ra @ (rot_step @ rot_mate)
            rot_err = so3_log(r_target.T @ rb) * CHAR_LENGTH_MM
            push(float(np.dot(xa, delta)), j.joint_id, j.joint_type, "lat_x", j.parent_instance_id, j.child_instance_id)
            push(float(np.dot(ya, delta)), j.joint_id, j.joint_type, "lat_y", j.parent_instance_id, j.child_instance_id)
            for k, lbl in enumerate(("rot_x", "rot_y", "rot_z")):
                push(rot_err[k], j.joint_id, j.joint_type, lbl, j.parent_instance_id, j.child_instance_id)

            s_mm = float(np.dot(za, delta))
            measured_coords[j.joint_id] = s_mm

            if j.joint_id in drives:
                target_mm = float(drives[j.joint_id])
                if j.limit_min is not None:
                    target_mm = max(j.limit_min, target_mm)
                if j.limit_max is not None:
                    target_mm = min(j.limit_max, target_mm)
                push(
                    s_mm - target_mm,
                    j.joint_id,
                    "drive_prismatic",
                    "drive_stroke",
                    j.parent_instance_id,
                    j.child_instance_id,
                    is_drive=True,
                )
            elif include_active_limits:
                if j.limit_min is not None and s_mm < j.limit_min - 1e-5:
                    push(
                        s_mm - j.limit_min,
                        j.joint_id,
                        "limit_prismatic",
                        "limit_min",
                        j.parent_instance_id,
                        j.child_instance_id,
                        is_limit=True,
                    )
                elif j.limit_max is not None and s_mm > j.limit_max + 1e-5:
                    push(
                        s_mm - j.limit_max,
                        j.joint_id,
                        "limit_prismatic",
                        "limit_max",
                        j.parent_instance_id,
                        j.child_instance_id,
                        is_limit=True,
                    )

        elif j.joint_type == "centering":
            # Purified 3-marker plane centering scalar equation from ondsel_symmetry.h:
            # dot(nC, pA - pC) + dot(nC, pB - pC) - offset = 0
            c_inst = j.center_instance_id or j.parent_instance_id
            c_port = j.center_port_uuid or j.parent_port_uuid
            wc, rc = _port_world_frame(doc, poses, c_inst, c_port)
            nc = rc[:, 2]
            err = float(np.dot(nc, wa - wc) + np.dot(nc, wb - wc) - j.axial_offset_mm)
            push(err, j.joint_id, j.joint_type, "centering", j.parent_instance_id, j.child_instance_id)

        elif j.joint_type == "normal_angle_limit":
            # Purified NormalAngleLimit from ondsel_symmetry.h using monotonic cosine on [0, pi]
            cos_val = float(np.dot(za, zb))
            measured_coords[j.joint_id] = math.acos(max(-1.0, min(1.0, cos_val)))
            if include_active_limits:
                if j.limit_max is not None:
                    cos_min = math.cos(math.radians(j.limit_max))
                    if cos_val < cos_min - 1e-6:
                        push(
                            (cos_val - cos_min) * CHAR_LENGTH_MM,
                            j.joint_id,
                            j.joint_type,
                            "angle_max",
                            j.parent_instance_id,
                            j.child_instance_id,
                            is_limit=True,
                        )
                if j.limit_min is not None:
                    cos_max = math.cos(math.radians(j.limit_min))
                    if cos_val > cos_max + 1e-6:
                        push(
                            (cos_val - cos_max) * CHAR_LENGTH_MM,
                            j.joint_id,
                            j.joint_type,
                            "angle_min",
                            j.parent_instance_id,
                            j.child_instance_id,
                            is_limit=True,
                        )

    # Evaluate phase-preserving transmission couplings (purified from phase_screw.hpp / phase_belt.hpp)
    for cpl in system.couplings:
        ja = joint_by_id.get(cpl.joint_a_id)
        jb = joint_by_id.get(cpl.joint_b_id)
        if ja is None or jb is None:
            continue
        val_a = measured_coords.get(ja.joint_id)
        val_b = measured_coords.get(jb.joint_id)
        if val_a is None:
            val_a = measure_joint_coordinate(doc, poses, ja, angle_ref_rad=refs.get(ja.joint_id, 0.0))
        if val_b is None:
            val_b = measure_joint_coordinate(doc, poses, jb, angle_ref_rad=refs.get(jb.joint_id, 0.0))

        if cpl.coupling_type == "screw":
            # s_b (mm) - (lead_mm / 2pi) * theta_a (rad) - phase_constant = 0
            err = val_b - (cpl.lead_mm / (2.0 * math.pi)) * val_a - cpl.phase_constant
            push(err, cpl.coupling_id, "screw_coupling", "screw_phase", ja.child_instance_id, jb.child_instance_id)
        elif cpl.coupling_type == "belt":
            # theta_b - ratio * theta_a - phase_constant = 0
            err = (val_b - cpl.ratio * val_a - cpl.phase_constant) * CHAR_LENGTH_MM
            push(err, cpl.coupling_id, "belt_coupling", "belt_phase", ja.child_instance_id, jb.child_instance_id)
        elif cpl.coupling_type == "gear":
            # theta_b + ratio * theta_a - phase_constant = 0
            err = (val_b + cpl.ratio * val_a - cpl.phase_constant) * CHAR_LENGTH_MM
            push(err, cpl.coupling_id, "gear_coupling", "gear_phase", ja.child_instance_id, jb.child_instance_id)

    return np.asarray(residuals, dtype=np.float64), metas, measured_coords


def compute_se3_jacobian(
    doc: AssemblyDocument,
    system: CompiledConstraintSystem,
    poses: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    drive_targets: dict[str, float] | None = None,
    angle_refs_rad: dict[str, float] | None = None,
    include_active_limits: bool = True,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, list[EquationMeta], dict[str, float]]:
    """Compute central-difference exact SE(3) Jacobian J(q) in R^(m x 6N) and residual g(q)."""
    g0, metas, coords = evaluate_constraints(
        doc,
        system,
        poses,
        drive_targets=drive_targets,
        angle_refs_rad=angle_refs_rad,
        include_active_limits=include_active_limits,
    )
    m = len(g0)
    n = 6 * len(system.moving_ids)
    if m == 0 or n == 0:
        return np.zeros((m, n), dtype=np.float64), g0, metas, coords

    # Pass measured angles as unwrap references so finite differences NEVER cross a branch cut!
    stable_refs = dict(angle_refs_rad or {})
    for j in system.joints:
        if j.joint_type in ("revolute", "cylindrical") and j.joint_id in coords:
            stable_refs[j.joint_id] = coords[j.joint_id]

    jac = np.zeros((m, n), dtype=np.float64)
    dq = np.zeros(n, dtype=np.float64)
    for col in range(n):
        step = eps if (col % 6) < 3 else eps / CHAR_LENGTH_MM
        dq[col] = step
        gp, _, _ = evaluate_constraints(
            doc,
            system,
            perturb_poses_se3(poses, system.moving_ids, dq),
            drive_targets=drive_targets,
            angle_refs_rad=stable_refs,
            include_active_limits=include_active_limits,
        )
        dq[col] = -step
        gm, _, _ = evaluate_constraints(
            doc,
            system,
            perturb_poses_se3(poses, system.moving_ids, dq),
            drive_targets=drive_targets,
            angle_refs_rad=stable_refs,
            include_active_limits=include_active_limits,
        )
        dq[col] = 0.0
        # Guard against active-set size change during perturbation
        if len(gp) == m and len(gm) == m:
            jac[:, col] = (gp - gm) / (2.0 * step)
        elif len(gp) == m:
            jac[:, col] = (gp - g0) / step
    return jac, g0, metas, coords


def analyze_jacobian_and_reduce(
    jac: np.ndarray,
    residuals: np.ndarray,
    metas: list[EquationMeta],
    *,
    rank_rtol: float = 1e-6,
    consistency_tol_mm: float = 0.05,
) -> JacobianReductionReport:
    """Rank-Revealing Column-Pivoted QR + SVD virtual constraint elimination & over-constraint conflict locator."""
    m, n = jac.shape
    if m == 0:
        return JacobianReductionReport(
            total_variables=n,
            total_equations=0,
            numerical_rank=0,
            actual_dof=n,
            independent_row_indices=[],
            virtual_redundant_constraints=[],
            overconstraint_conflicts=[],
            singular_values=[],
            max_residual_mm=0.0,
            nullspace_basis=np.eye(n, dtype=np.float64),
        )
    if n == 0:
        conflicts = []
        virtuals = []
        for idx, meta in enumerate(metas):
            r_abs = abs(float(residuals[idx]))
            if r_abs > consistency_tol_mm:
                conflicts.append(
                    OverConstraintConflict(
                        conflict_index=len(conflicts) + 1,
                        residual_mm=r_abs,
                        involved_constraint_ids=[meta.constraint_id],
                        involved_part_pairs=[(meta.parent_instance_id, meta.child_instance_id)],
                        message=f"Fixed-body constraint {meta.constraint_id} ({meta.eq_name}) violated by {r_abs:.3f}mm",
                    )
                )
            else:
                virtuals.append(
                    VirtualConstraintRecord(
                        constraint_id=meta.constraint_id,
                        constraint_kind=meta.constraint_kind,
                        eq_name=meta.eq_name,
                        parent_instance_id=meta.parent_instance_id,
                        child_instance_id=meta.child_instance_id,
                        residual_mm=r_abs,
                    )
                )
        return JacobianReductionReport(
            total_variables=0,
            total_equations=m,
            numerical_rank=0,
            actual_dof=0,
            independent_row_indices=[],
            virtual_redundant_constraints=virtuals,
            overconstraint_conflicts=conflicts,
            singular_values=[],
            max_residual_mm=float(np.max(np.abs(residuals))) if m else 0.0,
            nullspace_basis=np.zeros((0, 0), dtype=np.float64),
        )

    # Optional native C++20 Eigen3 QR/SVD fast path when asm_kernel was built with ASM_KERNEL_WITH_EIGEN=ON
    if (
        _native_cpp_kernel is not None
        and hasattr(_native_cpp_kernel, "has_eigen_support")
        and _native_cpp_kernel.has_eigen_support()
    ):
        native_out = _native_cpp_kernel.reduce_jacobian_eigen(
            np.ascontiguousarray(jac, dtype=np.float64).ravel().tolist(),
            int(m),
            int(n),
            np.ascontiguousarray(residuals, dtype=np.float64).tolist(),
            float(rank_rtol),
            float(consistency_tol_mm),
        )
        rank = int(native_out.numerical_rank)
        actual_dof = int(native_out.actual_dof)
        _, _, vt_mat = svd(jac, full_matrices=True)
        nullspace = vt_mat[rank:, :].T if actual_dof > 0 else np.zeros((n, 0), dtype=np.float64)
        virtual_records = [
            VirtualConstraintRecord(
                constraint_id=metas[r_idx].constraint_id,
                constraint_kind=metas[r_idx].constraint_kind,
                eq_name=metas[r_idx].eq_name,
                parent_instance_id=metas[r_idx].parent_instance_id,
                child_instance_id=metas[r_idx].child_instance_id,
                residual_mm=abs(float(residuals[r_idx])),
            )
            for r_idx in native_out.virtual_redundant_rows
        ]
        conflicts = []
        for diag in native_out.overconstraint_conflicts:
            active_rows = list(diag.involved_row_indices)
            c_ids = list(dict.fromkeys(metas[r_idx].constraint_id for r_idx in active_rows))
            pairs = list(
                dict.fromkeys(
                    (metas[r_idx].parent_instance_id, metas[r_idx].child_instance_id)
                    for r_idx in active_rows
                )
            )
            pair_str = ", ".join(f"{a}<->{b}" for a, b in pairs)
            conflicts.append(
                OverConstraintConflict(
                    conflict_index=int(diag.conflict_index),
                    residual_mm=float(diag.residual_mm),
                    involved_constraint_ids=c_ids,
                    involved_part_pairs=pairs,
                    message=(
                        f"Geometric over-constraint contradiction ({diag.residual_mm:.3f}mm) between {pair_str} "
                        f"[{', '.join(c_ids)}]"
                    ),
                )
            )
        return JacobianReductionReport(
            total_variables=n,
            total_equations=m,
            numerical_rank=rank,
            actual_dof=actual_dof,
            independent_row_indices=list(native_out.independent_rows),
            virtual_redundant_constraints=virtual_records,
            overconstraint_conflicts=conflicts,
            singular_values=[float(v) for v in native_out.singular_values],
            max_residual_mm=float(np.max(np.abs(residuals))) if m else 0.0,
            nullspace_basis=nullspace,
        )

    # 1. Full SVD: J = U * diag(S) * Vt
    u_mat, s_vals, vt_mat = svd(jac, full_matrices=True)
    sigma_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
    tol = max(sigma_max, 1.0) * rank_rtol
    rank = int(np.sum(s_vals > tol))
    actual_dof = max(0, n - rank)
    nullspace = vt_mat[rank:, :].T if actual_dof > 0 else np.zeros((n, 0), dtype=np.float64)

    # 2. Column-Pivoted QR on J^T to select r linearly independent equation rows!
    _, _, piv = qr(jac.T, pivoting=True)
    independent_rows = sorted(int(i) for i in piv[:rank])
    dependent_rows = sorted(int(i) for i in piv[rank:])

    # 3. Check Left-Nullspace consistency U[:, rank:]^T * g(q) to separate benign virtual constraints vs true conflicts
    virtual_records: list[VirtualConstraintRecord] = []
    conflicts: list[OverConstraintConflict] = []

    if m > rank:
        u_left_null = u_mat[:, rank:]  # shape (m, m - rank)
        inconsistency_proj = u_left_null.T @ residuals  # shape (m - rank,)

        conflict_row_set: set[int] = set()
        for k in range(u_left_null.shape[1]):
            c_mag = abs(float(inconsistency_proj[k]))
            if c_mag > consistency_tol_mm:
                col_vec = u_left_null[:, k]
                max_w = float(np.max(np.abs(col_vec)))
                active_rows = [
                    r_idx for r_idx in range(m) if abs(float(col_vec[r_idx])) >= 0.12 * max_w
                ]
                conflict_row_set.update(active_rows)
                c_ids = list(dict.fromkeys(metas[r_idx].constraint_id for r_idx in active_rows))
                pairs = list(
                    dict.fromkeys(
                        (metas[r_idx].parent_instance_id, metas[r_idx].child_instance_id)
                        for r_idx in active_rows
                    )
                )
                pair_str = ", ".join(f"{a}<->{b}" for a, b in pairs)
                conflicts.append(
                    OverConstraintConflict(
                        conflict_index=len(conflicts) + 1,
                        residual_mm=c_mag,
                        involved_constraint_ids=c_ids,
                        involved_part_pairs=pairs,
                        message=(
                            f"Geometric over-constraint contradiction ({c_mag:.3f}mm) between {pair_str} "
                            f"[{', '.join(c_ids)}]"
                        ),
                    )
                )

        # Every linearly dependent row NOT part of a contradiction is a benign virtual constraint!
        for r_idx in dependent_rows:
            if r_idx in conflict_row_set:
                continue
            meta = metas[r_idx]
            virtual_records.append(
                VirtualConstraintRecord(
                    constraint_id=meta.constraint_id,
                    constraint_kind=meta.constraint_kind,
                    eq_name=meta.eq_name,
                    parent_instance_id=meta.parent_instance_id,
                    child_instance_id=meta.child_instance_id,
                    residual_mm=abs(float(residuals[r_idx])),
                )
            )

    return JacobianReductionReport(
        total_variables=n,
        total_equations=m,
        numerical_rank=rank,
        actual_dof=actual_dof,
        independent_row_indices=independent_rows,
        virtual_redundant_constraints=virtual_records,
        overconstraint_conflicts=conflicts,
        singular_values=[float(v) for v in s_vals],
        max_residual_mm=float(np.max(np.abs(residuals))) if m else 0.0,
        nullspace_basis=nullspace,
    )
