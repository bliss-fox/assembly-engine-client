"""L4-A Whole-Machine Electromechanical Multibody Dynamics Engine (Chrono::Cascade + ChLinkBushing Architecture).

Executes full-cycle time-domain rigid+compliant dynamics:
1. Extracts exact OCCT 7.9 mass & 3x3 inertia tensors from each part's B-Rep solid (`TopoDS_Shape`);
2. Compiles redundant load-bearing Ports (`rail-carriage`, `bearing-bore`, `bolted-plane`) via
   `(K_6x6, C_6x6)` into `ChLinkBushing` statically indeterminate force elements;
3. Generates industrial motion profiles (`s_curve` / `trapezoidal` / `triangular`) over an
   out-dwell-return cycle and solves at every time step:
     - Exact coupled SE(3) poses (superimposing elastic cantilever sag Δx, Δθ),
     - Individual support 3D reaction force vectors F_s(t) & overturning moments M_s(t),
     - Dry guideway friction + external process load + reflected rotating inertia,
     - Real dynamic motor torque time series τ(t) & speed ω(t);
4. Evaluates exact motor τ(t)-ω(t) continuous/peak envelope & contiguous overload duration!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
from OCP.TopoDS import TopoDS_Shape

from ..domain.math3d import (
    Transform3D,
    compose_transform,
    invert_transform,
    make_orthonormal_frame,
    mat3_to_quat_xyzw,
    transform_point,
    unit_vec3,
)
from ..domain.ports import default_stiffness_for_interface
from ..domain.scene_graph import AssemblyDocument
from ..kernel.occt_backend import BRepKernel
from ..l2.jacobian_reducer import so3_exp
from ..l2.kinematics_solver import solve_mechanism
from .bushing_solver import BushingFrameResult, BushingSupportInput, solve_bushing_equilibrium
from .motor_envelope import (
    MotorCurveSpec,
    MotorEnvelopeReport,
    evaluate_motor_envelope,
    get_motor_preset,
)


@dataclass
class DynamicsSimulationConfig:
    drive_joint_id: str | None = None
    motor_preset_id: str = "servo_400w_standard"
    profile: str = "trapezoidal"  # "trapezoidal" | "s_curve" | "triangular"
    stroke_start_mm: float = 0.0
    stroke_end_mm: float = 110.0
    move_time_s: float = 0.45
    dwell_time_s: float = 0.15
    include_return_move: bool = True
    steps: int = 61
    # External payload mounted on moving carriage/gantry (e.g., cantilever gripper + workpiece)
    payload_mass_kg: float = 4.5
    payload_offset_local_mm: tuple[float, float, float] = (0.0, 85.0, 90.0)  # Off-center cantilever!
    process_opposing_force_n: float = 25.0
    gravity_m_s2: tuple[float, float, float] = (0.0, 0.0, -9.80665)
    guide_friction_mu: float = 0.015
    screw_efficiency: float = 0.90
    preload_torque_nm: float = 0.04

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> DynamicsSimulationConfig:
        if not data:
            return cls()
        po = data.get("payload_offset_local_mm") or (0.0, 85.0, 90.0)
        gv = data.get("gravity_m_s2") or (0.0, 0.0, -9.80665)
        return cls(
            drive_joint_id=data.get("drive_joint_id"),
            motor_preset_id=str(data.get("motor_preset_id") or "servo_400w_standard"),
            profile=str(data.get("profile") or "trapezoidal"),
            stroke_start_mm=float(data.get("stroke_start_mm", 0.0)),
            stroke_end_mm=float(data.get("stroke_end_mm", 110.0)),
            move_time_s=max(0.05, float(data.get("move_time_s", 0.45))),
            dwell_time_s=max(0.0, float(data.get("dwell_time_s", 0.15))),
            include_return_move=bool(data.get("include_return_move", True)),
            steps=max(11, min(241, int(data.get("steps", 61)))),
            payload_mass_kg=max(0.0, float(data.get("payload_mass_kg", 4.5))),
            payload_offset_local_mm=(float(po[0]), float(po[1]), float(po[2])),
            process_opposing_force_n=float(data.get("process_opposing_force_n", 25.0)),
            gravity_m_s2=(float(gv[0]), float(gv[1]), float(gv[2])),
            guide_friction_mu=max(0.0, float(data.get("guide_friction_mu", 0.015))),
            screw_efficiency=max(0.2, min(1.0, float(data.get("screw_efficiency", 0.90)))),
            preload_torque_nm=max(0.0, float(data.get("preload_torque_nm", 0.04))),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "drive_joint_id": self.drive_joint_id,
            "motor_preset_id": self.motor_preset_id,
            "profile": self.profile,
            "stroke_start_mm": self.stroke_start_mm,
            "stroke_end_mm": self.stroke_end_mm,
            "move_time_s": self.move_time_s,
            "dwell_time_s": self.dwell_time_s,
            "include_return_move": self.include_return_move,
            "steps": self.steps,
            "payload_mass_kg": self.payload_mass_kg,
            "payload_offset_local_mm": list(self.payload_offset_local_mm),
            "process_opposing_force_n": self.process_opposing_force_n,
            "gravity_m_s2": list(self.gravity_m_s2),
            "guide_friction_mu": self.guide_friction_mu,
            "screw_efficiency": self.screw_efficiency,
            "preload_torque_nm": self.preload_torque_nm,
        }


@dataclass
class DynamicsFrame:
    frame_index: int
    time_s: float
    phase: str  # "outbound" | "dwell" | "return"
    stroke_mm: float
    velocity_mm_s: float
    acceleration_mm_s2: float
    motor_speed_rpm: float
    motor_torque_nm: float
    axial_thrust_n: float
    bushing: BushingFrameResult
    poses: dict[str, Transform3D] = field(repr=False)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "time_s": round(self.time_s, 4),
            "phase": self.phase,
            "stroke_mm": round(self.stroke_mm, 3),
            "velocity_mm_s": round(self.velocity_mm_s, 2),
            "acceleration_mm_s2": round(self.acceleration_mm_s2, 1),
            "motor_speed_rpm": round(self.motor_speed_rpm, 2),
            "motor_torque_nm": round(self.motor_torque_nm, 5),
            "axial_thrust_n": round(self.axial_thrust_n, 3),
            "bushing": self.bushing.to_dict(),
        }


@dataclass
class L4ADynamicsResult:
    backend: str
    drive_joint_id: str
    moving_body_id: str
    total_duration_s: float
    moving_structure_mass_kg: float
    total_translating_mass_kg: float
    equivalent_motor_inertia_kg_m2: float
    effective_lead_mm_per_motor_rev: float
    max_tip_deflection_um: float
    max_tip_tilt_mrad: float
    max_support_reaction_n: float
    # Worst-case cantilever elastic pose deviation (Δx_mm, Δθ_mrad) ready for M4 L4-B handoff!
    l4b_handoff_deflection_mm: tuple[float, float, float]
    l4b_handoff_tilt_mrad: tuple[float, float, float]
    body_mass_properties: dict[str, dict[str, Any]]
    motor_envelope: MotorEnvelopeReport
    config: DynamicsSimulationConfig
    elapsed_ms: float
    frames: list[DynamicsFrame]

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "drive_joint_id": self.drive_joint_id,
            "moving_body_id": self.moving_body_id,
            "total_duration_s": round(self.total_duration_s, 4),
            "moving_structure_mass_kg": round(self.moving_structure_mass_kg, 4),
            "total_translating_mass_kg": round(self.total_translating_mass_kg, 4),
            "equivalent_motor_inertia_kg_m2": round(self.equivalent_motor_inertia_kg_m2, 8),
            "effective_lead_mm_per_motor_rev": round(self.effective_lead_mm_per_motor_rev, 4),
            "max_tip_deflection_um": round(self.max_tip_deflection_um, 3),
            "max_tip_tilt_mrad": round(self.max_tip_tilt_mrad, 4),
            "max_support_reaction_n": round(self.max_support_reaction_n, 3),
            "l4b_handoff_deflection_mm": [round(v, 6) for v in self.l4b_handoff_deflection_mm],
            "l4b_handoff_tilt_mrad": [round(v, 5) for v in self.l4b_handoff_tilt_mrad],
            "body_mass_properties": self.body_mass_properties,
            "motor_envelope": self.motor_envelope.to_dict(),
            "config": self.config.to_dict(),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "frames": [f.summary_dict() for f in self.frames],
        }


def _eval_unit_move(u: float, profile: str) -> tuple[float, float, float]:
    """Evaluate normalized 0->1 rest-to-rest move `(pos(u), dpos/du, d2pos/du2)` on u in [0, 1]."""
    u = max(0.0, min(1.0, u))
    if profile == "s_curve":
        # 5th-order minimum-jerk polynomial s(u) = 10 u^3 - 15 u^4 + 6 u^5 (C2 continuous acceleration!)
        s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
        ds = 30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4
        d2s = 60.0 * u - 180.0 * u**2 + 120.0 * u**3
        return s, ds, d2s
    if profile == "triangular":
        # Symmetric 50% accel / 50% decel triangular velocity profile
        if u <= 0.5:
            return 2.0 * u**2, 4.0 * u, 4.0
        w = 1.0 - u
        return 1.0 - 2.0 * w**2, 4.0 * w, -4.0
    # Default: symmetric trapezoidal profile (25% accel, 50% cruise, 25% decel)
    a = 1.0 / (0.25 * 0.75)  # 16/3
    v_cruise = 1.0 / 0.75  # 4/3
    if u < 0.25:
        return 0.5 * a * u**2, a * u, a
    if u <= 0.75:
        return 0.5 * a * (0.25**2) + v_cruise * (u - 0.25), v_cruise, 0.0
    w = 1.0 - u
    return 1.0 - 0.5 * a * w**2, a * w, -a


def _sample_cycle(
    t: float, cfg: DynamicsSimulationConfig
) -> tuple[str, float, float, float]:
    """Return `(phase, stroke_mm, velocity_mm_s, acceleration_mm_s2)` at time `t`."""
    dist = cfg.stroke_end_mm - cfg.stroke_start_mm
    tm = cfg.move_time_s
    td = cfg.dwell_time_s
    if t <= tm:
        s, ds, d2s = _eval_unit_move(t / tm, cfg.profile)
        return "outbound", cfg.stroke_start_mm + dist * s, (dist / tm) * ds, (dist / (tm**2)) * d2s
    if t <= tm + td or not cfg.include_return_move:
        return "dwell", cfg.stroke_end_mm, 0.0, 0.0
    u_ret = (t - tm - td) / tm
    s, ds, d2s = _eval_unit_move(u_ret, cfg.profile)
    return "return", cfg.stroke_end_mm - dist * s, -(dist / tm) * ds, -(dist / (tm**2)) * d2s


def _rotational_inertia_about_axis(
    inertia_tensor_3x3: list[list[float]],
    local_axis: tuple[float, float, float],
) -> float:
    """Compute scalar moment of inertia I_axis = u^T * I * u about an arbitrary unit rotation axis."""
    u = unit_vec3(local_axis)
    mat = np.asarray(inertia_tensor_3x3, dtype=np.float64)
    val = float(u @ mat @ u)
    return max(0.0, val)


def run_l4a_dynamics(
    doc: AssemblyDocument,
    evaluated_shapes: dict[str, TopoDS_Shape],
    kernel: BRepKernel,
    *,
    config: DynamicsSimulationConfig | None = None,
    motor_spec: MotorCurveSpec | None = None,
) -> L4ADynamicsResult:
    """Run full-cycle L4-A electromechanical multibody dynamics + ChLinkBushing reactions + Motor τ-ω check."""
    t0 = time.perf_counter()
    cfg = config or DynamicsSimulationConfig()
    motor = motor_spec or get_motor_preset(cfg.motor_preset_id)

    # 1. Locate primary driven kinematic joint & moving load-bearing body
    joints = list(doc.kinematic_joints.values())
    drive_joint = None
    if cfg.drive_joint_id:
        drive_joint = doc.kinematic_joints.get(cfg.drive_joint_id)
    if drive_joint is None:
        drive_joint = next((j for j in joints if j.is_driven and j.enabled), None)
    if drive_joint is None:
        drive_joint = next((j for j in joints if j.enabled and j.joint_type == "prismatic"), None)
    if drive_joint is None:
        raise ValueError("L4-A dynamics requires an active prismatic drive joint (load M2 Gantry Demo first)")

    moving_body_id = drive_joint.child_instance_id
    moving_inst = doc.instances[moving_body_id]

    # Clamp requested stroke to physical hard limits
    if drive_joint.limit_min is not None:
        cfg.stroke_start_mm = max(cfg.stroke_start_mm, drive_joint.limit_min)
    if drive_joint.limit_max is not None:
        cfg.stroke_end_mm = min(cfg.stroke_end_mm, drive_joint.limit_max)

    # 2. Extract exact OCCT 7.9 mass & 3x3 inertia tensors for every visible body!
    body_mass_props: dict[str, dict[str, Any]] = {}
    for iid, inst in doc.instances.items():
        if not inst.visible:
            continue
        defn = doc.definitions.get(inst.definition_id)
        shape = evaluated_shapes.get(inst.definition_id)
        if defn is None or shape is None:
            continue
        mp = kernel.compute_inertia_properties(shape, density_kg_m3=defn.density_kg_m3)
        body_mass_props[iid] = mp

    # Aggregate mass & COM of moving body + any rigidly attached auto-fasteners owned by it
    moving_def = doc.definitions[moving_inst.definition_id]
    owned_mods = {m.op_id for m in moving_def.modifiers}
    attached_ids = [moving_body_id] + [
        iid
        for iid, ins in doc.instances.items()
        if ins.visible and ins.owner_modifier_id in owned_mods
    ]

    struct_mass_kg = sum(body_mass_props[iid]["mass_kg"] for iid in attached_ids if iid in body_mass_props)
    struct_mass_kg = max(struct_mass_kg, 0.05)
    local_com_mm = np.asarray(
        body_mass_props.get(moving_body_id, {}).get("center_of_mass_mm", (0.0, 0.0, 30.0)),
        dtype=np.float64,
    )
    total_mass_kg = struct_mass_kg + cfg.payload_mass_kg

    # 3. Discover drivetrain transmission ratios (ballscrew lead + timing belt/gear ratio) & rotating inertias!
    screw_lead_mm = 10.0
    belt_ratio = 1.0  # theta_screw / theta_motor
    screw_body_id: str | None = None
    motor_body_id: str | None = None
    screw_local_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    motor_local_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    actuator_line_point_world: np.ndarray | None = None

    screw_cpl = next(
        (c for c in doc.couplings.values() if c.enabled and c.coupling_type == "screw" and c.joint_b_id == drive_joint.joint_id),
        None,
    )
    if screw_cpl is not None:
        screw_lead_mm = float(screw_cpl.lead_mm)
        j_screw = doc.kinematic_joints.get(screw_cpl.joint_a_id)
        if j_screw:
            screw_body_id = j_screw.child_instance_id
            s_inst = doc.instances.get(screw_body_id)
            if s_inst:
                s_port = doc.definitions[s_inst.definition_id].get_port(j_screw.child_port_uuid)
                if s_port is not None:
                    screw_local_axis = s_port.z_axis
            p_s_inst = doc.instances.get(j_screw.parent_instance_id)
            if p_s_inst:
                p_s_port = doc.definitions[p_s_inst.definition_id].get_port(j_screw.parent_port_uuid)
                if p_s_port is not None:
                    actuator_line_point_world = np.asarray(
                        transform_point(p_s_inst.transform, p_s_port.origin_mm), dtype=np.float64
                    )
        belt_cpl = next(
            (
                c
                for c in doc.couplings.values()
                if c.enabled and c.coupling_type in ("belt", "gear") and c.joint_b_id == screw_cpl.joint_a_id
            ),
            None,
        )
        if belt_cpl is not None:
            belt_ratio = abs(float(belt_cpl.ratio))
            j_motor = doc.kinematic_joints.get(belt_cpl.joint_a_id)
            if j_motor:
                motor_body_id = j_motor.child_instance_id
                m_inst = doc.instances.get(motor_body_id)
                if m_inst:
                    m_port = doc.definitions[m_inst.definition_id].get_port(j_motor.child_port_uuid)
                    if m_port is not None:
                        motor_local_axis = m_port.z_axis

    # Effective linear advance per 1 revolution of the motor shaft: L_eff = lead * (theta_screw / theta_motor)
    effective_lead_mm = screw_lead_mm * belt_ratio
    effective_lead_m = effective_lead_mm * 1e-3

    # Exact rotating inertia reflected to motor shaft (kg*m^2) projected onto EACH shaft's true rotation axis!
    j_screw_axis = 0.0
    if screw_body_id and screw_body_id in body_mass_props:
        j_screw_axis = _rotational_inertia_about_axis(
            body_mass_props[screw_body_id]["inertia_tensor_kg_m2"], screw_local_axis
        )
    j_motor_pulley_axis = 0.0
    if motor_body_id and motor_body_id in body_mass_props:
        j_motor_pulley_axis = _rotational_inertia_about_axis(
            body_mass_props[motor_body_id]["inertia_tensor_kg_m2"], motor_local_axis
        )
    j_reflected_trans = total_mass_kg * (effective_lead_m / (2.0 * math.pi)) ** 2
    j_eq_motor = (
        motor.rotor_inertia_kg_m2
        + j_motor_pulley_axis
        + j_screw_axis * (belt_ratio**2)
        + j_reflected_trans
    )

    # 4. Identify ALL parallel load-bearing supports on moving_body_id -> compile as `ChLinkBushing` elements!
    support_joints = [
        j
        for j in joints
        if j.enabled and j.child_instance_id == moving_body_id and j.joint_type in ("prismatic", "revolute", "coincident", "relative_fixed")
    ]

    # 5. Time-domain multibody simulation loop
    total_duration_s = (
        2.0 * cfg.move_time_s + cfg.dwell_time_s if cfg.include_return_move else cfg.move_time_s + cfg.dwell_time_s
    )
    n_steps = cfg.steps
    frames: list[DynamicsFrame] = []
    times_s: list[float] = []
    speeds_rpm: list[float] = []
    torques_nm: list[float] = []

    prev_poses: dict[str, Transform3D] | None = None
    prev_u_vec: np.ndarray | None = None
    dt_step_s = total_duration_s / max(n_steps - 1, 1)
    angle_refs_rad: dict[str, float] = {}
    gravity_vec = np.asarray(cfg.gravity_m_s2, dtype=np.float64)

    max_tip_defl_um = 0.0
    max_tip_tilt_mrad = 0.0
    max_support_load = 0.0
    worst_handoff_defl = (0.0, 0.0, 0.0)
    worst_handoff_tilt = (0.0, 0.0, 0.0)

    # Determine drive axis unit vector in world space from parent port
    parent_inst = doc.instances[drive_joint.parent_instance_id]
    parent_port = doc.definitions[parent_inst.definition_id].get_port(drive_joint.parent_port_uuid)
    if parent_port is not None:
        _, _, pz = make_orthonormal_frame(parent_port.z_axis, parent_port.x_axis)
        drive_axis_world = parent_inst.transform.rotation_matrix() @ pz
    else:
        drive_axis_world = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    drive_axis_world = drive_axis_world / max(float(np.linalg.norm(drive_axis_world)), 1e-12)

    for idx in range(n_steps):
        t = total_duration_s * (idx / (n_steps - 1))
        phase, s_mm, v_mm_s, a_mm_s2 = _sample_cycle(t, cfg)

        # Solve L2 exact coupled mechanism poses at stroke s_mm (skip redundant free SVD on frames > 0)
        l2_res = solve_mechanism(
            doc,
            drive_targets={drive_joint.joint_id: s_mm},
            initial_poses=prev_poses,
            angle_refs_rad=angle_refs_rad,
            skip_free_reduction=(idx > 0),
        )
        prev_poses = l2_res.poses
        for jid, val_u in l2_res.joint_coordinates.items():
            jj = doc.kinematic_joints.get(jid)
            if jj and jj.joint_type in ("revolute", "cylindrical"):
                angle_refs_rad[jid] = math.radians(val_u)

        body_tf = l2_res.poses[moving_body_id]
        body_rot = body_tf.rotation_matrix()
        struct_com_w = np.asarray(transform_point(body_tf, local_com_mm), dtype=np.float64)
        payload_pt_w = np.asarray(
            transform_point(body_tf, cfg.payload_offset_local_mm), dtype=np.float64
        )
        # Combined COM of structure + cantilever payload
        com_combined_w = (struct_mass_kg * struct_com_w + cfg.payload_mass_kg * payload_pt_w) / total_mass_kg

        # Build ChLinkBushing support list at current world positions
        supports: list[BushingSupportInput] = []
        for sj in support_joints:
            c_port = moving_def.get_port(sj.child_port_uuid)
            if c_port is None:
                continue
            px, py, pz = make_orthonormal_frame(c_port.z_axis, c_port.x_axis)
            r_port_world = body_rot @ np.column_stack([px, py, pz])
            p_port_world = transform_point(body_tf, c_port.origin_mm)
            stiff = c_port.stiffness or default_stiffness_for_interface(c_port.interface_type)
            supports.append(
                BushingSupportInput(
                    support_id=sj.joint_id,
                    label=sj.label or sj.joint_id,
                    world_position_mm=p_port_world,
                    world_rotation=r_port_world,
                    stiffness=stiff,
                    friction_coeff=cfg.guide_friction_mu,
                )
            )

        # Compute exact gravity + inertial D'Alembert + process opposing wrench at combined COM!
        a_world_m_s2 = (a_mm_s2 * 1e-3) * drive_axis_world
        f_grav_struct = struct_mass_kg * gravity_vec
        f_grav_payload = cfg.payload_mass_kg * gravity_vec
        f_inert_struct = -struct_mass_kg * a_world_m_s2
        f_inert_payload = -cfg.payload_mass_kg * a_world_m_s2
        # Process load & static breakaway friction oppose motion direction (including t=0 step-accel start!)
        if v_mm_s > 1e-4:
            motion_sign = 1.0
        elif v_mm_s < -1e-4:
            motion_sign = -1.0
        elif a_mm_s2 > 1e-3:
            motion_sign = 1.0
        elif a_mm_s2 < -1e-3:
            motion_sign = -1.0
        else:
            motion_sign = 0.0
        f_process = -motion_sign * cfg.process_opposing_force_n * drive_axis_world

        net_force_n = f_grav_struct + f_grav_payload + f_inert_struct + f_inert_payload + f_process
        net_moment_nmm = (
            np.cross(struct_com_w - com_combined_w, f_grav_struct + f_inert_struct)
            + np.cross(payload_pt_w - com_combined_w, f_grav_payload + f_inert_payload + f_process)
        )

        # Compute true actuator force application point on the moving body along the ballscrew axis!
        actuator_pt_w: np.ndarray | None = None
        if actuator_line_point_world is not None:
            # Project combined COM onto the ballscrew axis line to get the instantaneous nut center
            proj_s = float(np.dot(com_combined_w - actuator_line_point_world, drive_axis_world))
            actuator_pt_w = actuator_line_point_world + proj_s * drive_axis_world
        else:
            nut_port = next(
                (p for p in moving_def.ports if p.interface_type == "ballscrew-nut"),
                None,
            )
            if nut_port is not None:
                actuator_pt_w = np.asarray(transform_point(body_tf, nut_port.origin_mm), dtype=np.float64)

        bushing_res = solve_bushing_equilibrium(
            supports=supports,
            com_world_mm=com_combined_w,
            net_force_world_n=net_force_n,
            net_moment_about_com_nmm=net_moment_nmm,
            free_drive_axis_world=drive_axis_world,
            actuator_application_world_mm=actuator_pt_w,
            tip_world_mm=payload_pt_w,
            prev_u_vec=prev_u_vec,
            dt_s=dt_step_s if idx > 0 else None,
        )
        prev_u_vec = np.asarray(bushing_res.u_vec_state, dtype=np.float64)

        # Track worst elastic sag & support load (and capture L4-B handoff boundary condition!)
        tip_mag_um = float(np.linalg.norm(bushing_res.tip_deflection_mm)) * 1000.0
        tilt_mag_mrad = float(np.linalg.norm(bushing_res.tip_rotation_mrad))
        if tip_mag_um >= max_tip_defl_um:
            max_tip_defl_um = tip_mag_um
            worst_handoff_defl = bushing_res.tip_deflection_mm
            worst_handoff_tilt = bushing_res.tip_rotation_mrad
        max_tip_tilt_mrad = max(max_tip_tilt_mrad, tilt_mag_mrad)
        max_support_load = max(max_support_load, bushing_res.max_support_load_n)

        # Compute exact real axial thrust & dynamic motor torque τ(t) + speed ω(t)!
        # F_axial = m * a + F_gravity_along_axis + F_friction_opposing + F_process_opposing
        f_grav_axial = -float(np.dot(f_grav_struct + f_grav_payload, drive_axis_world))
        f_fric_axial = motion_sign * bushing_res.total_friction_n
        f_proc_axial = motion_sign * cfg.process_opposing_force_n
        f_inertial_axial = total_mass_kg * (a_mm_s2 * 1e-3)
        axial_thrust_n = f_inertial_axial + f_grav_axial + f_fric_axial + f_proc_axial

        # Motor kinematics: omega_m [rad/s] = v * (2*pi / L_eff)
        v_m_s = v_mm_s * 1e-3
        a_m_s2 = a_mm_s2 * 1e-3
        omega_motor_rad_s = v_m_s * (2.0 * math.pi / effective_lead_m)
        alpha_motor_rad_s2 = a_m_s2 * (2.0 * math.pi / effective_lead_m)
        motor_rpm = omega_motor_rad_s * (60.0 / (2.0 * math.pi))

        # Forward vs backdrive efficiency on lead screw + rotating inertia + preload drag
        screw_torque_load = axial_thrust_n * (effective_lead_m / (2.0 * math.pi))
        drive_power_sign = (
            screw_torque_load * omega_motor_rad_s
            if abs(omega_motor_rad_s) > 1e-6
            else screw_torque_load * motion_sign
        )
        if drive_power_sign >= 0.0:
            tau_linear = screw_torque_load / cfg.screw_efficiency
        else:
            # Backdriving / regenerative braking uses inverse efficiency (<= 1.0)
            tau_linear = screw_torque_load * cfg.screw_efficiency

        tau_rot_inertia = (
            motor.rotor_inertia_kg_m2 + j_motor_pulley_axis + j_screw_axis * (belt_ratio**2)
        ) * alpha_motor_rad_s2
        tau_preload = motion_sign * cfg.preload_torque_nm
        motor_torque_nm = tau_linear + tau_rot_inertia + tau_preload

        # Superimpose full 6-DOF elastic deflection (translation + tilt about combined COM) onto moving body
        # AND propagate rigidly to attached fasteners so bolts stay locked to the deflected bridge!
        defl_poses = dict(l2_res.poses)
        dx, dy, dz = bushing_res.com_deflection_mm
        dtheta_rad = np.asarray(bushing_res.com_rotation_mrad, dtype=np.float64) * 1e-3
        r_defl = so3_exp(dtheta_rad)
        orig_p = np.asarray(body_tf.translation_mm, dtype=np.float64)
        new_p = com_combined_w + np.array([dx, dy, dz], dtype=np.float64) + r_defl @ (orig_p - com_combined_w)
        new_rot = r_defl @ body_rot
        deflected_body_tf = Transform3D(
            translation_mm=(float(new_p[0]), float(new_p[1]), float(new_p[2])),
            quaternion_xyzw=mat3_to_quat_xyzw(new_rot),
        )
        defl_poses[moving_body_id] = deflected_body_tf
        delta_tf = compose_transform(deflected_body_tf, invert_transform(body_tf))
        for att_id in attached_ids:
            if att_id != moving_body_id and att_id in defl_poses:
                defl_poses[att_id] = compose_transform(delta_tf, defl_poses[att_id])

        times_s.append(t)
        speeds_rpm.append(motor_rpm)
        torques_nm.append(motor_torque_nm)

        frames.append(
            DynamicsFrame(
                frame_index=idx,
                time_s=t,
                phase=phase,
                stroke_mm=s_mm,
                velocity_mm_s=v_mm_s,
                acceleration_mm_s2=a_mm_s2,
                motor_speed_rpm=motor_rpm,
                motor_torque_nm=motor_torque_nm,
                axial_thrust_n=axial_thrust_n,
                bushing=bushing_res,
                poses=defl_poses,
            )
        )

    envelope_report = evaluate_motor_envelope(motor, times_s, speeds_rpm, torques_nm)

    return L4ADynamicsResult(
        backend="l4a_bushing_multibody_occt79",
        drive_joint_id=drive_joint.joint_id,
        moving_body_id=moving_body_id,
        total_duration_s=total_duration_s,
        moving_structure_mass_kg=struct_mass_kg,
        total_translating_mass_kg=total_mass_kg,
        equivalent_motor_inertia_kg_m2=j_eq_motor,
        effective_lead_mm_per_motor_rev=effective_lead_mm,
        max_tip_deflection_um=max_tip_defl_um,
        max_tip_tilt_mrad=max_tip_tilt_mrad,
        max_support_reaction_n=max_support_load,
        l4b_handoff_deflection_mm=worst_handoff_defl,
        l4b_handoff_tilt_mrad=worst_handoff_tilt,
        body_mass_properties=body_mass_props,
        motor_envelope=envelope_report,
        config=cfg,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        frames=frames,
    )
