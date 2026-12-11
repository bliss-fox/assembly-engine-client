"""L4-A Statically Indeterminate 6-DOF `ChLinkBushing` Elastic Compliance & Support Reaction Solver.

Compiles parallel/redundant load-bearing Ports (e.g., 4 linear rail carriages, twin bearings,
multi-bolt flanges) via their 6x6 stiffness/damping matrices `(K_6x6, C_6x6)` into an exact
statically indeterminate structural equilibrium solver:
  - Outputs individual support 3D reaction force F_s(t) [N] & overturning moment M_s(t) [N·m];
  - Outputs body COM elastic sag & cantilevered tip elastic deflection (Δx [mm], Δθ [rad])
    ready for injection into M4 L4-B tight-fit contact insertion;
  - Outputs Coulomb dry friction resistance ∑ μ_s ||F_{s,⊥}|| along the free guideway axis!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ..domain.ports import StiffnessMatrix6x6


@dataclass(frozen=True)
class BushingSupportInput:
    """One redundant Port compiled as a 6-DOF ChLinkBushing compliant force element."""

    support_id: str
    label: str
    world_position_mm: tuple[float, float, float]
    # 3x3 world orientation columns [x_axis, y_axis, z_axis] of the Port frame
    world_rotation: np.ndarray
    stiffness: StiffnessMatrix6x6
    friction_coeff: float = 0.015  # Typical linear guideway rolling friction mu (~0.005..0.02)


@dataclass(frozen=True)
class SupportReaction:
    support_id: str
    label: str
    world_position_mm: tuple[float, float, float]
    # Force exerted BY the support ON the moving body in world frame [N]
    reaction_force_world_n: tuple[float, float, float]
    # Overturning moment exerted BY the support ON the moving body in world frame [N·m]
    reaction_moment_world_nm: tuple[float, float, float]
    normal_load_n: float
    friction_force_n: float
    local_deflection_um: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "support_id": self.support_id,
            "label": self.label,
            "world_position_mm": [round(v, 3) for v in self.world_position_mm],
            "reaction_force_world_n": [round(v, 3) for v in self.reaction_force_world_n],
            "reaction_moment_world_nm": [round(v, 5) for v in self.reaction_moment_world_nm],
            "normal_load_n": round(self.normal_load_n, 3),
            "friction_force_n": round(self.friction_force_n, 4),
            "local_deflection_um": [round(v, 3) for v in self.local_deflection_um],
        }


@dataclass(frozen=True)
class BushingFrameResult:
    com_deflection_mm: tuple[float, float, float]
    com_rotation_mrad: tuple[float, float, float]
    tip_deflection_mm: tuple[float, float, float]
    tip_rotation_mrad: tuple[float, float, float]
    total_friction_n: float
    max_support_load_n: float
    reactions: list[SupportReaction]

    def to_dict(self) -> dict[str, Any]:
        return {
            "com_deflection_mm": [round(v, 6) for v in self.com_deflection_mm],
            "com_rotation_mrad": [round(v, 5) for v in self.com_rotation_mrad],
            "tip_deflection_mm": [round(v, 6) for v in self.tip_deflection_mm],
            "tip_rotation_mrad": [round(v, 5) for v in self.tip_rotation_mrad],
            "total_friction_n": round(self.total_friction_n, 4),
            "max_support_load_n": round(self.max_support_load_n, 3),
            "reactions": [r.to_dict() for r in self.reactions],
        }


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -z, y],
            [z, 0.0, -x],
            [-y, x, 0.0],
        ],
        dtype=np.float64,
    )


def solve_bushing_equilibrium(
    *,
    supports: list[BushingSupportInput],
    com_world_mm: np.ndarray,
    net_force_world_n: np.ndarray,
    net_moment_about_com_nmm: np.ndarray,
    free_drive_axis_world: np.ndarray | None = None,
    tip_world_mm: np.ndarray | None = None,
) -> BushingFrameResult:
    """Solve statically indeterminate 6-DOF elastic equilibrium across N `ChLinkBushing` supports.

    Units:
      - Positions in mm, forces in N, moments in N·mm, K_trans in N/mm, K_rot in N·mm/rad.
      - Solved body displacement `u = [dx, dy, dz (mm), rx, ry, rz (rad)]`.
      - Support `s` experiences local displacement `u_loc = R_s^T * G_s * u` and applies elastic
        restoring wrench `W_s = -R_s * K_s * u_loc` onto the moving body (so ∑ W_s + W_applied = 0).
    """
    if not supports:
        zero3 = (0.0, 0.0, 0.0)
        return BushingFrameResult(
            com_deflection_mm=zero3,
            com_rotation_mrad=zero3,
            tip_deflection_mm=zero3,
            tip_rotation_mrad=zero3,
            total_friction_n=0.0,
            max_support_load_n=0.0,
            reactions=[],
        )

    k_sys = np.zeros((6, 6), dtype=np.float64)
    support_maps: list[tuple[BushingSupportInput, np.ndarray, np.ndarray, np.ndarray]] = []

    for sup in supports:
        r_vec = np.asarray(sup.world_position_mm, dtype=np.float64) - com_world_mm
        # Kinematic map G_s mapping COM twist [dp_com, dtheta] -> support twist [dp_s, dtheta]
        # dp_s = dp_com + dtheta x r_vec = dp_com - [r_vec]_x dtheta
        g_s = np.zeros((6, 6), dtype=np.float64)
        g_s[:3, :3] = np.eye(3)
        g_s[:3, 3:] = -_skew(r_vec)
        g_s[3:, 3:] = np.eye(3)

        rot_6 = np.zeros((6, 6), dtype=np.float64)
        rot_6[:3, :3] = sup.world_rotation
        rot_6[3:, 3:] = sup.world_rotation

        k_loc = np.asarray(sup.stiffness.k_matrix, dtype=np.float64)
        # Transform local 6x6 stiffness to world COM coordinates
        k_world = rot_6 @ k_loc @ rot_6.T
        k_sys += g_s.T @ k_world @ g_s
        support_maps.append((sup, g_s, rot_6, k_loc))

    # Applied external + gravity + inertial wrench at COM: [F_x, F_y, F_z (N), M_x, M_y, M_z (N*mm)]
    w_applied = np.concatenate([net_force_world_n, net_moment_about_com_nmm])

    # If the body has a free kinematic drive axis (e.g., X linear guideway where K_z_local == 0),
    # the drive actuator (ballscrew) reacts the axial component along free_drive_axis_world while
    # the bushings react all 5 remaining DOFs (transverse + pitch + roll + yaw)!
    if free_drive_axis_world is not None:
        a_dir = np.asarray(free_drive_axis_world, dtype=np.float64)
        a_norm = float(np.linalg.norm(a_dir))
        if a_norm > 1e-12:
            a_u = a_dir / a_norm
            # Remove axial drive force component reacted by the motor/screw and add axial actuator stiffness
            # only on the single drive coordinate so the 6x6 solve is strictly SPD!
            f_axial = float(np.dot(w_applied[:3], a_u))
            w_applied[:3] = w_applied[:3] - f_axial * a_u
            k_drive_lock = 1.0e8 * np.outer(a_u, a_u)
            k_sys[:3, :3] += k_drive_lock

    # Solve K_sys * u = w_applied robustly via SVD pseudo-inverse (immune to tiny rank-deficiency)
    u_vec, *_ = np.linalg.lstsq(k_sys + np.diag([1e-6, 1e-6, 1e-6, 1e-3, 1e-3, 1e-3]), w_applied, rcond=1e-12)
    dp_com = u_vec[:3]
    dtheta = u_vec[3:]

    # Compute cantilevered end-effector / tip elastic pose deviation (Δx_tip, Δθ_tip) for L4-B handoff!
    if tip_world_mm is not None:
        r_tip = np.asarray(tip_world_mm, dtype=np.float64) - com_world_mm
        dp_tip = dp_com + np.cross(dtheta, r_tip)
    else:
        dp_tip = dp_com.copy()

    # Back-substitute into every individual ChLinkBushing support to compute exact reaction forces & moments!
    reactions: list[SupportReaction] = []
    total_friction = 0.0
    max_load = 0.0

    for sup, g_s, rot_6, k_loc in support_maps:
        u_world_s = g_s @ u_vec
        u_local_s = rot_6.T @ u_world_s
        # Elastic restoring wrench exerted BY support ON body in local frame: W_loc = -K_loc * u_loc
        w_local_s = -(k_loc @ u_local_s)
        w_world_s = rot_6 @ w_local_s
        f_world_n = w_world_s[:3]
        m_world_nm = w_world_s[3:] * 1e-3  # N*mm -> N*m

        # Normal load perpendicular to free drive axis (drives dry Coulomb guideway friction!)
        if free_drive_axis_world is not None and float(np.linalg.norm(free_drive_axis_world)) > 1e-12:
            a_u = free_drive_axis_world / float(np.linalg.norm(free_drive_axis_world))
            f_perp = f_world_n - float(np.dot(f_world_n, a_u)) * a_u
            normal_load = float(np.linalg.norm(f_perp))
        else:
            normal_load = float(np.linalg.norm(f_world_n))

        fric_n = sup.friction_coeff * normal_load
        total_friction += fric_n
        max_load = max(max_load, normal_load)

        reactions.append(
            SupportReaction(
                support_id=sup.support_id,
                label=sup.label,
                world_position_mm=sup.world_position_mm,
                reaction_force_world_n=(float(f_world_n[0]), float(f_world_n[1]), float(f_world_n[2])),
                reaction_moment_world_nm=(float(m_world_nm[0]), float(m_world_nm[1]), float(m_world_nm[2])),
                normal_load_n=normal_load,
                friction_force_n=fric_n,
                local_deflection_um=(
                    float(u_local_s[0] * 1000.0),
                    float(u_local_s[1] * 1000.0),
                    float(u_local_s[2] * 1000.0),
                ),
            )
        )

    return BushingFrameResult(
        com_deflection_mm=(float(dp_com[0]), float(dp_com[1]), float(dp_com[2])),
        com_rotation_mrad=(float(dtheta[0] * 1000.0), float(dtheta[1] * 1000.0), float(dtheta[2] * 1000.0)),
        tip_deflection_mm=(float(dp_tip[0]), float(dp_tip[1]), float(dp_tip[2])),
        tip_rotation_mrad=(float(dtheta[0] * 1000.0), float(dtheta[1] * 1000.0), float(dtheta[2] * 1000.0)),
        total_friction_n=total_friction,
        max_support_load_n=max_load,
        reactions=reactions,
    )
