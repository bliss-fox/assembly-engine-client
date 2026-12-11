"""L4-B Tight-Fit Hydroelastic SDF Contact Insertion & Batched GPU Monte Carlo Engine (NVIDIA Warp GPU / CPU Fallback).

Implements real Whitney Peg-in-Hole contact mechanics + continuous SDF hydroelastic pressure contact:
- Runs native CUDA kernels on NVIDIA GPU (`cuda:0`, e.g., RTX 5060 Ti — zero CUDA Toolkit needed via Warp JIT!)
  with automatic deterministic fallback to multi-core `cpu` (Drake-equivalent hydroelastic contact);
- Directly accepts L4-A cantilevered elastic end-effector deflection `(Δx, Δy, Δθx, Δθy)` as initial boundary conditions;
- Resolves:
    1. Guide-chamfer self-centering (`inserted_smooth`);
    2. Shoulder crash outside chamfer capture zone (`missed_chamfer`);
    3. Two-point opposite-wall Whitney jamming / wedging (`jammed`);
    4. Excessive insertion drag (`force_exceeded`);
- Executes 256–2048 parallel tolerance/misalignment Monte Carlo trials in a single GPU launch!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import threading
import time
from typing import Any

import numpy as np
import warp as wp

from .roi_sdf import LocalPortRoiSdf

_WARP_INIT_LOCK = threading.Lock()
_WARP_INITIALIZED = False


def _ensure_warp_init() -> None:
    """Lazily initialize NVIDIA Warp only when L4-B compute is actually requested."""
    global _WARP_INITIALIZED
    if _WARP_INITIALIZED:
        return
    with _WARP_INIT_LOCK:
        if not _WARP_INITIALIZED:
            wp.init()
            _WARP_INITIALIZED = True

# Outcome integer codes emitted by GPU Warp kernel
OUTCOME_INSERTED_SMOOTH = 0
OUTCOME_MISSED_CHAMFER = 1
OUTCOME_JAMMED = 2
OUTCOME_FORCE_EXCEEDED = 3

OUTCOME_LABELS = {
    OUTCOME_INSERTED_SMOOTH: "inserted_smooth",
    OUTCOME_MISSED_CHAMFER: "missed_chamfer",
    OUTCOME_JAMMED: "jammed",
    OUTCOME_FORCE_EXCEEDED: "force_exceeded",
}


@wp.func
def _bore_sdf_and_grad(
    px: float,
    py: float,
    pz: float,
    hole_r: float,
    chamfer_w: float,
    tan_a: float,
    cos_a: float,
    sin_a: float,
    hole_depth: float,
) -> wp.vec4:
    """Continuous signed distance phi(x,y,z) [mm] & outward unit normal into free space (nx, ny, nz, phi)."""
    r = wp.sqrt(px * px + py * py)
    inv_r = 1.0 / wp.max(r, 1.0e-7)
    rx = px * inv_r
    ry = py * inv_r

    # Above top entry face (z < 0): free air above flat shoulder
    d_above = -pz
    c_h = chamfer_w / wp.max(tan_a, 1.0e-4)

    # Inside cylindrical bore wall (inward radial normal points toward axis: -rx, -ry, 0)
    d_cyl = hole_r - r
    nx_b = -rx
    ny_b = -ry
    nz_b = 0.0
    d_bore = d_cyl

    # Chamfered conical lead-in zone (z <= c_h): flare normal points inward & upward (-rx*cos_a, -ry*cos_a, -sin_a)
    if chamfer_w > 1.0e-5 and pz <= c_h:
        z_clamped = wp.clamp(c_h - pz, 0.0, c_h)
        r_cone = hole_r + z_clamped * tan_a
        d_cone = (r_cone - r) * cos_a
        if d_cone > d_cyl:
            d_bore = d_cone
            nx_b = -rx * cos_a
            ny_b = -ry * cos_a
            nz_b = -sin_a

    # Blind-hole floor at z = hole_depth
    d_bot = hole_depth - pz
    if d_bot < d_bore:
        d_bore = d_bot
        nx_b = 0.0
        ny_b = 0.0
        nz_b = -1.0

    # Outside the chamfer capture lip (r > hole_r + chamfer_w) at/below top surface (pz >= 0):
    # Point is strictly on/under the flat horizontal top shoulder -> pure upward normal (0, 0, -1)!
    if pz >= 0.0 and r > hole_r + chamfer_w:
        return wp.vec4(0.0, 0.0, -1.0, -pz)

    # Union of free air above entry plane (normal = [0, 0, -1]) and bore cavity
    if d_above >= d_bore:
        return wp.vec4(0.0, 0.0, -1.0, d_above)
    return wp.vec4(nx_b, ny_b, nz_b, d_bore)


@wp.func
def _trilinear_sample_3d(
    grid: wp.array3d(dtype=float),
    fx: float,
    fy: float,
    fz: float,
    nx: int,
    ny: int,
    nz: int,
) -> float:
    x0 = wp.clamp(int(wp.floor(fx)), 0, nx - 2)
    y0 = wp.clamp(int(wp.floor(fy)), 0, ny - 2)
    z0 = wp.clamp(int(wp.floor(fz)), 0, nz - 2)
    tx = wp.clamp(fx - float(x0), 0.0, 1.0)
    ty = wp.clamp(fy - float(y0), 0.0, 1.0)
    tz = wp.clamp(fz - float(z0), 0.0, 1.0)

    c000 = grid[x0, y0, z0]
    c100 = grid[x0 + 1, y0, z0]
    c010 = grid[x0, y0 + 1, z0]
    c110 = grid[x0 + 1, y0 + 1, z0]
    c001 = grid[x0, y0, z0 + 1]
    c101 = grid[x0 + 1, y0, z0 + 1]
    c011 = grid[x0, y0 + 1, z0 + 1]
    c111 = grid[x0 + 1, y0 + 1, z0 + 1]

    c00 = c000 * (1.0 - tx) + c100 * tx
    c10 = c010 * (1.0 - tx) + c110 * tx
    c01 = c001 * (1.0 - tx) + c101 * tx
    c11 = c011 * (1.0 - tx) + c111 * tx

    c0 = c00 * (1.0 - ty) + c10 * ty
    c1 = c01 * (1.0 - ty) + c11 * ty
    return c0 * (1.0 - tz) + c1 * tz


@wp.func
def _sample_roi_sdf_grid_and_grad(
    px: float,
    py: float,
    pz: float,
    grid: wp.array3d(dtype=float),
    gmin_x: float,
    gmin_y: float,
    gmin_z: float,
    step_x: float,
    step_y: float,
    step_z: float,
    nx: int,
    ny: int,
    nz: int,
) -> wp.vec4:
    """Query local 3D ROI SDF volume with trilinear interpolation & central-difference normal."""
    fx = (px - gmin_x) / wp.max(step_x, 1.0e-5)
    fy = (py - gmin_y) / wp.max(step_y, 1.0e-5)
    fz = (pz - gmin_z) / wp.max(step_z, 1.0e-5)
    phi = _trilinear_sample_3d(grid, fx, fy, fz, nx, ny, nz)

    eps = float(0.5)
    gx = (_trilinear_sample_3d(grid, fx + eps, fy, fz, nx, ny, nz) - _trilinear_sample_3d(grid, fx - eps, fy, fz, nx, ny, nz)) / wp.max(2.0 * eps * step_x, 1.0e-5)
    gy = (_trilinear_sample_3d(grid, fx, fy + eps, fz, nx, ny, nz) - _trilinear_sample_3d(grid, fx, fy - eps, fz, nx, ny, nz)) / wp.max(2.0 * eps * step_y, 1.0e-5)
    gz = (_trilinear_sample_3d(grid, fx, fy, fz + eps, nx, ny, nz) - _trilinear_sample_3d(grid, fx, fy, fz - eps, nx, ny, nz)) / wp.max(2.0 * eps * step_z, 1.0e-5)
    gn = wp.sqrt(gx * gx + gy * gy + gz * gz)
    if gn > 1.0e-6:
        return wp.vec4(gx / gn, gy / gn, gz / gn, phi)
    return wp.vec4(0.0, 0.0, -1.0, phi)


@wp.kernel
def _peg_in_hole_insertion_kernel(
    hole_diam_arr: wp.array(dtype=float),
    peg_diam_arr: wp.array(dtype=float),
    hole_chamfer_arr: wp.array(dtype=float),
    peg_chamfer_arr: wp.array(dtype=float),
    chamfer_angle_deg: float,
    target_depth_mm: float,
    init_dx_arr: wp.array(dtype=float),
    init_dy_arr: wp.array(dtype=float),
    init_tx_mrad_arr: wp.array(dtype=float),
    init_ty_mrad_arr: wp.array(dtype=float),
    friction_mu_arr: wp.array(dtype=float),
    k_lat_n_mm: float,
    k_tilt_nmm_rad: float,
    k_axial_n_mm: float,
    contact_modulus_n_mm2: float,
    force_limit_n: float,
    rcc_height_mm: float,
    use_roi_grid: int,
    roi_grid: wp.array3d(dtype=float),
    roi_gmin_x: float,
    roi_gmin_y: float,
    roi_gmin_z: float,
    roi_step_x: float,
    roi_step_y: float,
    roi_step_z: float,
    n_steps: int,
    n_sub: int,
    n_rings: int,
    n_ang: int,
    record_trace: int,
    # Outputs per trial
    out_status: wp.array(dtype=int),
    out_peak_force_n: wp.array(dtype=float),
    out_final_depth_mm: wp.array(dtype=float),
    out_final_lat_err_um: wp.array(dtype=float),
    out_jam_depth_mm: wp.array(dtype=float),
    # Optional single-trial trace outputs (size n_steps when record_trace == 1)
    trace_z_cmd: wp.array(dtype=float),
    trace_z_actual: wp.array(dtype=float),
    trace_force_z: wp.array(dtype=float),
    trace_lat_err_mm: wp.array(dtype=float),
    trace_tilt_mrad: wp.array(dtype=float),
):
    tid = wp.tid()

    hole_r = 0.5 * hole_diam_arr[tid]
    peg_r = 0.5 * peg_diam_arr[tid]
    c_hole = wp.max(0.0, hole_chamfer_arr[tid])
    c_peg = wp.max(0.0, peg_chamfer_arr[tid])
    mu = wp.max(0.0, friction_mu_arr[tid])

    ang_rad = chamfer_angle_deg * 0.017453292519943295
    tan_a = wp.tan(ang_rad)
    cos_a = wp.cos(ang_rad)
    sin_a = wp.sin(ang_rad)

    # Initial misaligned pose from L4-A elastic sag + gripper repeatability
    x_nom = init_dx_arr[tid]
    y_nom = init_dy_arr[tid]
    tx_nom = init_tx_mrad_arr[tid] * 0.001  # rad (tilt about X -> shifts Y with Z)
    ty_nom = init_ty_mrad_arr[tid] * 0.001  # rad (tilt about Y -> shifts X with Z)

    # Current peg nose pose (x, y, z) and angular tilt (tx, ty) — explicit float()/int() for Warp dynamic loops
    x = float(x_nom)
    y = float(y_nom)
    tx = float(tx_nom)
    ty = float(ty_nom)
    z_start = float(-2.5)
    z = float(z_start)
    hole_depth = float(target_depth_mm + 4.0)

    # Sample rings along peg shank (s=0 is leading nose chamfer tip; s>0 goes up shank toward gripper!)
    peg_len = float(target_depth_mm + 8.0)
    dz_step = (target_depth_mm - z_start) / float(wp.max(n_steps - 1, 1))

    peak_force = float(0.0)
    jam_depth = float(-1.0)
    stalled_steps = int(0)
    hit_shoulder = int(0)

    # Hydroelastic stiffness per contact sample patch
    patch_stiff = contact_modulus_n_mm2 * 0.35

    for step in range(n_steps):
        z_cmd = z_start + dz_step * float(step)
        z_prev = float(z)
        x_prev = float(x)
        y_prev = float(y)

        fz_push = float(0.0)
        for _sub in range(n_sub):
            # Accumulate hydroelastic SDF contact wrench around peg nose
            fc_x = float(0.0)
            fc_y = float(0.0)
            fc_z = float(0.0)
            mc_x = float(0.0)
            mc_y = float(0.0)

            # Velocity direction estimate for Coulomb friction opposition
            vx = x - x_prev
            vy = y - y_prev
            vz = wp.max(z - z_prev, 0.02)

            for r_i in range(n_rings):
                # Dense ring placement near leading nose & chamfer + smooth upper shank distribution
                s_h = float(0.0)
                if r_i == 0:
                    s_h = float(0.0)
                elif r_i == 1:
                    s_h = wp.max(0.25, c_peg * 0.6)
                elif r_i == 2:
                    s_h = wp.max(0.8, c_peg + 0.2)
                else:
                    frac_r = float(r_i - 2) / float(wp.max(n_rings - 3, 1))
                    s_start = wp.max(1.2, c_peg + 0.5)
                    s_h = s_start + (wp.min(peg_len, target_depth_mm) - s_start) * frac_r

                # Local peg radius tapers across nose guide chamfer
                r_local = float(peg_r)
                if c_peg > 1.0e-5 and s_h < c_peg:
                    r_local = wp.max(0.5, peg_r - (c_peg - s_h) * tan_a)

                # Ring center in bore frame (shank goes in -Z from peg nose z; small angle tilt rotates shank)
                ring_z = z - s_h
                ring_cx = x - ty * s_h
                ring_cy = y + tx * s_h

                for a_i in range(n_ang):
                    phi_ang = float(a_i) * (6.283185307179586 / float(n_ang))
                    ca = wp.cos(phi_ang)
                    sa = wp.sin(phi_ang)

                    px = ring_cx + r_local * ca
                    py = ring_cy + r_local * sa
                    pz = ring_z

                    sdf_n = _bore_sdf_and_grad(
                        px, py, pz, hole_r, c_hole, tan_a, cos_a, sin_a, hole_depth
                    )
                    # When a local 3D Port ROI SDF volume is bound, check for any non-axisymmetric
                    # solid obstruction in the voxel grid (conservative intersection min(phi_analytic, phi_grid))
                    if use_roi_grid == 1:
                        roi_nx = roi_grid.shape[0]
                        roi_ny = roi_grid.shape[1]
                        roi_nz = roi_grid.shape[2]
                        if (
                            px > roi_gmin_x + roi_step_x
                            and py > roi_gmin_y + roi_step_y
                            and pz > roi_gmin_z + roi_step_z
                            and px < roi_gmin_x + float(roi_nx - 2) * roi_step_x
                            and py < roi_gmin_y + float(roi_ny - 2) * roi_step_y
                            and pz < roi_gmin_z + float(roi_nz - 2) * roi_step_z
                        ):
                            grid_n = _sample_roi_sdf_grid_and_grad(
                                px,
                                py,
                                pz,
                                roi_grid,
                                roi_gmin_x,
                                roi_gmin_y,
                                roi_gmin_z,
                                roi_step_x,
                                roi_step_y,
                                roi_step_z,
                                roi_nx,
                                roi_ny,
                                roi_nz,
                            )
                            # Trigger grid wall only when deeper than 1.5*voxel beyond analytic surface
                            # (preserves micron-scale H7/h6 bore clearance while catching macro ROI obstacles!)
                            if grid_n[3] < sdf_n[3] - 1.5 * roi_step_x:
                                sdf_n = grid_n
                    phi = sdf_n[3]
                    if phi < 0.0:
                        pen = -phi
                        nx = sdf_n[0]
                        ny = sdf_n[1]
                        nz = sdf_n[2]

                        fn_mag = patch_stiff * pen
                        fnx = fn_mag * nx
                        fny = fn_mag * ny
                        fnz = fn_mag * nz

                        # Tangential slip velocity for regularized Coulomb dry friction
                        vn = vx * nx + vy * ny + vz * nz
                        vtx = vx - vn * nx
                        vty = vy - vn * ny
                        vtz = vz - vn * nz
                        vt_mag = wp.sqrt(vtx * vtx + vty * vty + vtz * vtz)
                        fric_scale = mu * fn_mag * wp.tanh(vt_mag / 0.04) / wp.max(vt_mag, 1.0e-6)
                        ftx = -fric_scale * vtx
                        fty = -fric_scale * vty
                        ftz = -fric_scale * vtz

                        fx_tot = fnx + ftx
                        fy_tot = fny + fty
                        fz_tot = fnz + ftz

                        fc_x = fc_x + fx_tot
                        fc_y = fc_y + fy_tot
                        fc_z = fc_z + fz_tot

                        # Moment arm from RCC compliance center (x - ty*h_rcc, y + tx*h_rcc, z - h_rcc) -> contact point
                        rx_m = px - (x - ty * rcc_height_mm)
                        ry_m = py - (y + tx * rcc_height_mm)
                        rz_m = pz - (z - rcc_height_mm)
                        mc_x = mc_x + (ry_m * fz_tot - rz_m * fy_tot)
                        mc_y = mc_y + (rz_m * fx_tot - rx_m * fz_tot)

            # Restoring gripper/RCC compliance forces pushing toward (x_nom, y_nom, z_cmd, tx_nom, ty_nom)
            frcc_x = k_lat_n_mm * (x_nom - x)
            frcc_y = k_lat_n_mm * (y_nom - y)
            frcc_z = k_axial_n_mm * (z_cmd - z)
            mrcc_x = k_tilt_nmm_rad * (tx_nom - tx)
            mrcc_y = k_tilt_nmm_rad * (ty_nom - ty)

            # Total residual forces/moments & stable over-damped compliance update
            tot_fx = frcc_x + fc_x
            tot_fy = frcc_y + fc_y
            tot_fz = frcc_z + fc_z
            tot_mx = mrcc_x + mc_x
            tot_my = mrcc_y + mc_y

            # Effective diagonal stiffness for unconditionally stable Jacobi relaxation
            eff_k_lat = k_lat_n_mm + patch_stiff * 8.0
            eff_k_ax = k_axial_n_mm + patch_stiff * 8.0
            eff_k_rot = k_tilt_nmm_rad + patch_stiff * 400.0

            dtx = wp.clamp(0.45 * tot_mx / eff_k_rot, -0.008, 0.008)
            dty = wp.clamp(0.45 * tot_my / eff_k_rot, -0.008, 0.008)
            # Couple rigid-body peg nose translation when rotating about an elevated RCC center (z_rcc = z - h_rcc):
            # nose_offset_from_rcc = (0, 0, +h_rcc) => d_nose = dtheta x (0, 0, h_rcc) = (+dty * h_rcc, -dtx * h_rcc, 0)
            x = x + wp.clamp(0.45 * tot_fx / eff_k_lat, -0.35, 0.35) + dty * rcc_height_mm
            y = y + wp.clamp(0.45 * tot_fy / eff_k_lat, -0.35, 0.35) - dtx * rcc_height_mm
            z = z + wp.clamp(0.45 * tot_fz / eff_k_ax, -0.35, 0.35)
            tx = tx + dtx
            ty = ty + dty

            fz_push = wp.max(0.0, k_axial_n_mm * (z_cmd - z))

        # Check Whitney two-point jamming condition inside the bore:
        # When peg is inside bore (z > c_hole + 0.5) and tilted so opposite walls lock:
        # Geometric 2-point contact angle theta_2pt = (hole_r - peg_r) / max(z, 1.0)
        # Whitney jamming occurs when |tilt| exceeds geometric clearance angle AND friction mu is high enough
        # that axial push cannot overcome opposite-wall friction wedge!
        clearance_rad = wp.max(hole_r - peg_r, 1.0e-5)
        tilt_mag = wp.sqrt(tx * tx + ty * ty)
        if z > 0.6 and z < target_depth_mm:
            # Exact Whitney two-point lock ratio: l/D < mu -> wedging; or moment/force ratio > (D / 2*mu)
            effective_l = wp.max(z, 0.5)
            geom_tilt_lim = (2.0 * clearance_rad) / effective_l
            if tilt_mag > geom_tilt_lim * 0.92:
                # Two-point opposite wall contact normal force grows with angular interference
                ang_excess = tilt_mag - geom_tilt_lim * 0.92
                f_2pt_normal = (k_tilt_nmm_rad * ang_excess) / wp.max(effective_l, 1.5)
                f_2pt_friction = 2.0 * mu * f_2pt_normal
                # Wedging condition (l / D < mu): self-locking regardless of push force!
                wedge_ratio = effective_l / wp.max(2.0 * peg_r, 1.0)
                if wedge_ratio < mu * 1.15 and f_2pt_friction > 15.0:
                    # Locked wedge! Peg stalls while pusher force builds up!
                    z = z_prev
                    fz_push = wp.max(fz_push, k_axial_n_mm * (z_cmd - z))
                else:
                    fz_push = fz_push + f_2pt_friction
                    if f_2pt_friction > force_limit_n * 0.85:
                        z = z_prev

        if fz_push > peak_force:
            peak_force = fz_push

        # Detect shoulder miss (stalled right near flat shoulder Z <= 0.6mm while command keeps advancing past 3mm)
        if z_cmd > 3.0 and z < 0.65 and fz_push > 25.0:
            hit_shoulder = 1

        # Detect mid-bore jamming stall
        if z_cmd - z > 2.2 and z >= 0.35:
            stalled_steps = stalled_steps + 1
            if jam_depth < 0.0:
                jam_depth = z

        if record_trace == 1:
            trace_z_cmd[step] = z_cmd
            trace_z_actual[step] = z
            trace_force_z[step] = fz_push
            trace_lat_err_mm[step] = wp.sqrt(x * x + y * y)
            trace_tilt_mrad[step] = tilt_mag * 1000.0

    # Classify final trial engineering outcome
    status = int(OUTCOME_INSERTED_SMOOTH)
    if hit_shoulder == 1 and z < 1.5:
        status = int(OUTCOME_MISSED_CHAMFER)
    elif z < target_depth_mm - 2.0 or stalled_steps >= 6:
        status = int(OUTCOME_JAMMED)
    elif peak_force > force_limit_n:
        status = int(OUTCOME_FORCE_EXCEEDED)

    out_status[tid] = status
    out_peak_force_n[tid] = peak_force
    out_final_depth_mm[tid] = z
    out_final_lat_err_um[tid] = wp.sqrt(x * x + y * y) * 1000.0
    out_jam_depth_mm[tid] = jam_depth


@dataclass
class TightFitInsertionConfig:
    hole_diameter_mm: float = 14.018  # Ø14 H7 upper-mid (+18 µm)
    peg_diameter_mm: float = 13.994  # Ø14 h6 mid (-6 µm -> 24 µm diametral clearance!)
    hole_chamfer_mm: float = 1.0
    peg_chamfer_mm: float = 0.8
    chamfer_angle_deg: float = 45.0
    target_depth_mm: float = 20.0
    # Initial misalignment (auto-populated from L4-A cantilevered elastic sag or manual!)
    init_offset_x_mm: float = 0.35
    init_offset_y_mm: float = 0.25
    init_tilt_x_mrad: float = 1.2
    init_tilt_y_mrad: float = 0.8
    friction_mu: float = 0.14
    k_lateral_n_mm: float = 18.0  # Floating RCC gripper lateral compliance
    k_tilt_nmm_rad: float = 1.8e5  # Angular compliance
    k_axial_n_mm: float = 120.0  # Axial pusher stiffness
    contact_modulus_n_mm2: float = 850.0  # Hydroelastic contact stiffness modulus
    force_limit_n: float = 180.0
    rcc_height_mm: float = 0.0  # Remote Center of Compliance distance above peg tip (0 = tip-projected RCC)
    n_steps: int = 160
    prefer_gpu: bool = True

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> TightFitInsertionConfig:
        if not data:
            return cls()
        return cls(
            hole_diameter_mm=float(data.get("hole_diameter_mm", 14.018)),
            peg_diameter_mm=float(data.get("peg_diameter_mm", 13.994)),
            hole_chamfer_mm=max(0.0, float(data.get("hole_chamfer_mm", 1.0))),
            peg_chamfer_mm=max(0.0, float(data.get("peg_chamfer_mm", 0.8))),
            chamfer_angle_deg=float(data.get("chamfer_angle_deg", 45.0)),
            target_depth_mm=max(2.0, float(data.get("target_depth_mm", 20.0))),
            init_offset_x_mm=float(data.get("init_offset_x_mm", 0.35)),
            init_offset_y_mm=float(data.get("init_offset_y_mm", 0.25)),
            init_tilt_x_mrad=float(data.get("init_tilt_x_mrad", 1.2)),
            init_tilt_y_mrad=float(data.get("init_tilt_y_mrad", 0.8)),
            friction_mu=max(0.01, float(data.get("friction_mu", 0.14))),
            k_lateral_n_mm=max(0.5, float(data.get("k_lateral_n_mm", 18.0))),
            k_tilt_nmm_rad=max(100.0, float(data.get("k_tilt_nmm_rad", 1.8e5))),
            k_axial_n_mm=max(5.0, float(data.get("k_axial_n_mm", 120.0))),
            contact_modulus_n_mm2=max(50.0, float(data.get("contact_modulus_n_mm2", 850.0))),
            force_limit_n=max(10.0, float(data.get("force_limit_n", 180.0))),
            rcc_height_mm=max(0.0, float(data.get("rcc_height_mm", 0.0))),
            n_steps=max(40, min(400, int(data.get("n_steps", 160)))),
            prefer_gpu=bool(data.get("prefer_gpu", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hole_diameter_mm": self.hole_diameter_mm,
            "peg_diameter_mm": self.peg_diameter_mm,
            "hole_chamfer_mm": self.hole_chamfer_mm,
            "peg_chamfer_mm": self.peg_chamfer_mm,
            "chamfer_angle_deg": self.chamfer_angle_deg,
            "target_depth_mm": self.target_depth_mm,
            "init_offset_x_mm": self.init_offset_x_mm,
            "init_offset_y_mm": self.init_offset_y_mm,
            "init_tilt_x_mrad": self.init_tilt_x_mrad,
            "init_tilt_y_mrad": self.init_tilt_y_mrad,
            "friction_mu": self.friction_mu,
            "k_lateral_n_mm": self.k_lateral_n_mm,
            "k_tilt_nmm_rad": self.k_tilt_nmm_rad,
            "k_axial_n_mm": self.k_axial_n_mm,
            "contact_modulus_n_mm2": self.contact_modulus_n_mm2,
            "force_limit_n": self.force_limit_n,
            "rcc_height_mm": self.rcc_height_mm,
            "n_steps": self.n_steps,
            "prefer_gpu": self.prefer_gpu,
        }


def resolve_compute_device(prefer_gpu: bool = True) -> tuple[str, str]:
    """Select NVIDIA Warp GPU (`cuda:0`) when present, else automatic deterministic CPU fallback."""
    _ensure_warp_init()
    if prefer_gpu and wp.is_cuda_available():
        dev = wp.get_device("cuda:0")
        return "cuda:0", f"warp_gpu ({dev.name})"
    return "cpu", "warp_cpu_hydroelastic (Drake-equiv fallback)"


def run_tight_fit_insertion(
    config: TightFitInsertionConfig,
    *,
    roi_sdf: LocalPortRoiSdf | None = None,
) -> dict[str, Any]:
    """Run a single high-resolution tight-fit SDF contact insertion simulation with full F(z) trace."""
    t0 = time.perf_counter()
    device, backend_label = resolve_compute_device(config.prefer_gpu)
    n_steps = config.n_steps

    def _arr1(val: float) -> wp.array:
        return wp.array(np.array([val], dtype=np.float32), device=device)

    if roi_sdf is not None:
        use_roi_grid = 1
        roi_grid_wp = wp.array(np.ascontiguousarray(roi_sdf.sdf_grid, dtype=np.float32), device=device)
        gmin_x, gmin_y, gmin_z = (float(v) for v in roi_sdf.grid_min_mm)
        step_x, step_y, step_z = (float(v) for v in roi_sdf.grid_step_mm)
    else:
        use_roi_grid = 0
        roi_grid_wp = wp.zeros((2, 2, 2), dtype=float, device=device)
        gmin_x = gmin_y = gmin_z = 0.0
        step_x = step_y = step_z = 1.0

    out_status = wp.zeros(1, dtype=int, device=device)
    out_peak = wp.zeros(1, dtype=float, device=device)
    out_depth = wp.zeros(1, dtype=float, device=device)
    out_lat = wp.zeros(1, dtype=float, device=device)
    out_jam = wp.zeros(1, dtype=float, device=device)

    tr_z_cmd = wp.zeros(n_steps, dtype=float, device=device)
    tr_z_act = wp.zeros(n_steps, dtype=float, device=device)
    tr_fz = wp.zeros(n_steps, dtype=float, device=device)
    tr_lat = wp.zeros(n_steps, dtype=float, device=device)
    tr_tilt = wp.zeros(n_steps, dtype=float, device=device)

    wp.launch(
        _peg_in_hole_insertion_kernel,
        dim=1,
        inputs=[
            _arr1(config.hole_diameter_mm),
            _arr1(config.peg_diameter_mm),
            _arr1(config.hole_chamfer_mm),
            _arr1(config.peg_chamfer_mm),
            float(config.chamfer_angle_deg),
            float(config.target_depth_mm),
            _arr1(config.init_offset_x_mm),
            _arr1(config.init_offset_y_mm),
            _arr1(config.init_tilt_x_mrad),
            _arr1(config.init_tilt_y_mrad),
            _arr1(config.friction_mu),
            float(config.k_lateral_n_mm),
            float(config.k_tilt_nmm_rad),
            float(config.k_axial_n_mm),
            float(config.contact_modulus_n_mm2),
            float(config.force_limit_n),
            float(config.rcc_height_mm),
            int(use_roi_grid),
            roi_grid_wp,
            float(gmin_x),
            float(gmin_y),
            float(gmin_z),
            float(step_x),
            float(step_y),
            float(step_z),
            int(n_steps),
            12,
            7,
            12,
            1,
            out_status,
            out_peak,
            out_depth,
            out_lat,
            out_jam,
            tr_z_cmd,
            tr_z_act,
            tr_fz,
            tr_lat,
            tr_tilt,
        ],
        device=device,
    )
    wp.synchronize_device(device)

    code = int(out_status.numpy()[0])
    outcome = OUTCOME_LABELS.get(code, "jammed")
    peak_force = float(out_peak.numpy()[0])
    final_depth = float(out_depth.numpy()[0])
    final_lat_um = float(out_lat.numpy()[0])
    jam_depth = float(out_jam.numpy()[0])
    clearance_um = (config.hole_diameter_mm - config.peg_diameter_mm) * 1000.0
    init_rad_offset_mm = math.hypot(config.init_offset_x_mm, config.init_offset_y_mm)
    chamfer_capture_mm = config.hole_chamfer_mm + config.peg_chamfer_mm + 0.5 * max(0.0, config.hole_diameter_mm - config.peg_diameter_mm)

    if outcome == "inserted_smooth":
        diagnosis = (
            f"PASS: Guide chamfer self-centered initial {init_rad_offset_mm*1000:.0f}µm offset "
            f"(capture zone {chamfer_capture_mm*1000:.0f}µm); seated to {final_depth:.2f}mm with F_max={peak_force:.1f}N."
        )
    elif outcome == "missed_chamfer":
        diagnosis = (
            f"FAIL (CHAMFER MISS): Initial radial error {init_rad_offset_mm:.3f}mm exceeds chamfer capture radius "
            f"{chamfer_capture_mm:.3f}mm — increase guide chamfer via ChamferFilletOp or reduce L4-A sag!"
        )
    elif outcome == "jammed":
        diagnosis = (
            f"FAIL (2-POINT JAMMING / WEDGING): Peg stalled at depth z={max(0.0, jam_depth):.2f}mm "
            f"(F_max={peak_force:.1f}N, clearance={clearance_um:.1f}µm, µ={config.friction_mu:.2f})."
        )
    else:
        diagnosis = (
            f"FAIL (FORCE EXCEEDED): Peak insertion force {peak_force:.1f}N exceeded limit {config.force_limit_n:.1f}N."
        )

    z_cmd_np = tr_z_cmd.numpy()
    z_act_np = tr_z_act.numpy()
    fz_np = tr_fz.numpy()
    lat_np = tr_lat.numpy()
    tilt_np = tr_tilt.numpy()

    # Subsample trace cleanly to <= 80 points for fast UI SVG rendering
    stride = max(1, n_steps // 80)
    trace = [
        {
            "z_cmd_mm": round(float(z_cmd_np[i]), 3),
            "z_actual_mm": round(float(z_act_np[i]), 3),
            "force_z_n": round(float(fz_np[i]), 3),
            "lateral_error_mm": round(float(lat_np[i]), 4),
            "tilt_mrad": round(float(tilt_np[i]), 3),
        }
        for i in range(0, n_steps, stride)
    ]

    return {
        "backend": backend_label,
        "device": device,
        "executed_on": f"local_{device}",
        "roi_sdf_grid_bound": roi_sdf is not None,
        "outcome": outcome,
        "passed": outcome == "inserted_smooth",
        "peak_insertion_force_n": round(peak_force, 3),
        "final_depth_mm": round(final_depth, 3),
        "final_lateral_error_um": round(final_lat_um, 2),
        "jam_depth_mm": round(jam_depth, 3) if jam_depth >= 0.0 else None,
        "diametral_clearance_um": round(clearance_um, 2),
        "chamfer_capture_radius_mm": round(chamfer_capture_mm, 3),
        "diagnosis": diagnosis,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "config": config.to_dict(),
        "trace": trace,
    }


def run_monte_carlo_yield(
    config: TightFitInsertionConfig,
    *,
    num_trials: int = 512,
    sigma_hole_um: float = 6.0,
    sigma_peg_um: float = 4.0,
    sigma_offset_mm: float = 0.25,
    sigma_tilt_mrad: float = 1.5,
    sigma_mu: float = 0.03,
    seed: int = 42,
) -> dict[str, Any]:
    """Launch `num_trials` parallel tight-fit tolerance simulations simultaneously on NVIDIA Warp GPU (or CPU)."""
    t0 = time.perf_counter()
    n = max(16, min(4096, int(num_trials)))
    device, backend_label = resolve_compute_device(config.prefer_gpu)
    rng = np.random.default_rng(seed)

    hole_d = rng.normal(config.hole_diameter_mm, sigma_hole_um * 1e-3, size=n).astype(np.float32)
    peg_d = rng.normal(config.peg_diameter_mm, sigma_peg_um * 1e-3, size=n).astype(np.float32)
    # Keep peg_d physically <= hole_d + 0.01mm
    peg_d = np.minimum(peg_d, hole_d + 0.005).astype(np.float32)
    c_h = np.full(n, config.hole_chamfer_mm, dtype=np.float32)
    c_p = np.full(n, config.peg_chamfer_mm, dtype=np.float32)
    dx = rng.normal(config.init_offset_x_mm, sigma_offset_mm, size=n).astype(np.float32)
    dy = rng.normal(config.init_offset_y_mm, sigma_offset_mm, size=n).astype(np.float32)
    tx = rng.normal(config.init_tilt_x_mrad, sigma_tilt_mrad, size=n).astype(np.float32)
    ty = rng.normal(config.init_tilt_y_mrad, sigma_tilt_mrad, size=n).astype(np.float32)
    mu = np.clip(rng.normal(config.friction_mu, sigma_mu, size=n), 0.03, 0.55).astype(np.float32)

    out_status = wp.zeros(n, dtype=int, device=device)
    out_peak = wp.zeros(n, dtype=float, device=device)
    out_depth = wp.zeros(n, dtype=float, device=device)
    out_lat = wp.zeros(n, dtype=float, device=device)
    out_jam = wp.zeros(n, dtype=float, device=device)
    dummy_trace = wp.zeros(1, dtype=float, device=device)
    dummy_roi_grid = wp.zeros((2, 2, 2), dtype=float, device=device)

    wp.launch(
        _peg_in_hole_insertion_kernel,
        dim=n,
        inputs=[
            wp.array(hole_d, device=device),
            wp.array(peg_d, device=device),
            wp.array(c_h, device=device),
            wp.array(c_p, device=device),
            float(config.chamfer_angle_deg),
            float(config.target_depth_mm),
            wp.array(dx, device=device),
            wp.array(dy, device=device),
            wp.array(tx, device=device),
            wp.array(ty, device=device),
            wp.array(mu, device=device),
            float(config.k_lateral_n_mm),
            float(config.k_tilt_nmm_rad),
            float(config.k_axial_n_mm),
            float(config.contact_modulus_n_mm2),
            float(config.force_limit_n),
            float(config.rcc_height_mm),
            0,
            dummy_roi_grid,
            0.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            int(min(config.n_steps, 120)),
            10,
            7,
            12,
            0,
            out_status,
            out_peak,
            out_depth,
            out_lat,
            out_jam,
            dummy_trace,
            dummy_trace,
            dummy_trace,
            dummy_trace,
            dummy_trace,
        ],
        device=device,
    )
    wp.synchronize_device(device)

    statuses = out_status.numpy()
    peaks = out_peak.numpy()
    counts = {
        "inserted_smooth": int(np.sum(statuses == OUTCOME_INSERTED_SMOOTH)),
        "missed_chamfer": int(np.sum(statuses == OUTCOME_MISSED_CHAMFER)),
        "jammed": int(np.sum(statuses == OUTCOME_JAMMED)),
        "force_exceeded": int(np.sum(statuses == OUTCOME_FORCE_EXCEEDED)),
    }
    yield_pct = 100.0 * counts["inserted_smooth"] / n

    # Compact scatter sample (up to 160 points) for desktop visualization
    step = max(1, n // 160)
    scatter = [
        {
            "radial_offset_mm": round(float(math.hypot(dx[i], dy[i])), 4),
            "tilt_mrad": round(float(math.hypot(tx[i], ty[i])), 3),
            "peak_force_n": round(float(peaks[i]), 2),
            "outcome": OUTCOME_LABELS.get(int(statuses[i]), "jammed"),
        }
        for i in range(0, n, step)
    ]

    return {
        "backend": backend_label,
        "device": device,
        "executed_on": f"local_{device}",
        "num_trials": n,
        "yield_pct": round(yield_pct, 2),
        "counts": counts,
        "peak_force_mean_n": round(float(np.mean(peaks)), 2),
        "peak_force_p95_n": round(float(np.percentile(peaks, 95)), 2),
        "peak_force_max_n": round(float(np.max(peaks)), 2),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "scatter": scatter,
    }
