"""Purified SI-Unit Motor τ(t)-ω(t) Dynamic Operating Envelope & Contiguous Overload Checker.

Upgraded from `equipment_motor_curve.py` & `equipment_motor_duty.py`:
- Retains exact piecewise-linear continuous/peak torque curves, exact linear crossing detection,
  and merged contiguous overload duration verification (zero business/ERP coupling).
- Switches input source from static triangular approximations to real L4-A time-domain
  multibody dynamics trajectories `(t_s[], omega_rpm[], torque_nm[])`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class MotorCurveNode:
    speed_rpm: float
    continuous_torque_nm: float
    peak_torque_nm: float

    def to_dict(self) -> dict[str, float]:
        return {
            "speed_rpm": round(self.speed_rpm, 2),
            "continuous_torque_nm": round(self.continuous_torque_nm, 4),
            "peak_torque_nm": round(self.peak_torque_nm, 4),
        }


@dataclass(frozen=True)
class MotorCurveSpec:
    motor_id: str
    name: str
    rated_power_w: float
    rotor_inertia_kg_m2: float
    allowed_overload_duration_s: float
    nodes: tuple[MotorCurveNode, ...]

    def __post_init__(self) -> None:
        if len(self.nodes) < 2:
            raise ValueError("MotorCurveSpec requires at least 2 speed-torque nodes")
        if abs(self.nodes[0].speed_rpm) > 1e-9:
            raise ValueError("MotorCurveSpec first node speed_rpm must be 0")
        for a, b in zip(self.nodes, self.nodes[1:]):
            if b.speed_rpm <= a.speed_rpm:
                raise ValueError("MotorCurveSpec speeds must be strictly increasing")
        for n in self.nodes:
            if n.peak_torque_nm < n.continuous_torque_nm:
                raise ValueError("Peak torque must be >= continuous torque at every node")

    @property
    def max_speed_rpm(self) -> float:
        return self.nodes[-1].speed_rpm

    def limits_at_speed(self, abs_speed_rpm: float) -> tuple[float, float, bool]:
        """Return `(continuous_nm, peak_nm, within_speed_range)` via piecewise-linear interpolation."""
        s = abs(float(abs_speed_rpm))
        if s > self.max_speed_rpm + 1e-9:
            return 0.0, 0.0, False
        for left, right in zip(self.nodes, self.nodes[1:]):
            if left.speed_rpm <= s <= right.speed_rpm + 1e-9:
                span = max(right.speed_rpm - left.speed_rpm, 1e-12)
                alpha = max(0.0, min(1.0, (s - left.speed_rpm) / span))
                c = left.continuous_torque_nm + alpha * (right.continuous_torque_nm - left.continuous_torque_nm)
                p = left.peak_torque_nm + alpha * (right.peak_torque_nm - left.peak_torque_nm)
                return c, p, True
        last = self.nodes[-1]
        return last.continuous_torque_nm, last.peak_torque_nm, True

    def to_dict(self) -> dict[str, Any]:
        return {
            "motor_id": self.motor_id,
            "name": self.name,
            "rated_power_w": self.rated_power_w,
            "rotor_inertia_kg_m2": self.rotor_inertia_kg_m2,
            "allowed_overload_duration_s": self.allowed_overload_duration_s,
            "max_speed_rpm": self.max_speed_rpm,
            "nodes": [n.to_dict() for n in self.nodes],
        }


MOTOR_PRESETS: dict[str, MotorCurveSpec] = {
    "servo_100w_compact": MotorCurveSpec(
        motor_id="servo_100w_compact",
        name="100W Compact AC Servo (40mm Flange)",
        rated_power_w=100.0,
        rotor_inertia_kg_m2=0.042e-4,
        allowed_overload_duration_s=1.0,
        nodes=(
            MotorCurveNode(0.0, 0.32, 0.96),
            MotorCurveNode(3000.0, 0.32, 0.96),
            MotorCurveNode(4500.0, 0.24, 0.72),
            MotorCurveNode(6000.0, 0.16, 0.45),
        ),
    ),
    "servo_400w_standard": MotorCurveSpec(
        motor_id="servo_400w_standard",
        name="400W Industrial AC Servo (60mm Flange)",
        rated_power_w=400.0,
        rotor_inertia_kg_m2=0.31e-4,
        allowed_overload_duration_s=1.5,
        nodes=(
            MotorCurveNode(0.0, 1.27, 3.82),
            MotorCurveNode(3000.0, 1.27, 3.82),
            MotorCurveNode(4500.0, 0.95, 2.85),
            MotorCurveNode(6000.0, 0.64, 1.80),
        ),
    ),
    "servo_750w_heavy": MotorCurveSpec(
        motor_id="servo_750w_heavy",
        name="750W High-Torque AC Servo (80mm Flange)",
        rated_power_w=750.0,
        rotor_inertia_kg_m2=1.15e-4,
        allowed_overload_duration_s=2.0,
        nodes=(
            MotorCurveNode(0.0, 2.39, 7.16),
            MotorCurveNode(3000.0, 2.39, 7.16),
            MotorCurveNode(4500.0, 1.75, 5.20),
            MotorCurveNode(5000.0, 1.40, 4.10),
        ),
    ),
}


def get_motor_preset(motor_id: str) -> MotorCurveSpec:
    if motor_id not in MOTOR_PRESETS:
        raise ValueError(f"Unknown motor preset {motor_id!r}; available: {sorted(MOTOR_PRESETS)}")
    return MOTOR_PRESETS[motor_id]


@dataclass(frozen=True)
class OperatingPointStatus:
    time_s: float
    speed_rpm: float
    torque_nm: float
    continuous_limit_nm: float
    peak_limit_nm: float
    zone: str  # "continuous" | "intermittent_peak" | "peak_exceeded" | "speed_exceeded"
    power_w: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "time_s": round(self.time_s, 4),
            "speed_rpm": round(self.speed_rpm, 2),
            "torque_nm": round(self.torque_nm, 5),
            "continuous_limit_nm": round(self.continuous_limit_nm, 4),
            "peak_limit_nm": round(self.peak_limit_nm, 4),
            "zone": self.zone,
            "power_w": round(self.power_w, 2),
        }


@dataclass
class MotorEnvelopeReport:
    motor: MotorCurveSpec
    status: str  # "pass" | "warning" | "fail"
    passed: bool
    rms_torque_nm: float
    continuous_limit_at_rms_speed_nm: float
    rms_utilization_pct: float
    peak_torque_nm: float
    peak_speed_rpm: float
    peak_power_w: float
    regenerative_power_peak_w: float
    longest_overload_s: float
    allowed_overload_s: float
    overload_intervals: list[tuple[float, float]]
    peak_violation_count: int
    speed_violation_count: int
    diagnostics: list[str]
    operating_points: list[OperatingPointStatus]

    def to_dict(self) -> dict[str, Any]:
        return {
            "motor": self.motor.to_dict(),
            "status": self.status,
            "passed": self.passed,
            "rms_torque_nm": round(self.rms_torque_nm, 5),
            "continuous_limit_at_rms_speed_nm": round(self.continuous_limit_at_rms_speed_nm, 4),
            "rms_utilization_pct": round(self.rms_utilization_pct, 2),
            "peak_torque_nm": round(self.peak_torque_nm, 5),
            "peak_speed_rpm": round(self.peak_speed_rpm, 2),
            "peak_power_w": round(self.peak_power_w, 2),
            "regenerative_power_peak_w": round(self.regenerative_power_peak_w, 2),
            "longest_overload_s": round(self.longest_overload_s, 4),
            "allowed_overload_s": round(self.allowed_overload_s, 4),
            "overload_intervals": [[round(a, 4), round(b, 4)] for a, b in self.overload_intervals],
            "peak_violation_count": self.peak_violation_count,
            "speed_violation_count": self.speed_violation_count,
            "diagnostics": list(self.diagnostics),
            "operating_points": [p.to_dict() for p in self.operating_points],
        }


def _above_interval(t0: float, t1: float, m0: float, m1: float) -> tuple[float, float] | None:
    """Exact linear-crossing interval where margin > 0 (purified from equipment_motor_curve.py)."""
    if m0 <= 0.0 and m1 <= 0.0:
        return None
    if m0 > 0.0 and m1 > 0.0:
        return (t0, t1)
    crossing = t0 + (t1 - t0) * (-m0) / (m1 - m0)
    return (t0, crossing) if m0 > 0.0 else (crossing, t1)


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if b - a <= 1e-12:
            continue
        if merged and a <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def evaluate_motor_envelope(
    motor: MotorCurveSpec,
    times_s: list[float],
    speeds_rpm: list[float],
    torques_nm: list[float],
) -> MotorEnvelopeReport:
    """Evaluate real L4-A dynamic time series `(t, ω(t), τ(t))` against motor τ-ω continuous & peak envelope."""
    n = len(times_s)
    if n < 2 or len(speeds_rpm) != n or len(torques_nm) != n:
        raise ValueError("Motor envelope evaluation requires matching time/speed/torque series of length >= 2")

    points: list[OperatingPointStatus] = []
    margins_cont: list[float] = []
    peak_violations = 0
    speed_violations = 0
    max_abs_torque = 0.0
    max_abs_speed = 0.0
    max_power = 0.0
    max_regen = 0.0

    for t, w_rpm, tau in zip(times_s, speeds_rpm, torques_nm):
        abs_w = abs(w_rpm)
        abs_t = abs(tau)
        c_lim, p_lim, in_speed = motor.limits_at_speed(abs_w)
        omega_rad_s = w_rpm * (2.0 * math.pi / 60.0)
        power_w = tau * omega_rad_s

        if not in_speed:
            zone = "speed_exceeded"
            speed_violations += 1
        elif abs_t > p_lim + 1e-9:
            zone = "peak_exceeded"
            peak_violations += 1
        elif abs_t > c_lim + 1e-9:
            zone = "intermittent_peak"
        else:
            zone = "continuous"

        margins_cont.append(abs_t - c_lim if in_speed else abs_t)
        max_abs_torque = max(max_abs_torque, abs_t)
        max_abs_speed = max(max_abs_speed, abs_w)
        if power_w > max_power:
            max_power = power_w
        if power_w < 0.0 and (-power_w) > max_regen:
            max_regen = -power_w

        points.append(
            OperatingPointStatus(
                time_s=t,
                speed_rpm=w_rpm,
                torque_nm=tau,
                continuous_limit_nm=c_lim,
                peak_limit_nm=p_lim,
                zone=zone,
                power_w=power_w,
            )
        )

    # Exact trapezoidal integration of RMS torque and RMS speed over full period T
    total_t = max(times_s[-1] - times_s[0], 1e-9)
    int_tau2 = 0.0
    int_w2 = 0.0
    raw_overloads: list[tuple[float, float]] = []
    for i in range(n - 1):
        dt = times_s[i + 1] - times_s[i]
        if dt <= 0.0:
            continue
        int_tau2 += 0.5 * (torques_nm[i] ** 2 + torques_nm[i + 1] ** 2) * dt
        int_w2 += 0.5 * (speeds_rpm[i] ** 2 + speeds_rpm[i + 1] ** 2) * dt
        iv = _above_interval(times_s[i], times_s[i + 1], margins_cont[i], margins_cont[i + 1])
        if iv is not None:
            raw_overloads.append(iv)

    rms_torque = math.sqrt(max(0.0, int_tau2 / total_t))
    rms_speed = math.sqrt(max(0.0, int_w2 / total_t))
    c_lim_rms, _, _ = motor.limits_at_speed(min(rms_speed, motor.max_speed_rpm))
    rms_util_pct = (rms_torque / max(c_lim_rms, 1e-9)) * 100.0

    merged_overloads = _merge_intervals(raw_overloads)
    longest_overload = max((b - a for a, b in merged_overloads), default=0.0)

    diagnostics: list[str] = []
    if speed_violations > 0:
        diagnostics.append(
            f"FAIL: Peak speed {max_abs_speed:.0f} rpm exceeds motor limit {motor.max_speed_rpm:.0f} rpm ({speed_violations} samples)"
        )
    if peak_violations > 0:
        diagnostics.append(
            f"FAIL: Dynamic peak torque {max_abs_torque:.3f} N·m exceeds peak τ-ω envelope ({peak_violations} samples)"
        )
    if rms_torque > c_lim_rms + 1e-9:
        diagnostics.append(
            f"FAIL: Thermal RMS torque {rms_torque:.3f} N·m exceeds continuous rating {c_lim_rms:.3f} N·m ({rms_util_pct:.1f}%)"
        )
    if longest_overload > motor.allowed_overload_duration_s + 1e-9:
        diagnostics.append(
            f"FAIL: Contiguous overload duration {longest_overload:.3f}s exceeds allowed {motor.allowed_overload_duration_s:.2f}s"
        )
    if max_regen > 5.0:
        diagnostics.append(
            f"INFO: Regenerative braking peak {max_regen:.1f} W detected during deceleration"
        )

    if (
        speed_violations > 0
        or peak_violations > 0
        or rms_torque > c_lim_rms + 1e-9
        or longest_overload > motor.allowed_overload_duration_s + 1e-9
    ):
        status = "fail"
        passed = False
    elif rms_util_pct > 85.0:
        status = "warning"
        passed = True
        if not diagnostics:
            diagnostics.append(f"WARNING: High thermal RMS utilization ({rms_util_pct:.1f}%) — consider next frame size")
    else:
        status = "pass"
        passed = True
        diagnostics.append(
            f"PASS: Operating trajectory inside {motor.name} envelope (RMS {rms_util_pct:.1f}%, peak {max_abs_torque:.3f} N·m)"
        )

    return MotorEnvelopeReport(
        motor=motor,
        status=status,
        passed=passed,
        rms_torque_nm=rms_torque,
        continuous_limit_at_rms_speed_nm=c_lim_rms,
        rms_utilization_pct=rms_util_pct,
        peak_torque_nm=max_abs_torque,
        peak_speed_rpm=max_abs_speed,
        peak_power_w=max_power,
        regenerative_power_peak_w=max_regen,
        longest_overload_s=longest_overload,
        allowed_overload_s=motor.allowed_overload_duration_s,
        overload_intervals=merged_overloads,
        peak_violation_count=peak_violations,
        speed_violation_count=speed_violations,
        diagnostics=diagnostics,
        operating_points=points,
    )
