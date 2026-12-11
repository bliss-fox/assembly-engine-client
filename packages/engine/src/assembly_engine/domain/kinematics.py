"""L2 Kinematic Joints, Phase Couplings (Screw/Gear/Belt), Centering & L3 Interference Whitelist Models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import uuid

KINEMATIC_JOINT_TYPES: frozenset[str] = frozenset(
    {
        "fixed",
        "relative_fixed",
        "coincident",
        "coaxial",
        "cylindrical",
        "revolute",
        "prismatic",
        "centering",
        "normal_angle_limit",
    }
)

COUPLING_TYPES: frozenset[str] = frozenset({"screw", "gear", "belt"})


@dataclass
class KinematicJoint:
    """Strongly-typed kinematic joint bound strictly to immutable Port UUIDs (with optional hard travel limits)."""

    joint_id: str
    joint_type: str
    parent_instance_id: str
    parent_port_uuid: str
    child_instance_id: str
    child_port_uuid: str
    # Optional third marker for 3-marker symmetric CenteringJoint (purified from ondsel_symmetry.h)
    center_instance_id: str | None = None
    center_port_uuid: str | None = None
    label: str = ""
    flipped: bool = False
    step_rotation_deg: float = 0.0
    axial_offset_mm: float = 0.0
    # Hard travel limits: mm for prismatic/centering, deg for revolute/normal_angle_limit
    limit_min: float | None = None
    limit_max: float | None = None
    drive_value: float | None = None
    is_driven: bool = False
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.joint_type not in KINEMATIC_JOINT_TYPES:
            raise ValueError(
                f"Unknown joint_type {self.joint_type!r}; allowed: {sorted(KINEMATIC_JOINT_TYPES)}"
            )
        if self.limit_min is not None and self.limit_max is not None and self.limit_min > self.limit_max:
            raise ValueError(f"limit_min ({self.limit_min}) > limit_max ({self.limit_max})")

    @classmethod
    def create(
        cls,
        *,
        joint_type: str,
        parent_instance_id: str,
        parent_port_uuid: str,
        child_instance_id: str,
        child_port_uuid: str,
        center_instance_id: str | None = None,
        center_port_uuid: str | None = None,
        label: str = "",
        flipped: bool = False,
        step_rotation_deg: float = 0.0,
        axial_offset_mm: float = 0.0,
        limit_min: float | None = None,
        limit_max: float | None = None,
        drive_value: float | None = None,
        is_driven: bool = False,
        joint_id: str | None = None,
    ) -> KinematicJoint:
        return cls(
            joint_id=joint_id or f"jnt-{uuid.uuid4().hex[:10]}",
            joint_type=joint_type,
            parent_instance_id=parent_instance_id,
            parent_port_uuid=parent_port_uuid,
            child_instance_id=child_instance_id,
            child_port_uuid=child_port_uuid,
            center_instance_id=center_instance_id,
            center_port_uuid=center_port_uuid,
            label=label or f"{joint_type} ({child_instance_id} -> {parent_instance_id})",
            flipped=flipped,
            step_rotation_deg=step_rotation_deg,
            axial_offset_mm=axial_offset_mm,
            limit_min=limit_min,
            limit_max=limit_max,
            drive_value=drive_value,
            is_driven=is_driven,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "joint_id": self.joint_id,
            "joint_type": self.joint_type,
            "parent_instance_id": self.parent_instance_id,
            "parent_port_uuid": self.parent_port_uuid,
            "child_instance_id": self.child_instance_id,
            "child_port_uuid": self.child_port_uuid,
            "center_instance_id": self.center_instance_id,
            "center_port_uuid": self.center_port_uuid,
            "label": self.label,
            "flipped": self.flipped,
            "step_rotation_deg": float(self.step_rotation_deg),
            "axial_offset_mm": float(self.axial_offset_mm),
            "limit_min": float(self.limit_min) if self.limit_min is not None else None,
            "limit_max": float(self.limit_max) if self.limit_max is not None else None,
            "drive_value": float(self.drive_value) if self.drive_value is not None else None,
            "is_driven": self.is_driven,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KinematicJoint:
        return cls(
            joint_id=str(data["joint_id"]),
            joint_type=str(data["joint_type"]),
            parent_instance_id=str(data["parent_instance_id"]),
            parent_port_uuid=str(data["parent_port_uuid"]),
            child_instance_id=str(data["child_instance_id"]),
            child_port_uuid=str(data["child_port_uuid"]),
            center_instance_id=data.get("center_instance_id"),
            center_port_uuid=data.get("center_port_uuid"),
            label=str(data.get("label") or ""),
            flipped=bool(data.get("flipped", False)),
            step_rotation_deg=float(data.get("step_rotation_deg", 0.0)),
            axial_offset_mm=float(data.get("axial_offset_mm", 0.0)),
            limit_min=float(data["limit_min"]) if data.get("limit_min") is not None else None,
            limit_max=float(data["limit_max"]) if data.get("limit_max") is not None else None,
            drive_value=float(data["drive_value"]) if data.get("drive_value") is not None else None,
            is_driven=bool(data.get("is_driven", False)),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class KinematicCoupling:
    """Explicit phase-preserving mechanical transmission coupling (purified from phase_screw.hpp / phase_belt.hpp).

    Equations:
      - `screw`: s_b (mm) - (lead_mm / (2*pi)) * theta_a (rad) = phase_constant
      - `belt`:  theta_b (rad) - ratio * theta_a (rad) = phase_constant
      - `gear`:  theta_b (rad) + ratio * theta_a (rad) = phase_constant
    """

    coupling_id: str
    coupling_type: str  # "screw" | "belt" | "gear"
    joint_a_id: str  # revolute driver (or primary shaft)
    joint_b_id: str  # prismatic follower (for screw) or secondary revolute (for belt/gear)
    lead_mm: float = 10.0
    ratio: float = 1.0
    phase_constant: float = 0.0
    label: str = ""
    enabled: bool = True

    def __post_init__(self) -> None:
        if self.coupling_type not in COUPLING_TYPES:
            raise ValueError(
                f"Unknown coupling_type {self.coupling_type!r}; allowed: {sorted(COUPLING_TYPES)}"
            )

    @classmethod
    def create(
        cls,
        *,
        coupling_type: str,
        joint_a_id: str,
        joint_b_id: str,
        lead_mm: float = 10.0,
        ratio: float = 1.0,
        phase_constant: float = 0.0,
        label: str = "",
        coupling_id: str | None = None,
    ) -> KinematicCoupling:
        return cls(
            coupling_id=coupling_id or f"cpl-{uuid.uuid4().hex[:10]}",
            coupling_type=coupling_type,
            joint_a_id=joint_a_id,
            joint_b_id=joint_b_id,
            lead_mm=lead_mm,
            ratio=ratio,
            phase_constant=phase_constant,
            label=label or f"{coupling_type} ({joint_a_id} <-> {joint_b_id})",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "coupling_id": self.coupling_id,
            "coupling_type": self.coupling_type,
            "joint_a_id": self.joint_a_id,
            "joint_b_id": self.joint_b_id,
            "lead_mm": float(self.lead_mm),
            "ratio": float(self.ratio),
            "phase_constant": float(self.phase_constant),
            "label": self.label,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KinematicCoupling:
        return cls(
            coupling_id=str(data["coupling_id"]),
            coupling_type=str(data["coupling_type"]),
            joint_a_id=str(data["joint_a_id"]),
            joint_b_id=str(data["joint_b_id"]),
            lead_mm=float(data.get("lead_mm", 10.0)),
            ratio=float(data.get("ratio", 1.0)),
            phase_constant=float(data.get("phase_constant", 0.0)),
            label=str(data.get("label") or ""),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class InterferenceWhitelistEntry:
    """Explicit L3 engineering whitelist record (e.g., H7/p6 press-fit or declared nominal thread engagement)."""

    entry_id: str
    instance_a_id: str
    instance_b_id: str
    kind: str  # "nominal_thread" | "press_fit"
    max_volume_mm3: float = 150.0
    max_radial_interference_mm: float = 0.08
    thread_spec: str | None = None
    fit_grade: str | None = None
    note: str = ""

    @classmethod
    def create(
        cls,
        *,
        instance_a_id: str,
        instance_b_id: str,
        kind: str,
        max_volume_mm3: float = 150.0,
        max_radial_interference_mm: float = 0.08,
        thread_spec: str | None = None,
        fit_grade: str | None = None,
        note: str = "",
    ) -> InterferenceWhitelistEntry:
        return cls(
            entry_id=f"wl-{uuid.uuid4().hex[:8]}",
            instance_a_id=instance_a_id,
            instance_b_id=instance_b_id,
            kind=kind,
            max_volume_mm3=max_volume_mm3,
            max_radial_interference_mm=max_radial_interference_mm,
            thread_spec=thread_spec,
            fit_grade=fit_grade,
            note=note,
        )

    def matches_pair(self, a: str, b: str) -> bool:
        return {self.instance_a_id, self.instance_b_id} == {a, b}

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "instance_a_id": self.instance_a_id,
            "instance_b_id": self.instance_b_id,
            "kind": self.kind,
            "max_volume_mm3": float(self.max_volume_mm3),
            "max_radial_interference_mm": float(self.max_radial_interference_mm),
            "thread_spec": self.thread_spec,
            "fit_grade": self.fit_grade,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InterferenceWhitelistEntry:
        return cls(
            entry_id=str(data.get("entry_id") or f"wl-{uuid.uuid4().hex[:8]}"),
            instance_a_id=str(data["instance_a_id"]),
            instance_b_id=str(data["instance_b_id"]),
            kind=str(data.get("kind") or "press_fit"),
            max_volume_mm3=float(data.get("max_volume_mm3", 150.0)),
            max_radial_interference_mm=float(data.get("max_radial_interference_mm", 0.08)),
            thread_spec=data.get("thread_spec"),
            fit_grade=data.get("fit_grade"),
            note=str(data.get("note") or ""),
        )
