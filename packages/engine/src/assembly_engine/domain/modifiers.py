"""Strictly whitelisted 5 In-Place Lightweight Feature Editing Operators (Non-Destructive Modifier Stack).

Per Architecture Spec Section 3.2, NO 2D sketcher or freeform surface modeling is permitted.
Only 5 deterministic mechanical assembly feature operators are whitelisted:
1. `HolePatternOp`   — through / counterbore / tapped / dowel holes (+ counter-part projection & auto-fasteners)
2. `CutoutSlotOp`    — circular clearance cutout / obround slot / rectangular relief pocket
3. `ChamferFilletOp` — hole/shaft guide chamfers (for L4-B insertion) & stress-relief fillets
4. `FaceOffsetOp`    — planar face push/pull thickness adjustment / shim compensation
5. `StockBridgeOp`   — standard rectangular bridge plate / shim / cylindrical bushing between 2 Ports
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import uuid

from .ports import GeometricFingerprint

MODIFIER_WHITELIST: frozenset[str] = frozenset(
    {
        "HolePatternOp",
        "CutoutSlotOp",
        "ChamferFilletOp",
        "FaceOffsetOp",
        "StockBridgeOp",
    }
)


class ModifierStatus(str, Enum):
    PENDING = "pending"
    APPLIED = "applied"
    SKIPPED = "skipped"
    WARNING = "warning"
    FAILED = "failed"


@dataclass
class ModifierOp:
    """Base non-destructive modifier entry stored in a PartDefinition's OrderedModifierOps[]."""

    op_type: str
    op_id: str = field(default_factory=lambda: f"mod-{uuid.uuid4().hex[:10]}")
    label: str = ""
    enabled: bool = True
    status: ModifierStatus = ModifierStatus.PENDING
    diagnostic: str = ""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass
class HolePatternOp(ModifierOp):
    """Operator 1: Through, counterbore, tapped, or dowel hole array on a target face/Port."""

    op_type: str = field(default="HolePatternOp", init=False)
    target_port_uuid: str | None = None
    target_face_fingerprint: GeometricFingerprint | None = None
    # Local 2D (x_mm, y_mm) coordinates in the target face/Port frame
    positions_2d_mm: list[tuple[float, float]] = field(default_factory=list)
    hole_kind: str = "tapped"  # "through" | "counterbore" | "tapped" | "dowel"
    thread_spec: str | None = "M6"
    diameter_mm: float = 5.0
    depth_mm: float | None = None  # None -> through all
    counterbore_diameter_mm: float | None = None
    counterbore_depth_mm: float | None = None
    # Reference frame in part-local coordinates (populated when target_port_uuid is resolved or explicit)
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    x_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    z_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    # Traceability when projected from a mated counterpart Port
    source_instance_id: str | None = None
    source_port_uuid: str | None = None
    auto_fasteners: bool = False
    include_washers: bool = True
    fastener_length_mm: float | None = None
    flange_thickness_mm: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_type": self.op_type,
            "op_id": self.op_id,
            "label": self.label or f"HolePattern ({len(self.positions_2d_mm)}x {self.thread_spec or f'Ø{self.diameter_mm:g}'})",
            "enabled": self.enabled,
            "status": self.status.value,
            "diagnostic": self.diagnostic,
            "target_port_uuid": self.target_port_uuid,
            "target_face_fingerprint": self.target_face_fingerprint.to_dict() if self.target_face_fingerprint else None,
            "positions_2d_mm": [[float(x), float(y)] for x, y in self.positions_2d_mm],
            "hole_kind": self.hole_kind,
            "thread_spec": self.thread_spec,
            "diameter_mm": float(self.diameter_mm),
            "depth_mm": float(self.depth_mm) if self.depth_mm is not None else None,
            "counterbore_diameter_mm": (
                float(self.counterbore_diameter_mm) if self.counterbore_diameter_mm is not None else None
            ),
            "counterbore_depth_mm": (
                float(self.counterbore_depth_mm) if self.counterbore_depth_mm is not None else None
            ),
            "origin_mm": list(self.origin_mm),
            "x_axis": list(self.x_axis),
            "z_axis": list(self.z_axis),
            "source_instance_id": self.source_instance_id,
            "source_port_uuid": self.source_port_uuid,
            "auto_fasteners": self.auto_fasteners,
            "include_washers": self.include_washers,
            "fastener_length_mm": float(self.fastener_length_mm) if self.fastener_length_mm is not None else None,
            "flange_thickness_mm": float(self.flange_thickness_mm),
        }


@dataclass
class CutoutSlotOp(ModifierOp):
    """Operator 2: Circular clearance cutout, obround adjustment slot, or rectangular relief pocket."""

    op_type: str = field(default="CutoutSlotOp", init=False)
    shape: str = "obround_slot"  # "circle" | "obround_slot" | "rect"
    target_port_uuid: str | None = None
    target_face_fingerprint: GeometricFingerprint | None = None
    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    x_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    z_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    offset_2d_mm: tuple[float, float] = (0.0, 0.0)
    width_mm: float = 10.0  # diameter for circle, width for slot/rect
    length_mm: float = 24.0  # overall length for slot/rect
    depth_mm: float | None = None  # None -> through all
    rotation_deg: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_type": self.op_type,
            "op_id": self.op_id,
            "label": self.label or f"CutoutSlot ({self.shape} {self.width_mm:g}x{self.length_mm:g})",
            "enabled": self.enabled,
            "status": self.status.value,
            "diagnostic": self.diagnostic,
            "shape": self.shape,
            "target_port_uuid": self.target_port_uuid,
            "target_face_fingerprint": self.target_face_fingerprint.to_dict() if self.target_face_fingerprint else None,
            "origin_mm": list(self.origin_mm),
            "x_axis": list(self.x_axis),
            "z_axis": list(self.z_axis),
            "offset_2d_mm": list(self.offset_2d_mm),
            "width_mm": float(self.width_mm),
            "length_mm": float(self.length_mm),
            "depth_mm": float(self.depth_mm) if self.depth_mm is not None else None,
            "rotation_deg": float(self.rotation_deg),
        }


@dataclass
class ChamferFilletOp(ModifierOp):
    """Operator 3: Guide chamfers (hole/shaft entry for L4-B) or stress-relief fillets."""

    op_type: str = field(default="ChamferFilletOp", init=False)
    mode: str = "chamfer"  # "chamfer" | "fillet"
    size_mm: float = 1.0
    # Target edges selected resiliently via port_uuid, geometric circle/point queries, or direct edge_ids
    target_port_uuid: str | None = None
    target_edge_ids: list[int] = field(default_factory=list)
    edge_midpoints_mm: list[tuple[float, float, float]] = field(default_factory=list)
    select_circular_near_mm: tuple[float, float, float] | None = None
    select_radius_mm: float | None = None
    radius_tolerance_mm: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_type": self.op_type,
            "op_id": self.op_id,
            "label": self.label or f"{self.mode.capitalize()} ({self.size_mm:g}mm)",
            "enabled": self.enabled,
            "status": self.status.value,
            "diagnostic": self.diagnostic,
            "mode": self.mode,
            "size_mm": float(self.size_mm),
            "target_port_uuid": self.target_port_uuid,
            "target_edge_ids": list(self.target_edge_ids),
            "edge_midpoints_mm": [list(p) for p in self.edge_midpoints_mm],
            "select_circular_near_mm": list(self.select_circular_near_mm) if self.select_circular_near_mm else None,
            "select_radius_mm": float(self.select_radius_mm) if self.select_radius_mm is not None else None,
            "radius_tolerance_mm": float(self.radius_tolerance_mm),
        }


@dataclass
class FaceOffsetOp(ModifierOp):
    """Operator 4: Planar face push/pull offset for plate thickness, shim height, or shaft extension."""

    op_type: str = field(default="FaceOffsetOp", init=False)
    offset_mm: float = 2.0  # positive = extrude outward along face normal; negative = trim inward
    target_port_uuid: str | None = None
    target_face_id: int | None = None
    target_face_fingerprint: GeometricFingerprint | None = None

    def to_dict(self) -> dict[str, Any]:
        sign = "+" if self.offset_mm >= 0 else ""
        return {
            "op_type": self.op_type,
            "op_id": self.op_id,
            "label": self.label or f"FaceOffset ({sign}{self.offset_mm:g}mm)",
            "enabled": self.enabled,
            "status": self.status.value,
            "diagnostic": self.diagnostic,
            "offset_mm": float(self.offset_mm),
            "target_port_uuid": self.target_port_uuid,
            "target_face_id": self.target_face_id,
            "target_face_fingerprint": self.target_face_fingerprint.to_dict() if self.target_face_fingerprint else None,
        }


@dataclass
class StockBridgeOp(ModifierOp):
    """Operator 5: Generate parametric transition plate / shim / cylindrical bushing between two Ports."""

    op_type: str = field(default="StockBridgeOp", init=False)
    stock_kind: str = "plate"  # "plate" | "shim" | "bushing"
    port_a_instance_id: str | None = None
    port_a_uuid: str | None = None
    port_b_instance_id: str | None = None
    port_b_uuid: str | None = None
    width_mm: float = 80.0
    depth_mm: float = 80.0
    thickness_mm: float = 12.0
    outer_diameter_mm: float = 40.0
    inner_diameter_mm: float = 16.0
    margin_mm: float = 12.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_type": self.op_type,
            "op_id": self.op_id,
            "label": self.label or f"StockBridge ({self.stock_kind} {self.thickness_mm:g}mm)",
            "enabled": self.enabled,
            "status": self.status.value,
            "diagnostic": self.diagnostic,
            "stock_kind": self.stock_kind,
            "port_a_instance_id": self.port_a_instance_id,
            "port_a_uuid": self.port_a_uuid,
            "port_b_instance_id": self.port_b_instance_id,
            "port_b_uuid": self.port_b_uuid,
            "width_mm": float(self.width_mm),
            "depth_mm": float(self.depth_mm),
            "thickness_mm": float(self.thickness_mm),
            "outer_diameter_mm": float(self.outer_diameter_mm),
            "inner_diameter_mm": float(self.inner_diameter_mm),
            "margin_mm": float(self.margin_mm),
        }


def _tuple3(v: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if v is None:
        return default
    return (float(v[0]), float(v[1]), float(v[2]))


def modifier_from_dict(data: dict[str, Any]) -> ModifierOp:
    op_type = str(data.get("op_type") or "")
    if op_type not in MODIFIER_WHITELIST:
        raise ValueError(
            f"Modifier op_type {op_type!r} is not in the 5-op whitelist: {sorted(MODIFIER_WHITELIST)}"
        )
    common = {
        "op_id": str(data.get("op_id") or f"mod-{uuid.uuid4().hex[:10]}"),
        "label": str(data.get("label") or ""),
        "enabled": bool(data.get("enabled", True)),
        "status": ModifierStatus(str(data.get("status") or "pending")),
        "diagnostic": str(data.get("diagnostic") or ""),
    }
    if op_type == "HolePatternOp":
        return HolePatternOp(
            **common,
            target_port_uuid=data.get("target_port_uuid"),
            target_face_fingerprint=GeometricFingerprint.from_dict(data.get("target_face_fingerprint")),
            positions_2d_mm=[(float(p[0]), float(p[1])) for p in data.get("positions_2d_mm") or []],
            hole_kind=str(data.get("hole_kind") or "tapped"),
            thread_spec=data.get("thread_spec"),
            diameter_mm=float(data.get("diameter_mm", 5.0)),
            depth_mm=float(data["depth_mm"]) if data.get("depth_mm") is not None else None,
            counterbore_diameter_mm=(
                float(data["counterbore_diameter_mm"])
                if data.get("counterbore_diameter_mm") is not None
                else None
            ),
            counterbore_depth_mm=(
                float(data["counterbore_depth_mm"])
                if data.get("counterbore_depth_mm") is not None
                else None
            ),
            origin_mm=_tuple3(data.get("origin_mm"), (0.0, 0.0, 0.0)),
            x_axis=_tuple3(data.get("x_axis"), (1.0, 0.0, 0.0)),
            z_axis=_tuple3(data.get("z_axis"), (0.0, 0.0, 1.0)),
            source_instance_id=data.get("source_instance_id"),
            source_port_uuid=data.get("source_port_uuid"),
            auto_fasteners=bool(data.get("auto_fasteners", False)),
            include_washers=bool(data.get("include_washers", True)),
            fastener_length_mm=(
                float(data["fastener_length_mm"]) if data.get("fastener_length_mm") is not None else None
            ),
            flange_thickness_mm=float(data.get("flange_thickness_mm", 0.0)),
        )
    if op_type == "CutoutSlotOp":
        off = data.get("offset_2d_mm") or (0.0, 0.0)
        return CutoutSlotOp(
            **common,
            shape=str(data.get("shape") or "obround_slot"),
            target_port_uuid=data.get("target_port_uuid"),
            target_face_fingerprint=GeometricFingerprint.from_dict(data.get("target_face_fingerprint")),
            origin_mm=_tuple3(data.get("origin_mm"), (0.0, 0.0, 0.0)),
            x_axis=_tuple3(data.get("x_axis"), (1.0, 0.0, 0.0)),
            z_axis=_tuple3(data.get("z_axis"), (0.0, 0.0, 1.0)),
            offset_2d_mm=(float(off[0]), float(off[1])),
            width_mm=float(data.get("width_mm", 10.0)),
            length_mm=float(data.get("length_mm", 24.0)),
            depth_mm=float(data["depth_mm"]) if data.get("depth_mm") is not None else None,
            rotation_deg=float(data.get("rotation_deg", 0.0)),
        )
    if op_type == "ChamferFilletOp":
        near = data.get("select_circular_near_mm")
        return ChamferFilletOp(
            **common,
            mode=str(data.get("mode") or "chamfer"),
            size_mm=float(data.get("size_mm", 1.0)),
            target_port_uuid=data.get("target_port_uuid"),
            target_edge_ids=[int(e) for e in data.get("target_edge_ids") or []],
            edge_midpoints_mm=[_tuple3(p, (0.0, 0.0, 0.0)) for p in data.get("edge_midpoints_mm") or []],
            select_circular_near_mm=_tuple3(near, (0.0, 0.0, 0.0)) if near is not None else None,
            select_radius_mm=(
                float(data["select_radius_mm"]) if data.get("select_radius_mm") is not None else None
            ),
            radius_tolerance_mm=float(data.get("radius_tolerance_mm", 0.25)),
        )
    if op_type == "FaceOffsetOp":
        return FaceOffsetOp(
            **common,
            offset_mm=float(data.get("offset_mm", 2.0)),
            target_port_uuid=data.get("target_port_uuid"),
            target_face_id=int(data["target_face_id"]) if data.get("target_face_id") is not None else None,
            target_face_fingerprint=GeometricFingerprint.from_dict(data.get("target_face_fingerprint")),
        )
    return StockBridgeOp(
        **common,
        stock_kind=str(data.get("stock_kind") or "plate"),
        port_a_instance_id=data.get("port_a_instance_id"),
        port_a_uuid=data.get("port_a_uuid"),
        port_b_instance_id=data.get("port_b_instance_id"),
        port_b_uuid=data.get("port_b_uuid"),
        width_mm=float(data.get("width_mm", 80.0)),
        depth_mm=float(data.get("depth_mm", 80.0)),
        thickness_mm=float(data.get("thickness_mm", 12.0)),
        outer_diameter_mm=float(data.get("outer_diameter_mm", 40.0)),
        inner_diameter_mm=float(data.get("inner_diameter_mm", 16.0)),
        margin_mm=float(data.get("margin_mm", 12.0)),
    )
