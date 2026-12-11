"""L1 Magnetic Port Snap Alignment Solver (SE(3) Port-to-Port Alignment with Flip & Step-Rotation)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from ..domain.math3d import (
    Transform3D,
    compose_transform,
    invert_transform,
    make_orthonormal_frame,
    mat3_to_quat_xyzw,
    rotation_about_axis,
)
from ..domain.ports import PortDatum, interfaces_compatible
from ..domain.scene_graph import AssemblyDocument


@dataclass(frozen=True)
class SnapCandidate:
    parent_instance_id: str
    parent_port_uuid: str
    child_instance_id: str
    child_port_uuid: str
    compatible: bool
    reason: str | None
    distance_mm: float
    aligned_transform: Transform3D | None
    needs_counterpart_holes: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_instance_id": self.parent_instance_id,
            "parent_port_uuid": self.parent_port_uuid,
            "child_instance_id": self.child_instance_id,
            "child_port_uuid": self.child_port_uuid,
            "compatible": self.compatible,
            "reason": self.reason,
            "distance_mm": round(self.distance_mm, 3),
            "aligned_transform": self.aligned_transform.to_dict() if self.aligned_transform else None,
            "needs_counterpart_holes": self.needs_counterpart_holes,
        }


def _port_local_transform(port: PortDatum) -> Transform3D:
    return Transform3D.from_frame(port.origin_mm, port.x_axis, port.z_axis)


def compute_snap_transform(
    *,
    parent_instance_transform: Transform3D,
    parent_port: PortDatum,
    child_port: PortDatum,
    flipped: bool = False,
    step_rotation_deg: float = 0.0,
    axial_offset_mm: float = 0.0,
) -> Transform3D:
    """Compute world SE(3) Transform3D for child instance so `child_port` snaps onto `parent_port`.

    Standard face-to-face / flange-to-flange mating (`flipped=False`):
      - Child port Z_axis opposes Parent port Z_axis (outward normals face each other).
      - For coaxial shaft/bore (`flipped=True` or `flipped=False`), `flipped` reverses insertion direction.
      - `step_rotation_deg` rotates child around Parent port Z_axis (e.g. 0°, 90°, 180°, 270° via R key).
      - `axial_offset_mm` translates along Parent port Z_axis.
    """
    t_parent_world_port = compose_transform(parent_instance_transform, _port_local_transform(parent_port))
    t_child_local_port = _port_local_transform(child_port)

    # Mating transform from Parent port frame to desired Child port frame:
    # Default opposing normals: rotate 180° about X (Z -> -Z, Y -> -Y, X -> +X)
    if not flipped:
        rot_mate = np.diag([1.0, -1.0, -1.0])
    else:
        rot_mate = np.eye(3, dtype=np.float64)

    # Apply step rotation around Parent port's Z axis
    rot_step = rotation_about_axis((0.0, 0.0, 1.0), math.radians(float(step_rotation_deg)))
    rot_rel = rot_step @ rot_mate
    t_rel = Transform3D(
        translation_mm=(0.0, 0.0, float(axial_offset_mm)),
        quaternion_xyzw=mat3_to_quat_xyzw(rot_rel),
    )

    # T_child_world * T_child_local_port = T_parent_world_port * T_rel
    # => T_child_world = T_parent_world_port * T_rel * inv(T_child_local_port)
    desired_child_port_world = compose_transform(t_parent_world_port, t_rel)
    return compose_transform(desired_child_port_world, invert_transform(t_child_local_port))


def find_compatible_snap_targets(
    doc: AssemblyDocument,
    *,
    child_instance_id: str,
    child_port_uuid: str,
    max_distance_mm: float = 5000.0,
    flipped: bool = False,
    step_rotation_deg: float = 0.0,
) -> list[SnapCandidate]:
    """Filter all target ports in the assembly by L1 Port compatibility matrix and sort by proximity."""
    child_inst = doc.instances.get(child_instance_id)
    if child_inst is None:
        raise ValueError(f"Unknown child_instance_id: {child_instance_id!r}")
    child_def = doc.definitions[child_inst.definition_id]
    child_port = child_def.get_port(child_port_uuid)
    if child_port is None:
        raise ValueError(f"Unknown child_port_uuid: {child_port_uuid!r}")

    child_port_world = compose_transform(child_inst.transform, _port_local_transform(child_port))
    c_pos = np.asarray(child_port_world.translation_mm, dtype=np.float64)

    candidates: list[SnapCandidate] = []
    for parent_inst in doc.instances.values():
        if parent_inst.instance_id == child_instance_id or parent_inst.owner_modifier_id is not None:
            continue
        p_def = doc.definitions[parent_inst.definition_id]
        for p_port in p_def.ports:
            if p_port.health == "broken":
                continue
            ok, err_code, err_msg = interfaces_compatible(p_port, child_port)
            if not ok:
                continue
            p_world = compose_transform(parent_inst.transform, _port_local_transform(p_port))
            dist = float(np.linalg.norm(np.asarray(p_world.translation_mm, dtype=np.float64) - c_pos))
            if dist > max_distance_mm:
                continue
            aligned = compute_snap_transform(
                parent_instance_transform=parent_inst.transform,
                parent_port=p_port,
                child_port=child_port,
                flipped=flipped,
                step_rotation_deg=step_rotation_deg,
            )
            needs_holes = {p_port.interface_type, child_port.interface_type} == {"clamp-plane", "bolted-plane"}
            candidates.append(
                SnapCandidate(
                    parent_instance_id=parent_inst.instance_id,
                    parent_port_uuid=p_port.port_uuid,
                    child_instance_id=child_instance_id,
                    child_port_uuid=child_port_uuid,
                    compatible=True,
                    reason=None,
                    distance_mm=dist,
                    aligned_transform=aligned,
                    needs_counterpart_holes=needs_holes,
                )
            )
    candidates.sort(key=lambda c: c.distance_mm)
    return candidates
