"""Deterministic SE(3) rigid-body transform and quaternion utilities (mm, right-handed)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence

import numpy as np


def unit_vec3(vec: Sequence[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,) or not np.isfinite(arr).all():
        raise ValueError(f"Expected finite 3D vector, got {vec!r}")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError(f"Zero-length 3D vector: {vec!r}")
    return arr / norm


def make_orthonormal_frame(
    z_axis: Sequence[float],
    x_hint: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a deterministic right-handed orthonormal basis (x, y, z) from z_axis and optional x_hint."""
    z = unit_vec3(z_axis)
    if x_hint is not None:
        xh = np.asarray(x_hint, dtype=np.float64)
        if xh.shape == (3,) and np.isfinite(xh).all():
            proj = xh - float(np.dot(xh, z)) * z
            if float(np.linalg.norm(proj)) > 1e-8:
                x = proj / float(np.linalg.norm(proj))
                y = np.cross(z, x)
                return x, y / float(np.linalg.norm(y)), z
    # Deterministic fallback reference axis least aligned with z
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = ref - float(np.dot(ref, z)) * z
    x = x / float(np.linalg.norm(x))
    y = np.cross(z, x)
    return x, y / float(np.linalg.norm(y)), z


def quat_xyzw_to_mat3(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Convert unit quaternion [x, y, z, w] to 3x3 proper rotation matrix."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat3_to_quat_xyzw(rot: np.ndarray) -> tuple[float, float, float, float]:
    """Convert 3x3 proper rotation matrix to canonical unit quaternion [x, y, z, w] with w >= 0."""
    m = np.asarray(rot, dtype=np.float64)
    if m.shape != (3, 3):
        raise ValueError(f"Expected 3x3 matrix, got {m.shape}")
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    if w < 0.0 or (abs(w) < 1e-12 and (z < 0.0 or (abs(z) < 1e-12 and (y < 0.0 or (abs(y) < 1e-12 and x < 0.0))))):
        x, y, z, w = -x, -y, -z, -w
    return (float(x), float(y), float(z), float(w))


def rotation_about_axis(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    """Rodrigues rotation formula for rotation about unit axis by angle_rad."""
    u = unit_vec3(axis)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    k = np.array(
        [
            [0.0, -uz, uy],
            [uz, 0.0, -ux],
            [-uy, ux, 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) * c + s * k + (1.0 - c) * np.outer(u, u)


@dataclass(frozen=True)
class Transform3D:
    """Immutable rigid body SE(3) pose in mm with canonical [x, y, z, w] quaternion."""

    translation_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quaternion_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)

    def to_matrix4(self) -> np.ndarray:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = quat_xyzw_to_mat3(self.quaternion_xyzw)
        mat[:3, 3] = np.asarray(self.translation_mm, dtype=np.float64)
        return mat

    def rotation_matrix(self) -> np.ndarray:
        return quat_xyzw_to_mat3(self.quaternion_xyzw)

    @classmethod
    def from_matrix4(cls, mat: np.ndarray) -> Transform3D:
        arr = np.asarray(mat, dtype=np.float64)
        t = (float(arr[0, 3]), float(arr[1, 3]), float(arr[2, 3]))
        q = mat3_to_quat_xyzw(arr[:3, :3])
        return cls(translation_mm=t, quaternion_xyzw=q)

    @classmethod
    def from_frame(
        cls,
        origin_mm: Sequence[float],
        x_axis: Sequence[float],
        z_axis: Sequence[float],
    ) -> Transform3D:
        x, y, z = make_orthonormal_frame(z_axis, x_axis)
        rot = np.column_stack([x, y, z])
        return cls(
            translation_mm=(float(origin_mm[0]), float(origin_mm[1]), float(origin_mm[2])),
            quaternion_xyzw=mat3_to_quat_xyzw(rot),
        )

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "translation_mm": [float(v) for v in self.translation_mm],
            "quaternion_xyzw": [float(v) for v in self.quaternion_xyzw],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Iterable[float]] | None) -> Transform3D:
        if not data:
            return cls()
        t = tuple(float(v) for v in data.get("translation_mm", (0.0, 0.0, 0.0)))
        q = tuple(float(v) for v in data.get("quaternion_xyzw", (0.0, 0.0, 0.0, 1.0)))
        if len(t) != 3 or len(q) != 4:
            raise ValueError(f"Invalid Transform3D dict: {data!r}")
        return cls(translation_mm=(t[0], t[1], t[2]), quaternion_xyzw=(q[0], q[1], q[2], q[3]))


def compose_transform(parent: Transform3D, child: Transform3D) -> Transform3D:
    return Transform3D.from_matrix4(parent.to_matrix4() @ child.to_matrix4())


def invert_transform(tf: Transform3D) -> Transform3D:
    rot_t = tf.rotation_matrix().T
    t = -rot_t @ np.asarray(tf.translation_mm, dtype=np.float64)
    return Transform3D(
        translation_mm=(float(t[0]), float(t[1]), float(t[2])),
        quaternion_xyzw=mat3_to_quat_xyzw(rot_t),
    )


def transform_point(tf: Transform3D, point_mm: Sequence[float]) -> tuple[float, float, float]:
    p = tf.rotation_matrix() @ np.asarray(point_mm, dtype=np.float64) + np.asarray(
        tf.translation_mm, dtype=np.float64
    )
    return (float(p[0]), float(p[1]), float(p[2]))


def transform_direction(tf: Transform3D, direction: Sequence[float]) -> tuple[float, float, float]:
    d = tf.rotation_matrix() @ unit_vec3(direction)
    d = d / float(np.linalg.norm(d))
    return (float(d[0]), float(d[1]), float(d[2]))
