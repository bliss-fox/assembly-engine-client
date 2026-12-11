"""Measured coplanar cylinder hole-pattern clustering and proper SE(3) SVD registration.

All coordinates are determined strictly from exact OCCT measurements; no hole coordinates
are ever guessed or synthesized.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from typing import Any

import numpy as np

from .math3d import mat3_to_quat_xyzw

TOLERANCE_MM = 1e-3
ANGULAR_TOLERANCE = 1e-5


def _dot(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _unit(value: list[float] | tuple[float, ...]) -> list[float]:
    if len(value) != 3 or any(not math.isfinite(item) for item in value):
        raise ValueError("Measured hole direction requires three finite coordinates")
    length = math.hypot(*value)
    if length <= 1e-12:
        raise ValueError("Measured hole direction has zero length")
    return [float(item) / length for item in value]


def _stable_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def cluster_sites(
    sites: list[dict[str, Any]],
    *,
    tolerance_mm: float = TOLERANCE_MM,
) -> list[dict[str, Any]]:
    """Group measured axis/plane hole intersections by directed plane and diameter."""
    clusters: list[dict[str, Any]] = []
    for site in sorted(
        sites, key=lambda row: (tuple(row["point"]), row["axis"]["id"], row["plane"]["id"])
    ):
        axis = site["axis"]["geometry"]["axis"]
        plane = site["plane"]["geometry"]["plane"]
        normal = _unit(plane["directed_normal"])
        direction = _unit(axis["directed_axis"])
        point = [float(v) for v in site["point"]]
        if len(point) != 3 or any(not math.isfinite(item) for item in point):
            raise ValueError("Measured hole center requires three finite coordinates")
        if abs(_dot(direction, normal)) < 1.0 - ANGULAR_TOLERANCE:
            raise ValueError("Measured cylinder is not normal to its contact plane")
        diameter = float(axis["diameter_mm"])
        if not math.isfinite(diameter) or diameter <= 0:
            raise ValueError("Measured cylinder diameter must be positive")
        if abs(_dot([a - b for a, b in zip(point, plane["measured_centroid_mm"])], normal)) > max(
            tolerance_mm, 0.05
        ):
            raise ValueError("Measured hole center is outside its contact plane")

        compatible = [
            group
            for group in clusters
            if _dot(group["normal"], normal) >= 1.0 - ANGULAR_TOLERANCE
            and abs(group["diameter_mm"] - diameter) <= max(tolerance_mm, 0.05)
            and abs(_dot([a - b for a, b in zip(point, group["origin_mm"])], normal))
            <= max(tolerance_mm, 0.05)
        ]
        if compatible:
            group = compatible[0]
        else:
            group = {
                "normal": normal,
                "origin_mm": list(point),
                "diameter_mm": diameter,
                "sites": [],
                "duplicate_witnesses": [],
            }
            clusters.append(group)
        duplicate = next(
            (old for old in group["sites"] if math.dist(old["point"], point) <= max(tolerance_mm, 0.05)),
            None,
        )
        if duplicate is None:
            group["sites"].append(site)
        else:
            group["duplicate_witnesses"].append(
                {
                    "kept_axis_port_id": duplicate["axis"]["id"],
                    "additional_axis_port_id": site["axis"]["id"],
                    "plane_port_id": site["plane"]["id"],
                }
            )
    for group in clusters:
        group["measured_count"] = len(group["sites"])
        group["id"] = "measured-hole-pattern:" + _stable_hash(
            [
                sorted((site["axis"]["id"], site["plane"]["id"]) for site in group["sites"]),
                [round(v, 5) for v in group["normal"]],
                round(group["diameter_mm"], 4),
            ]
        )[:24]
    return sorted(clusters, key=lambda row: row["id"])


def register_points(
    source: Any,
    target: Any,
    *,
    source_normal: list[float] | tuple[float, ...],
    target_normal: list[float] | tuple[float, ...],
    source_labels: list[str] | None = None,
    target_labels: list[str] | None = None,
    tolerance_mm: float = TOLERANCE_MM,
    max_candidates: int = 64,
    allow_target_subset: bool = False,
) -> dict[str, Any]:
    """Compute bounded proper-SE(3) all-hole correspondences with full Kabsch SVD residuals."""
    a = np.asarray(source, dtype=float)
    b = np.asarray(target, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1:] != (3,) or b.shape[1:] != (3,):
        raise ValueError("Measured hole patterns require N by 3 point arrays")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Measured hole patterns require finite coordinates")
    if not len(a) or len(a) > len(b) or (not allow_target_subset and len(a) != len(b)):
        return {
            "state": "conflict",
            "candidates": [],
            "conflicts": [
                {
                    "kind": "measured_count_mismatch",
                    "source_count": len(a),
                    "target_count": len(b),
                }
            ],
        }
    labels_a = list(source_labels) if source_labels is not None else ["hole"] * len(a)
    labels_b = list(target_labels) if target_labels is not None else ["hole"] * len(b)
    if len(labels_a) != len(a) or len(labels_b) != len(b):
        raise ValueError("Each measured hole requires one explicit correspondence label")
    if Counter(labels_a) - Counter(labels_b) or (
        not allow_target_subset and Counter(labels_a) != Counter(labels_b)
    ):
        return {
            "state": "conflict",
            "candidates": [],
            "conflicts": [{"kind": "measured_label_mismatch"}],
        }
    na, nb = np.asarray(_unit(source_normal)), np.asarray(_unit(target_normal))
    if len(a) < 2:
        return {
            "state": "underconstrained",
            "candidates": [],
            "conflicts": [],
            "reason": "One measured hole and a contact plane do not determine yaw about the hole axis.",
        }
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    if max(float(np.abs((a - ca) @ na).max()), float(np.abs((b - cb) @ nb).max())) > tolerance_mm:
        raise ValueError("A measured hole pattern is not coplanar with its contact normal")
    da = np.linalg.norm(a[:, None] - a[None, :], axis=2)
    db = np.linalg.norm(b[:, None] - b[None, :], axis=2)
    if min(
        float(da[np.triu_indices(len(a), 1)].min()),
        float(db[np.triu_indices(len(b), 1)].min()),
    ) <= tolerance_mm:
        raise ValueError("Coincident measured axes must be deduplicated before pattern registration")

    options: list[list[int]] = []
    for i in range(len(a)):
        distances_a = sorted((labels_a[k], float(da[i, k])) for k in range(len(a)))
        compatible: list[int] = []
        for j in range(len(b)):
            if labels_a[i] != labels_b[j]:
                continue
            distances_b = sorted((labels_b[k], float(db[j, k])) for k in range(len(b)))
            cursor = 0
            for required_label, required_distance in distances_a:
                while cursor < len(distances_b) and (
                    distances_b[cursor][0] < required_label
                    or (
                        distances_b[cursor][0] == required_label
                        and distances_b[cursor][1] < required_distance - tolerance_mm
                    )
                ):
                    cursor += 1
                if (
                    cursor == len(distances_b)
                    or distances_b[cursor][0] != required_label
                    or abs(distances_b[cursor][1] - required_distance) > tolerance_mm
                ):
                    break
                cursor += 1
            else:
                compatible.append(j)
        options.append(compatible)

    results: list[dict[str, Any]] = []
    assignment: dict[int, int] = {}
    used: set[int] = set()
    bounded = False
    order = sorted(range(len(a)), key=lambda i: (len(options[i]), labels_a[i], i))

    def fit() -> None:
        paired = b[[assignment[i] for i in range(len(a))]]
        center = paired.mean(axis=0)
        scale = max(float(np.linalg.norm(a - ca, axis=1).max()), 1.0)
        covariance = (a - ca).T @ (paired - center) + scale * scale * np.outer(na, nb)
        u, singular, vt = np.linalg.svd(covariance)
        rank = int(np.count_nonzero(singular > singular[0] * 1e-12))
        if rank < 2:
            return
        correction = np.eye(3)
        correction[2, 2] = float(np.linalg.det(vt.T @ u.T))
        rotation = vt.T @ correction @ u.T
        translation = center - rotation @ ca
        residuals = np.linalg.norm(a @ rotation.T + translation - paired, axis=1)
        normal_error = float(np.linalg.norm(rotation @ na - nb))
        if float(residuals.max()) > tolerance_mm or normal_error > ANGULAR_TOLERANCE:
            return
        quat = list(mat3_to_quat_xyzw(rotation))
        results.append(
            {
                "pose": {"translation_mm": translation.tolist(), "quaternion_xyzw": quat},
                "pairs": [[i, assignment[i]] for i in range(len(a))],
                "residuals_mm": residuals.tolist(),
                "max_error_mm": float(residuals.max()),
                "rms_error_mm": float(np.sqrt(np.mean(residuals**2))),
                "normal_error": normal_error,
                "registration_rank": rank,
                "singular_values": singular.tolist(),
                "rotation_determinant": float(np.linalg.det(rotation)),
            }
        )

    def search(depth: int) -> None:
        nonlocal bounded
        if len(results) >= max_candidates:
            bounded = True
            return
        if depth == len(order):
            fit()
            return
        i = order[depth]
        for j in options[i]:
            if j in used or any(
                abs(float(da[i, old]) - float(db[j, mapped])) > tolerance_mm
                for old, mapped in assignment.items()
            ):
                continue
            assignment[i] = j
            used.add(j)
            search(depth + 1)
            used.remove(j)
            del assignment[i]
            if bounded:
                break

    search(0)
    conflicts: list[dict[str, Any]] = []
    if not results:
        edges_a = sorted((float(da[i, j]), i, j) for i in range(len(a)) for j in range(i))
        edges_b = sorted((float(db[i, j]), i, j) for i in range(len(b)) for j in range(i))
        conflicts = [
            {
                "kind": "hole_spacing_conflict",
                "source_pair": [i, j],
                "target_pair": [k, l],
                "source_distance_mm": x,
                "target_distance_mm": y,
                "deviation_mm": abs(x - y),
            }
            for (x, i, j), (y, k, l) in zip(edges_a, edges_b)
            if abs(x - y) > tolerance_mm
        ]
        if not conflicts:
            conflicts = [{"kind": "orientation_or_label_conflict"}]
    return {
        "state": "ambiguous" if len(results) > 1 or bounded else "matched" if results else "conflict",
        "candidates": results,
        "conflicts": conflicts,
        "candidate_search_bounded": bounded,
        "measured_count": len(a),
        "target_measured_count": len(b),
    }
