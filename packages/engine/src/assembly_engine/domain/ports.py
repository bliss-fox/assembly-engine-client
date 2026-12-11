"""Strongly-typed L1 Port Contract with Decimal exact tolerances, zero-TNP fingerprints, and K_6x6 stiffness.

Purified from mechanical interface specification (12 canonical mechanical interface types,
symmetric compatibility matrix, exact Decimal dimensional/pattern matching) and extended with:
- Immutable `port_uuid` identity (strictly decoupled from transient B-Rep face indices);
- `GeometricFingerprint` for zero-TNP topological inheritance across modifier edits;
- 6x6 contact stiffness & damping matrices `(K_6x6, C_6x6)` for L4-A `ChLinkBushing` compilation.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import math
import re
from typing import Any
import uuid

SCHEMA_VERSION = 3

MATES_BY_KIND: dict[str, frozenset[str]] = {
    "frame": frozenset({"fixed", "prismatic", "cylindrical", "revolute"}),
    "plane": frozenset({"coincident", "signed_distance", "parallel"}),
    "axis": frozenset({"coaxial", "revolute", "cylindrical", "screw"}),
}

INTERFACE_TYPES: dict[str, dict[str, Any]] = {
    "mounting-frame": {
        "kind": "frame",
        "role": "mounting_frame",
        "connection_class": "mount",
        "allowed_mates": ["fixed"],
        "requires": (),
        "load_bearing": True,
    },
    "bolted-plane": {
        "kind": "plane",
        "role": "mounting_plane",
        "connection_class": "bolted_flange",
        "allowed_mates": ["coincident"],
        "requires": ("pattern",),
        "load_bearing": True,
    },
    "clamp-plane": {
        "kind": "plane",
        "role": "mounting_plane",
        "connection_class": "fixture",
        "allowed_mates": ["coincident", "signed_distance"],
        "requires": (),
        "load_bearing": True,
    },
    "pilot-register": {
        "kind": "axis",
        "role": "pilot_register",
        "connection_class": "register",
        "allowed_mates": ["coaxial"],
        "requires": ("size.diameter",),
        "load_bearing": True,
    },
    "shaft-axis": {
        "kind": "axis",
        "role": "shaft_axis",
        "connection_class": "shaft",
        "allowed_mates": ["coaxial"],
        "requires": ("size.diameter",),
        "load_bearing": True,
    },
    "bearing-bore": {
        "kind": "axis",
        "role": "bearing_bore",
        "connection_class": "bearing",
        "allowed_mates": ["coaxial"],
        "requires": ("size.diameter",),
        "load_bearing": True,
    },
    "fastener-axis": {
        "kind": "axis",
        "role": "fastener_axis",
        "connection_class": "fastener",
        "allowed_mates": ["coaxial"],
        "requires": ("size.thread",),
        "load_bearing": False,
    },
    "rail-carriage": {
        "kind": "frame",
        "role": "rail_carriage",
        "connection_class": "linear_guide",
        "allowed_mates": ["prismatic"],
        "requires": ("size.rail_width",),
        "load_bearing": True,
    },
    "ballscrew-nut": {
        "kind": "frame",
        "role": "ballscrew_nut",
        "connection_class": "ballscrew",
        "allowed_mates": ["prismatic"],
        "requires": ("size.screw_diameter",),
        "load_bearing": True,
    },
    "floor-foot": {
        "kind": "axis",
        "role": "floor_foot",
        "connection_class": "leveling_foot",
        "allowed_mates": ["coaxial"],
        "requires": ("size.thread",),
        "load_bearing": True,
    },
    "panel-cutout": {
        "kind": "frame",
        "role": "panel_cutout",
        "connection_class": "panel",
        "allowed_mates": ["fixed"],
        "requires": ("size.cutout",),
        "load_bearing": False,
    },
    "sensor-bracket": {
        "kind": "frame",
        "role": "sensor_bracket",
        "connection_class": "sensor",
        "allowed_mates": ["fixed"],
        "requires": (),
        "load_bearing": True,
    },
}

INTERFACE_TYPE_NAMES: tuple[str, ...] = tuple(INTERFACE_TYPES.keys())
LOAD_BEARING_INTERFACE_TYPES: frozenset[str] = frozenset(
    k for k, meta in INTERFACE_TYPES.items() if meta.get("load_bearing")
)

COMPATIBLE: frozenset[tuple[str, str]] = frozenset(
    {
        ("mounting-frame", "mounting-frame"),
        ("bolted-plane", "bolted-plane"),
        ("clamp-plane", "clamp-plane"),
        # Allow bolted-plane mating onto a blank clamp-plane (e.g. blank baseplate before HolePatternOp projection)
        ("clamp-plane", "bolted-plane"),
        ("bolted-plane", "clamp-plane"),
        ("pilot-register", "pilot-register"),
        ("shaft-axis", "bearing-bore"),
        ("bearing-bore", "shaft-axis"),
        ("shaft-axis", "shaft-axis"),
        ("fastener-axis", "fastener-axis"),
        ("rail-carriage", "rail-carriage"),
        ("ballscrew-nut", "ballscrew-nut"),
        ("floor-foot", "floor-foot"),
        ("fastener-axis", "floor-foot"),
        ("floor-foot", "fastener-axis"),
        ("panel-cutout", "panel-cutout"),
        ("sensor-bracket", "sensor-bracket"),
    }
)

JOINT_TYPE_INTERFACE_PAIRS: dict[str, frozenset[tuple[str, str]]] = {
    "rigid_bolted": frozenset(
        {
            ("bolted-plane", "bolted-plane"),
            ("clamp-plane", "bolted-plane"),
            ("bolted-plane", "clamp-plane"),
            ("mounting-frame", "mounting-frame"),
            ("floor-foot", "floor-foot"),
            ("fastener-axis", "floor-foot"),
            ("floor-foot", "fastener-axis"),
        }
    ),
    "pinned_bolted": frozenset(
        {
            ("bolted-plane", "bolted-plane"),
            ("pilot-register", "pilot-register"),
        }
    ),
    "linear_rail_carriage": frozenset({("rail-carriage", "rail-carriage")}),
    "ballscrew_nut": frozenset({("ballscrew-nut", "ballscrew-nut")}),
    "shaft_coupling": frozenset({("shaft-axis", "shaft-axis")}),
    "bearing_journal": frozenset(
        {("shaft-axis", "bearing-bore"), ("bearing-bore", "shaft-axis")}
    ),
    "jaw_attachment": frozenset(
        {
            ("clamp-plane", "clamp-plane"),
            ("bolted-plane", "bolted-plane"),
            ("mounting-frame", "mounting-frame"),
        }
    ),
    "spring_seat": frozenset(
        {("clamp-plane", "clamp-plane"), ("pilot-register", "pilot-register")}
    ),
    "sensor_bracket": frozenset({("sensor-bracket", "sensor-bracket")}),
    "control_mount": frozenset(
        {
            ("panel-cutout", "panel-cutout"),
            ("mounting-frame", "mounting-frame"),
            ("bolted-plane", "bolted-plane"),
        }
    ),
}

ALLOWED_PATTERN_KINDS: frozenset[str] = frozenset({"rect", "line", "circle", "single", "custom"})
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_THREAD_RE = re.compile(r"^M(\d+(?:\.\d+)?)(?:X(\d+(?:\.\d+)?))?$", re.IGNORECASE)
_AXIS_UNIT_TOL = 1e-5
_AXIS_ORTHO_TOL = 1e-5


def validate_text_id(value: Any, label: str = "id") -> str:
    if not isinstance(value, str) or not _ID_RE.match(value.strip()):
        raise ValueError(f"{label} must match [A-Za-z0-9_.:-], got {value!r}")
    return value.strip()


def parse_decimal_exact(
    value: Any,
    label: str,
    *,
    positive: bool = False,
    allow_zero: bool = False,
) -> Decimal:
    """Convert int/float/str/Decimal to an exact finite Decimal without binary float noise."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{label} must be a finite numeric value, got {value!r}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
        dec = Decimal(str(value))
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{label} cannot be empty")
        try:
            dec = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"{label} is not a valid decimal number: {value!r}") from exc
    else:
        raise ValueError(f"{label} must be numeric, got {type(value).__name__}")
    if not dec.is_finite():
        raise ValueError(f"{label} must be finite, got {value!r}")
    if positive:
        if allow_zero and dec < Decimal(0):
            raise ValueError(f"{label} must be >= 0, got {dec}")
        if not allow_zero and dec <= Decimal(0):
            raise ValueError(f"{label} must be > 0, got {dec}")
    return dec.normalize() if dec != 0 else Decimal(0)


def decimal_to_json_number(dec: Decimal) -> int | float:
    if dec == dec.to_integral_value():
        return int(dec)
    return float(dec)


def parse_thread_spec(raw: Any, label: str = "size.thread") -> tuple[str, Decimal, Decimal | None]:
    """Parse metric thread e.g. 'M6', 'm8', 'M12x1.5' -> ('M12X1.5', Decimal('12'), Decimal('1.5'))."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f'{label} must be a non-empty metric thread string like "M6" or "M12x1.5"')
    cleaned = re.sub(r"\s+", "", raw.strip()).upper().replace("×", "X")
    m = _THREAD_RE.match(cleaned)
    if not m:
        raise ValueError(f"{label} must match metric thread format M<d>[x<pitch>], got {raw!r}")
    dia = parse_decimal_exact(m.group(1), f"{label}.diameter", positive=True)
    pitch = parse_decimal_exact(m.group(2), f"{label}.pitch", positive=True) if m.group(2) else None
    dia_txt = format(dia, "f")
    if pitch is not None:
        pitch_txt = format(pitch, "f")
        return f"M{dia_txt}X{pitch_txt}", dia, pitch
    return f"M{dia_txt}", dia, None


def _parse_nominal_with_tolerance(raw: Any, label: str) -> dict[str, Any]:
    if isinstance(raw, dict):
        if "nominal" not in raw and "nominal_mm" not in raw:
            raise ValueError(f"{label} object must specify nominal (or nominal_mm)")
        nom_val = raw["nominal"] if "nominal" in raw else raw["nominal_mm"]
        nom = parse_decimal_exact(nom_val, f"{label}.nominal", positive=True)
        tol = raw.get("tolerance")
        out: dict[str, Any] = {"nominal_dec": nom, "json": decimal_to_json_number(nom)}
        if tol is not None:
            if isinstance(tol, str):
                tol_clean = tol.strip()
                if not tol_clean:
                    raise ValueError(f"{label}.tolerance string cannot be empty")
                out["tolerance_grade"] = tol_clean
                out["json"] = {"nominal": decimal_to_json_number(nom), "tolerance": tol_clean}
            elif isinstance(tol, (list, tuple)) and len(tol) == 2:
                lo = parse_decimal_exact(tol[0], f"{label}.tolerance[0]")
                hi = parse_decimal_exact(tol[1], f"{label}.tolerance[1]")
                if lo > hi:
                    raise ValueError(f"{label}.tolerance lower bound {lo} > upper bound {hi}")
                out["tolerance_band_dec"] = (lo, hi)
                out["json"] = {
                    "nominal": decimal_to_json_number(nom),
                    "tolerance": [decimal_to_json_number(lo), decimal_to_json_number(hi)],
                }
            elif isinstance(tol, dict) and "lower_mm" in tol and "upper_mm" in tol:
                lo = parse_decimal_exact(tol["lower_mm"], f"{label}.tolerance.lower_mm")
                hi = parse_decimal_exact(tol["upper_mm"], f"{label}.tolerance.upper_mm")
                if lo > hi:
                    raise ValueError(f"{label}.tolerance lower_mm {lo} > upper_mm {hi}")
                out["tolerance_band_dec"] = (lo, hi)
                out["json"] = {
                    "nominal": decimal_to_json_number(nom),
                    "tolerance": {
                        "lower_mm": decimal_to_json_number(lo),
                        "upper_mm": decimal_to_json_number(hi),
                    },
                }
            else:
                raise ValueError(f"Unsupported {label}.tolerance representation: {tol!r}")
        return out
    nom = parse_decimal_exact(raw, label, positive=True)
    return {"nominal_dec": nom, "json": decimal_to_json_number(nom)}


def _parse_cutout(raw: Any, label: str = "size.cutout") -> tuple[tuple[Decimal, Decimal], list[int | float]]:
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        w = parse_decimal_exact(raw[0], f"{label}[0]", positive=True)
        h = parse_decimal_exact(raw[1], f"{label}[1]", positive=True)
    elif isinstance(raw, dict) and "width_mm" in raw and "height_mm" in raw:
        w = parse_decimal_exact(raw["width_mm"], f"{label}.width_mm", positive=True)
        h = parse_decimal_exact(raw["height_mm"], f"{label}.height_mm", positive=True)
    else:
        raise ValueError(f'{label} must be [width_mm, height_mm] or {{"width_mm": w, "height_mm": h}}')
    return (w, h), [decimal_to_json_number(w), decimal_to_json_number(h)]


def _validate_vec3(vec: Any, label: str, *, unit: bool = False) -> tuple[float, float, float]:
    if not isinstance(vec, (list, tuple)) or len(vec) != 3:
        raise ValueError(f"{label} must be a 3-element vector")
    coords: list[float] = []
    for idx, item in enumerate(vec):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{label}[{idx}] must be a number")
        val = float(item)
        if not math.isfinite(val):
            raise ValueError(f"{label}[{idx}] must be finite")
        coords.append(val)
    if unit:
        norm = math.sqrt(sum(c * c for c in coords))
        if abs(norm - 1.0) > _AXIS_UNIT_TOL:
            raise ValueError(f"{label} must be a unit vector (|v|={norm:.8f})")
    return (coords[0], coords[1], coords[2])


def normalize_size_spec(size: Any, interface_type: str) -> tuple[dict[str, Any], dict[str, Any]]:
    if interface_type not in INTERFACE_TYPES:
        raise ValueError(f"Unknown interface_type: {interface_type!r}")
    if size is None:
        raw_size: dict[str, Any] = {}
    elif isinstance(size, dict):
        raw_size = dict(size)
    else:
        raise ValueError("interface size must be an object or null")

    if len(raw_size) > 16:
        raise ValueError("interface size supports at most 16 properties")

    req_size_keys = {
        req.split(".", 1)[1]
        for req in INTERFACE_TYPES[interface_type]["requires"]
        if req.startswith("size.")
    }
    missing = sorted(k for k in req_size_keys if raw_size.get(k) is None)
    if missing:
        raise ValueError(f'interface_type {interface_type!r} requires size field(s): {", ".join(missing)}')

    norm_json: dict[str, Any] = {}
    exact_tokens: dict[str, Any] = {}
    for key, val in raw_size.items():
        validate_text_id(key, "size key")
        if val is None:
            continue
        if key == "thread":
            canon_th, dia_dec, pitch_dec = parse_thread_spec(val, "size.thread")
            norm_json["thread"] = canon_th
            exact_tokens["thread"] = (dia_dec, pitch_dec)
        elif key == "cutout":
            pair_dec, pair_json = _parse_cutout(val, "size.cutout")
            norm_json["cutout"] = pair_json
            exact_tokens["cutout"] = pair_dec
        elif isinstance(val, bool):
            norm_json[key] = val
            exact_tokens[key] = val
        elif isinstance(val, str):
            s_val = val.strip()
            if not s_val:
                raise ValueError(f"size.{key} string cannot be empty")
            norm_json[key] = s_val
            exact_tokens[key] = s_val
        else:
            parsed = _parse_nominal_with_tolerance(val, f"size.{key}")
            norm_json[key] = parsed["json"]
            exact_tokens[key] = parsed

    return norm_json, exact_tokens


def normalize_pattern_spec(
    pattern: Any, interface_type: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if interface_type not in INTERFACE_TYPES:
        raise ValueError(f"Unknown interface_type: {interface_type!r}")
    requires_pattern = "pattern" in INTERFACE_TYPES[interface_type]["requires"]
    if pattern is None:
        if requires_pattern:
            raise ValueError(f"interface_type {interface_type!r} requires a non-null bolt hole pattern")
        return None, None
    if not isinstance(pattern, dict):
        raise ValueError("interface pattern must be an object or null")

    kind = str(pattern.get("kind") or "rect").strip().lower()
    if kind not in ALLOWED_PATTERN_KINDS:
        raise ValueError(f"Unsupported pattern.kind {kind!r}; allowed: {sorted(ALLOWED_PATTERN_KINDS)}")

    raw_count = pattern.get("count")
    if isinstance(raw_count, bool) or not isinstance(raw_count, int) or not (1 <= raw_count <= 256):
        raise ValueError(f"pattern.count must be an integer in [1, 256], got {raw_count!r}")

    canon_thread, th_dia, th_pitch = parse_thread_spec(pattern.get("thread"), "pattern.thread")
    out_json: dict[str, Any] = {"kind": kind, "count": raw_count, "thread": canon_thread}
    exact: dict[str, Any] = {"kind": kind, "count": raw_count, "thread": (th_dia, th_pitch)}

    if kind == "rect":
        if raw_count < 2:
            raise ValueError("rect pattern requires count >= 2")
        px = parse_decimal_exact(pattern.get("pitch_x_mm"), "pattern.pitch_x_mm", positive=True)
        py = parse_decimal_exact(pattern.get("pitch_y_mm"), "pattern.pitch_y_mm", positive=True)
        out_json["pitch_x_mm"] = decimal_to_json_number(px)
        out_json["pitch_y_mm"] = decimal_to_json_number(py)
        exact["pitch_x_mm"] = px
        exact["pitch_y_mm"] = py
    elif kind == "line":
        if raw_count >= 2:
            pitch = parse_decimal_exact(
                pattern.get("pitch_mm") if "pitch_mm" in pattern else pattern.get("pitch_x_mm"),
                "pattern.pitch_mm",
                positive=True,
            )
            out_json["pitch_mm"] = decimal_to_json_number(pitch)
            exact["pitch_mm"] = pitch
    elif kind == "circle":
        if raw_count < 2:
            raise ValueError("circle pattern requires count >= 2")
        bcd = parse_decimal_exact(
            pattern.get("bolt_circle_diameter_mm")
            if "bolt_circle_diameter_mm" in pattern
            else pattern.get("pcd_mm"),
            "pattern.bolt_circle_diameter_mm",
            positive=True,
        )
        out_json["bolt_circle_diameter_mm"] = decimal_to_json_number(bcd)
        exact["bolt_circle_diameter_mm"] = bcd
        if "start_angle_deg" in pattern and pattern["start_angle_deg"] is not None:
            ang = parse_decimal_exact(pattern["start_angle_deg"], "pattern.start_angle_deg")
            out_json["start_angle_deg"] = decimal_to_json_number(ang)
            exact["start_angle_deg"] = ang
    elif kind == "custom":
        pts_raw = pattern.get("positions_mm")
        if not isinstance(pts_raw, (list, tuple)) or len(pts_raw) != raw_count:
            raise ValueError("custom pattern requires positions_mm list matching pattern.count")
        pts_json: list[list[int | float]] = []
        pts_dec: list[tuple[Decimal, Decimal]] = []
        for idx, pt in enumerate(pts_raw):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"pattern.positions_mm[{idx}] must be [x_mm, y_mm]")
            dx = parse_decimal_exact(pt[0], f"pattern.positions_mm[{idx}][0]")
            dy = parse_decimal_exact(pt[1], f"pattern.positions_mm[{idx}][1]")
            pts_dec.append((dx, dy))
            pts_json.append([decimal_to_json_number(dx), decimal_to_json_number(dy)])
        out_json["positions_mm"] = pts_json
        exact["positions_mm"] = tuple(sorted(pts_dec))

    return out_json, exact


def _expand_exact_pattern_positions(ex: dict[str, Any]) -> tuple[tuple[Decimal, Decimal], ...] | None:
    kind = ex["kind"]
    count = int(ex["count"])
    zero = Decimal(0)
    two = Decimal(2)
    if kind == "single":
        return ((zero, zero),) if count == 1 else None
    if kind == "custom":
        pts = ex.get("positions_mm")
        return tuple(pts) if isinstance(pts, tuple) and len(pts) == count else None
    if kind == "line":
        if count == 1:
            return ((zero, zero),)
        pitch: Decimal | None = ex.get("pitch_mm")
        if pitch is None:
            return None
        return tuple(
            (((Decimal(2 * idx - (count - 1)) * pitch) / two).normalize(), zero)
            for idx in range(count)
        )
    if kind == "rect":
        px: Decimal | None = ex.get("pitch_x_mm")
        py: Decimal | None = ex.get("pitch_y_mm")
        if px is None or py is None:
            return None
        hx = px / two
        hy = py / two
        if count == 2:
            return ((-hx, -hy), (hx, hy))
        if count == 4:
            return ((-hx, -hy), (-hx, hy), (hx, -hy), (hx, hy))
        if count == 8:
            return (
                (-hx, -hy),
                (-hx, zero),
                (-hx, hy),
                (zero, -hy),
                (zero, hy),
                (hx, -hy),
                (hx, zero),
                (hx, hy),
            )
        if count >= 4 and count % 2 == 0:
            cols = count // 2
            xs = [-hx + (px * Decimal(c)) / Decimal(cols - 1) for c in range(cols)]
            pts_list: list[tuple[Decimal, Decimal]] = []
            for x_val in xs:
                pts_list.append((x_val, -hy))
                pts_list.append((x_val, hy))
            return tuple(pts_list)
        return None
    if kind == "circle":
        bcd: Decimal | None = ex.get("bolt_circle_diameter_mm")
        if bcd is None or count < 2:
            return None
        r = float(bcd) / 2.0
        start_rad = math.radians(float(ex.get("start_angle_deg", Decimal(0))))
        pts_circ: list[tuple[Decimal, Decimal]] = []
        for idx in range(count):
            ang = start_rad + 2.0 * math.pi * idx / count
            cx = Decimal(str(round(r * math.cos(ang), 4)))
            cy = Decimal(str(round(r * math.sin(ang), 4)))
            pts_circ.append((cx, cy))
        return tuple(pts_circ)
    return None


def expand_pattern_positions_mm(
    pattern: dict[str, Any] | None,
    interface_type: str = "bolted-plane",
) -> list[list[float]]:
    _, ex = normalize_pattern_spec(pattern, interface_type)
    if ex is None:
        raise ValueError(f"interface_type {interface_type!r} has no bolt pattern to expand")
    pts = _expand_exact_pattern_positions(ex)
    if pts is None:
        raise ValueError(
            f'Cannot deterministically expand bolt pattern kind={ex["kind"]!r} count={ex["count"]}; '
            "declare explicit custom positions_mm"
        )
    return [[float(dx), float(dy)] for dx, dy in pts]


@dataclass(frozen=True)
class StiffnessMatrix6x6:
    """Six-DOF contact stiffness K_6x6 and damping C_6x6 at a Port frame.

    Order of DOFs in local Port coordinates: [tx, ty, tz, rx, ry, rz]
    Units: translational stiffness in N/mm, rotational stiffness in N*mm/rad;
           translational damping in N*s/mm, rotational damping in N*mm*s/rad.
    """

    k_matrix: tuple[tuple[float, ...], ...]
    c_matrix: tuple[tuple[float, ...], ...]

    @classmethod
    def from_diagonal(
        cls,
        k_diag: tuple[float, float, float, float, float, float],
        c_diag: tuple[float, float, float, float, float, float] | None = None,
    ) -> StiffnessMatrix6x6:
        if len(k_diag) != 6:
            raise ValueError("k_diag must have 6 elements [kx, ky, kz, krx, kry, krz]")
        if any(not math.isfinite(v) or v < 0.0 for v in k_diag):
            raise ValueError(f"k_diag entries must be finite and >= 0: {k_diag!r}")
        if c_diag is None:
            c_diag = tuple(round(v * 0.002, 6) for v in k_diag)
        if len(c_diag) != 6 or any(not math.isfinite(v) or v < 0.0 for v in c_diag):
            raise ValueError(f"c_diag entries must be finite and >= 0: {c_diag!r}")
        k_mat = tuple(tuple(float(k_diag[i]) if i == j else 0.0 for j in range(6)) for i in range(6))
        c_mat = tuple(tuple(float(c_diag[i]) if i == j else 0.0 for j in range(6)) for i in range(6))
        return cls(k_matrix=k_mat, c_matrix=c_mat)

    def diagonal_k(self) -> list[float]:
        return [float(self.k_matrix[i][i]) for i in range(6)]

    def diagonal_c(self) -> list[float]:
        return [float(self.c_matrix[i][i]) for i in range(6)]

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_6x6": [list(row) for row in self.k_matrix],
            "c_6x6": [list(row) for row in self.c_matrix],
            "k_diag": self.diagonal_k(),
            "c_diag": self.diagonal_c(),
            "units": {"trans": "N/mm", "rot": "N*mm/rad"},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StiffnessMatrix6x6 | None:
        if data is None:
            return None
        if "k_6x6" in data:
            k_raw = data["k_6x6"]
            c_raw = data.get("c_6x6")
            if not isinstance(k_raw, list) or len(k_raw) != 6 or any(len(r) != 6 for r in k_raw):
                raise ValueError("k_6x6 must be a 6x6 numeric matrix")
            k_mat = tuple(tuple(float(v) for v in row) for row in k_raw)
            if c_raw is None:
                c_mat = tuple(
                    tuple(float(k_mat[i][j]) * 0.002 for j in range(6)) for i in range(6)
                )
            else:
                if not isinstance(c_raw, list) or len(c_raw) != 6 or any(len(r) != 6 for r in c_raw):
                    raise ValueError("c_6x6 must be a 6x6 numeric matrix")
                c_mat = tuple(tuple(float(v) for v in row) for row in c_raw)
            return cls(k_matrix=k_mat, c_matrix=c_mat)
        if "k_diag" in data:
            kd = tuple(float(v) for v in data["k_diag"])
            cd = tuple(float(v) for v in data["c_diag"]) if "c_diag" in data else None
            return cls.from_diagonal(kd, cd)  # type: ignore[arg-type]
        raise ValueError("StiffnessMatrix6x6 dict requires k_6x6 or k_diag")


_DEFAULT_STIFFNESS_DIAG: dict[str, tuple[float, float, float, float, float, float]] = {
    "bolted-plane": (2.5e5, 2.5e5, 8.0e5, 1.2e8, 1.2e8, 9.0e7),
    "mounting-frame": (2.0e5, 2.0e5, 6.0e5, 1.0e8, 1.0e8, 8.0e7),
    "clamp-plane": (1.0e5, 1.0e5, 4.0e5, 6.0e7, 6.0e7, 4.0e7),
    "pilot-register": (3.0e5, 3.0e5, 1.0e4, 5.0e7, 5.0e7, 0.0),
    "shaft-axis": (1.8e5, 1.8e5, 5.0e4, 4.0e7, 4.0e7, 0.0),
    "bearing-bore": (2.2e5, 2.2e5, 6.0e4, 4.5e7, 4.5e7, 0.0),
    "rail-carriage": (3.5e5, 3.5e5, 0.0, 2.0e8, 2.0e8, 1.5e8),
    "ballscrew-nut": (1.5e5, 1.5e5, 4.5e5, 5.0e7, 5.0e7, 0.0),
    "fastener-axis": (5.0e4, 5.0e4, 1.5e5, 1.0e7, 1.0e7, 0.0),
    "floor-foot": (4.0e4, 4.0e4, 3.0e5, 2.0e7, 2.0e7, 1.0e7),
    "panel-cutout": (2.0e4, 2.0e4, 2.0e4, 5.0e6, 5.0e6, 5.0e6),
    "sensor-bracket": (3.0e4, 3.0e4, 5.0e4, 8.0e6, 8.0e6, 6.0e6),
}


def default_stiffness_for_interface(interface_type: str) -> StiffnessMatrix6x6:
    diag = _DEFAULT_STIFFNESS_DIAG.get(interface_type, (1.0e5, 1.0e5, 1.0e5, 5.0e7, 5.0e7, 5.0e7))
    return StiffnessMatrix6x6.from_diagonal(diag)


@dataclass
class GeometricFingerprint:
    """Topological-invariant fingerprint used alongside OCCT Modified()/Generated() to defeat TNP."""

    surface_kind: str  # "plane" | "cylinder" | "cone" | "compound"
    normal_or_axis: tuple[float, float, float]
    centroid_mm: tuple[float, float, float]
    radius_mm: float | None = None
    area_mm2: float | None = None
    plane_offset_mm: float | None = None
    is_internal: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "surface_kind": self.surface_kind,
            "normal_or_axis": list(self.normal_or_axis),
            "centroid_mm": list(self.centroid_mm),
            "radius_mm": self.radius_mm,
            "area_mm2": self.area_mm2,
            "plane_offset_mm": self.plane_offset_mm,
            "is_internal": self.is_internal,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> GeometricFingerprint | None:
        if data is None:
            return None
        n = data["normal_or_axis"]
        c = data["centroid_mm"]
        return cls(
            surface_kind=str(data["surface_kind"]),
            normal_or_axis=(float(n[0]), float(n[1]), float(n[2])),
            centroid_mm=(float(c[0]), float(c[1]), float(c[2])),
            radius_mm=float(data["radius_mm"]) if data.get("radius_mm") is not None else None,
            area_mm2=float(data["area_mm2"]) if data.get("area_mm2") is not None else None,
            plane_offset_mm=(
                float(data["plane_offset_mm"]) if data.get("plane_offset_mm") is not None else None
            ),
            is_internal=bool(data["is_internal"]) if data.get("is_internal") is not None else None,
        )


@dataclass
class PortDatum:
    """Strongly-typed mechanical interface Port bound by immutable port_uuid (never face index)."""

    port_uuid: str
    name: str
    interface_type: str
    origin_mm: tuple[float, float, float]
    x_axis: tuple[float, float, float]
    z_axis: tuple[float, float, float]
    size: dict[str, Any] = field(default_factory=dict)
    pattern: dict[str, Any] | None = None
    stiffness: StiffnessMatrix6x6 | None = None
    anchor_face_id: int | None = None
    anchor_edge_ids: list[int] = field(default_factory=list)
    fingerprint: GeometricFingerprint | None = None
    semantic_source: str = "deterministic"  # "deterministic" | "ai_classified" | "user"
    confidence: float = 1.0
    health: str = "valid"  # "valid" | "evolved" | "broken"
    health_note: str = ""

    def __post_init__(self) -> None:
        if self.interface_type not in INTERFACE_TYPES:
            raise ValueError(f"Unknown interface_type: {self.interface_type!r}")
        self.origin_mm = _validate_vec3(self.origin_mm, f"port {self.name} origin_mm", unit=False)
        self.x_axis = _validate_vec3(self.x_axis, f"port {self.name} x_axis", unit=True)
        self.z_axis = _validate_vec3(self.z_axis, f"port {self.name} z_axis", unit=True)
        dot_xz = sum(a * b for a, b in zip(self.x_axis, self.z_axis))
        if abs(dot_xz) > _AXIS_ORTHO_TOL:
            raise ValueError(f"Port {self.name} x_axis and z_axis must be orthogonal (dot={dot_xz:.6f})")
        norm_size, _ = normalize_size_spec(self.size, self.interface_type)
        norm_pattern, _ = normalize_pattern_spec(self.pattern, self.interface_type)
        self.size = norm_size
        self.pattern = norm_pattern
        if self.stiffness is None:
            self.stiffness = default_stiffness_for_interface(self.interface_type)

    @property
    def kind(self) -> str:
        return str(INTERFACE_TYPES[self.interface_type]["kind"])

    @property
    def role(self) -> str:
        return str(INTERFACE_TYPES[self.interface_type]["role"])

    @property
    def allowed_mates(self) -> list[str]:
        return list(INTERFACE_TYPES[self.interface_type]["allowed_mates"])

    @classmethod
    def create(
        cls,
        *,
        name: str,
        interface_type: str,
        origin_mm: tuple[float, float, float],
        x_axis: tuple[float, float, float],
        z_axis: tuple[float, float, float],
        size: dict[str, Any] | None = None,
        pattern: dict[str, Any] | None = None,
        stiffness: StiffnessMatrix6x6 | None = None,
        anchor_face_id: int | None = None,
        anchor_edge_ids: list[int] | None = None,
        fingerprint: GeometricFingerprint | None = None,
        semantic_source: str = "deterministic",
        confidence: float = 1.0,
        port_uuid: str | None = None,
    ) -> PortDatum:
        return cls(
            port_uuid=port_uuid or f"port-{uuid.uuid4().hex[:12]}",
            name=name,
            interface_type=interface_type,
            origin_mm=origin_mm,
            x_axis=x_axis,
            z_axis=z_axis,
            size=size or {},
            pattern=pattern,
            stiffness=stiffness,
            anchor_face_id=anchor_face_id,
            anchor_edge_ids=list(anchor_edge_ids or []),
            fingerprint=fingerprint,
            semantic_source=semantic_source,
            confidence=confidence,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "port_uuid": self.port_uuid,
            "id": self.port_uuid,
            "name": self.name,
            "interface_type": self.interface_type,
            "kind": self.kind,
            "role": self.role,
            "allowed_mates": self.allowed_mates,
            "origin_mm": list(self.origin_mm),
            "x_axis": list(self.x_axis),
            "z_axis": list(self.z_axis),
            "size": deepcopy(self.size),
            "pattern": deepcopy(self.pattern),
            "stiffness": self.stiffness.to_dict() if self.stiffness else None,
            "anchor_face_id": self.anchor_face_id,
            "anchor_edge_ids": list(self.anchor_edge_ids),
            "fingerprint": self.fingerprint.to_dict() if self.fingerprint else None,
            "semantic_source": self.semantic_source,
            "confidence": self.confidence,
            "health": self.health,
            "health_note": self.health_note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PortDatum:
        o = data["origin_mm"]
        x = data["x_axis"]
        z = data["z_axis"]
        return cls(
            port_uuid=str(data.get("port_uuid") or data.get("id") or f"port-{uuid.uuid4().hex[:12]}"),
            name=str(data.get("name") or data.get("id") or "Port"),
            interface_type=str(data["interface_type"]),
            origin_mm=(float(o[0]), float(o[1]), float(o[2])),
            x_axis=(float(x[0]), float(x[1]), float(x[2])),
            z_axis=(float(z[0]), float(z[1]), float(z[2])),
            size=dict(data.get("size") or {}),
            pattern=deepcopy(data.get("pattern")),
            stiffness=StiffnessMatrix6x6.from_dict(data.get("stiffness")),
            anchor_face_id=int(data["anchor_face_id"]) if data.get("anchor_face_id") is not None else None,
            anchor_edge_ids=[int(e) for e in data.get("anchor_edge_ids") or []],
            fingerprint=GeometricFingerprint.from_dict(data.get("fingerprint")),
            semantic_source=str(data.get("semantic_source") or "deterministic"),
            confidence=float(data.get("confidence", 1.0)),
            health=str(data.get("health") or "valid"),
            health_note=str(data.get("health_note") or ""),
        )


def validate_port_dict(row: dict[str, Any]) -> dict[str, Any]:
    return PortDatum.from_dict(row).to_dict()


def _threads_equal(
    t_a: tuple[Decimal, Decimal | None], t_b: tuple[Decimal, Decimal | None]
) -> bool:
    dia_a, pitch_a = t_a
    dia_b, pitch_b = t_b
    if dia_a != dia_b:
        return False
    if pitch_a is not None and pitch_b is not None and pitch_a != pitch_b:
        return False
    return True


def _nominal_tokens_equal(tok_a: Any, tok_b: Any) -> bool:
    if isinstance(tok_a, dict) and "nominal_dec" in tok_a and isinstance(tok_b, dict) and "nominal_dec" in tok_b:
        if tok_a["nominal_dec"] != tok_b["nominal_dec"]:
            return False
        band_a = tok_a.get("tolerance_band_dec")
        band_b = tok_b.get("tolerance_band_dec")
        if band_a is not None and band_b is not None:
            if max(band_a[0], band_b[0]) > min(band_a[1], band_b[1]) and band_a != band_b:
                return False
        return True
    return tok_a == tok_b


def sizes_compatible(
    size_a: dict[str, Any] | None,
    type_a: str,
    size_b: dict[str, Any] | None,
    type_b: str,
) -> tuple[bool, str | None]:
    _, tok_a = normalize_size_spec(size_a, type_a)
    _, tok_b = normalize_size_spec(size_b, type_b)
    shared_keys = set(tok_a.keys()) & set(tok_b.keys())
    req_a = {r.split(".", 1)[1] for r in INTERFACE_TYPES[type_a]["requires"] if r.startswith("size.")}
    req_b = {r.split(".", 1)[1] for r in INTERFACE_TYPES[type_b]["requires"] if r.startswith("size.")}
    for key in sorted(shared_keys | req_a | req_b):
        if key not in tok_a or key not in tok_b:
            return False, f"missing required size.{key} on mated interface"
        va, vb = tok_a[key], tok_b[key]
        if key == "thread":
            if not _threads_equal(va, vb):
                return False, f'thread mismatch: {size_a and size_a.get("thread")!r} != {size_b and size_b.get("thread")!r}'
        elif key == "cutout":
            if va != vb:
                return False, f"cutout mismatch: {va} != {vb}"
        elif isinstance(va, dict) and "nominal_dec" in va and isinstance(vb, dict) and "nominal_dec" in vb:
            if {type_a, type_b} == {"shaft-axis", "bearing-bore"}:
                if va["nominal_dec"] != vb["nominal_dec"]:
                    return False, f'size.{key} nominal mismatch: {va["nominal_dec"]} != {vb["nominal_dec"]}'
            elif not _nominal_tokens_equal(va, vb):
                return False, f'size.{key} mismatch: {va["json"]!r} != {vb["json"]!r}'
        elif va != vb:
            return False, f"size.{key} mismatch: {va!r} != {vb!r}"
    return True, None


def patterns_compatible(
    pattern_a: dict[str, Any] | None,
    type_a: str,
    pattern_b: dict[str, Any] | None,
    type_b: str,
) -> tuple[bool, str | None]:
    _, ex_a = normalize_pattern_spec(pattern_a, type_a)
    _, ex_b = normalize_pattern_spec(pattern_b, type_b)
    if ex_a is None and ex_b is None:
        return True, None
    # Blank mounting surface (`clamp-plane`) accepts a `bolted-plane` for in-place counter-part HolePatternOp!
    if {type_a, type_b} == {"clamp-plane", "bolted-plane"}:
        return True, None
    if ex_a is None or ex_b is None:
        return False, "bolt pattern missing on one side of mated interface"
    if ex_a["count"] != ex_b["count"]:
        return False, f'pattern.count mismatch: {ex_a["count"]} != {ex_b["count"]}'
    if not _threads_equal(ex_a["thread"], ex_b["thread"]):
        return False, "pattern.thread mismatch"
    if ex_a["kind"] != ex_b["kind"]:
        if "custom" in (ex_a["kind"], ex_b["kind"]):
            pts_a = _expand_exact_pattern_positions(ex_a)
            pts_b = _expand_exact_pattern_positions(ex_b)
            if pts_a is not None and pts_b is not None:
                norm_a = tuple(sorted((x + Decimal(0), y + Decimal(0)) for x, y in pts_a))
                norm_b = tuple(sorted((x + Decimal(0), y + Decimal(0)) for x, y in pts_b))
                if norm_a == norm_b:
                    return True, None
        return False, f'pattern.kind mismatch: {ex_a["kind"]!r} != {ex_b["kind"]!r}'
    for geom_k in ("pitch_x_mm", "pitch_y_mm", "pitch_mm", "bolt_circle_diameter_mm", "positions_mm"):
        if ex_a.get(geom_k) != ex_b.get(geom_k):
            return False, f"pattern.{geom_k} mismatch: {ex_a.get(geom_k)} != {ex_b.get(geom_k)}"
    return True, None


def interfaces_compatible(
    parent_port: PortDatum | dict[str, Any],
    child_port: PortDatum | dict[str, Any],
    *,
    joint_type: str | None = None,
) -> tuple[bool, str | None, str | None]:
    p = parent_port if isinstance(parent_port, PortDatum) else PortDatum.from_dict(parent_port)
    c = child_port if isinstance(child_port, PortDatum) else PortDatum.from_dict(child_port)
    pt, ct = p.interface_type, c.interface_type

    if (pt, ct) not in COMPATIBLE:
        return False, "incompatible_interface_type", f"({pt!r}, {ct!r}) is not in COMPATIBLE"
    if joint_type is not None:
        allowed_pairs = JOINT_TYPE_INTERFACE_PAIRS.get(joint_type)
        if allowed_pairs is None:
            return False, "unknown_joint_type", f"Unknown joint_type {joint_type!r}"
        if (pt, ct) not in allowed_pairs:
            return (
                False,
                "joint_interface_mismatch",
                f"joint_type {joint_type!r} does not permit interface pair ({pt!r}, {ct!r})",
            )
    size_ok, size_msg = sizes_compatible(p.size, pt, c.size, ct)
    if not size_ok:
        return False, "interface_size_mismatch", size_msg
    pat_ok, pat_msg = patterns_compatible(p.pattern, pt, c.pattern, ct)
    if not pat_ok:
        return False, "interface_pattern_mismatch", pat_msg
    return True, None, None
