"""Pure mechanical ISO/GB metric fastener dimensional reference tables (zero BOM/ERP coupling).

Tables provide nominal mm dimensions for:
- ISO 68-1 / GB/T 196 metric coarse & fine threads (M2..M20)
- ISO 4762 / GB/T 70.1 socket head cap screws
- ISO 7380 / GB/T 70.2 button head screws
- ISO 4032 / GB/T 6170 hexagon nuts
- ISO 7089 / GB/T 97.1 plain washers
- ISO 2338 / GB/T 119 cylindrical dowel pins
- ISO 273 medium-series clearance holes & DIN 974-1 counterbores
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any

from .ports import parse_thread_spec

COARSE: dict[float, float] = {
    2.0: 0.4,
    2.5: 0.45,
    3.0: 0.5,
    3.5: 0.6,
    4.0: 0.7,
    5.0: 0.8,
    6.0: 1.0,
    8.0: 1.25,
    10.0: 1.5,
    12.0: 1.75,
    14.0: 2.0,
    16.0: 2.0,
    18.0: 2.5,
    20.0: 2.5,
}

FINE: dict[float, tuple[float, ...]] = {
    2.0: (0.25,),
    2.5: (0.35,),
    3.0: (0.35,),
    3.5: (0.35,),
    4.0: (0.5,),
    5.0: (0.5,),
    6.0: (0.5, 0.75),
    8.0: (0.5, 0.75, 1.0),
    10.0: (0.5, 0.75, 1.0, 1.25),
    12.0: (0.5, 0.75, 1.0, 1.25, 1.5),
    14.0: (0.5, 0.75, 1.0, 1.25, 1.5),
    16.0: (0.5, 0.75, 1.0, 1.25, 1.5),
    18.0: (0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
    20.0: (0.5, 0.75, 1.0, 1.25, 1.5, 2.0),
}

# ISO 68-1 / GB/T 196 basic minor diameter D1 = D - 1.08253175 * P and standard tap-drill diameter (mm)
ISO_METRIC_INTERNAL_BORE_BANDS: tuple[tuple[float, float, float, float, float, float], ...] = tuple(
    (
        d,
        p,
        round(d - 1.08253175 * p, 4),
        round(d - p, 4),
        round(d - 1.08253175 * p - max(0.05, 0.015 * d), 4),
        round(d - p + max(0.08, 0.02 * d), 4),
    )
    for d, p in sorted(COARSE.items())
)

_STD_TAP_DRILL: dict[float, float] = {
    2.0: 1.6,
    2.5: 2.05,
    3.0: 2.5,
    3.5: 2.9,
    4.0: 3.3,
    5.0: 4.2,
    6.0: 5.0,
    8.0: 6.8,
    10.0: 8.5,
    12.0: 10.2,
    14.0: 12.0,
    16.0: 14.0,
    18.0: 15.5,
    20.0: 17.5,
}

# ISO 273 medium-series through clearance hole diameter (mm)
CLEARANCE_HOLE_MEDIUM: dict[float, float] = {
    2.0: 2.4,
    2.5: 2.9,
    3.0: 3.4,
    3.5: 3.9,
    4.0: 4.5,
    5.0: 5.5,
    6.0: 6.6,
    8.0: 9.0,
    10.0: 11.0,
    12.0: 13.5,
    14.0: 15.5,
    16.0: 17.5,
    18.0: 20.0,
    20.0: 22.0,
}

# DIN 974-1 / ISO 4762 counterbore (cb_diameter_mm, cb_depth_mm)
COUNTERBORE_ISO4762: dict[float, tuple[float, float]] = {
    2.0: (4.4, 2.2),
    2.5: (5.4, 2.8),
    3.0: (6.0, 3.4),
    4.0: (8.0, 4.4),
    5.0: (10.0, 5.4),
    6.0: (11.0, 6.4),
    8.0: (15.0, 8.6),
    10.0: (18.0, 10.6),
    12.0: (20.0, 12.6),
    16.0: (26.0, 16.6),
    20.0: (33.0, 20.6),
}

# ISO 4762 / GB/T 70.1: diameter -> (head_diameter, head_height, socket_af, socket_depth)
SOCKET: dict[float, tuple[float, float, float, float]] = {
    2.0: (3.8, 2.0, 1.5, 1.0),
    2.5: (4.5, 2.5, 2.0, 1.1),
    3.0: (5.5, 3.0, 2.5, 1.3),
    4.0: (7.0, 4.0, 3.0, 2.0),
    5.0: (8.5, 5.0, 4.0, 2.5),
    6.0: (10.0, 6.0, 5.0, 3.0),
    8.0: (13.0, 8.0, 6.0, 4.0),
    10.0: (16.0, 10.0, 8.0, 5.0),
    12.0: (18.0, 12.0, 10.0, 6.0),
    14.0: (21.0, 14.0, 12.0, 7.0),
    16.0: (24.0, 16.0, 14.0, 8.0),
    18.0: (27.0, 18.0, 14.0, 9.0),
    20.0: (30.0, 20.0, 17.0, 10.0),
}

# ISO 7380 / GB/T 70.2: diameter -> (head_diameter, head_height, socket_af, socket_depth)
BUTTON: dict[float, tuple[float, float, float, float]] = {
    3.0: (5.7, 1.65, 2.0, 1.04),
    4.0: (7.6, 2.2, 2.5, 1.3),
    5.0: (9.5, 2.75, 3.0, 1.56),
    6.0: (10.5, 3.3, 4.0, 2.08),
    8.0: (14.0, 4.4, 5.0, 2.6),
    10.0: (17.5, 5.5, 6.0, 3.12),
    12.0: (21.0, 6.6, 8.0, 4.16),
    16.0: (28.0, 8.8, 10.0, 5.2),
}

# ISO 4032 / GB/T 6170: diameter -> (across_flats, height)
NUT: dict[float, tuple[float, float]] = {
    2.0: (4.0, 1.6),
    2.5: (5.0, 2.0),
    3.0: (5.5, 2.4),
    4.0: (7.0, 3.2),
    5.0: (8.0, 4.7),
    6.0: (10.0, 5.2),
    8.0: (13.0, 6.8),
    10.0: (16.0, 8.4),
    12.0: (18.0, 10.8),
    14.0: (21.0, 12.8),
    16.0: (24.0, 14.8),
    18.0: (27.0, 15.8),
    20.0: (30.0, 18.0),
}

# ISO 7089 / GB/T 97.1: diameter -> (bore_diameter, outer_diameter, thickness)
WASHER: dict[float, tuple[float, float, float]] = {
    2.0: (2.2, 5.0, 0.3),
    2.5: (2.7, 6.0, 0.5),
    3.0: (3.2, 7.0, 0.5),
    3.5: (3.7, 8.0, 0.5),
    4.0: (4.3, 9.0, 0.8),
    5.0: (5.3, 10.0, 1.0),
    6.0: (6.4, 12.0, 1.6),
    8.0: (8.4, 16.0, 1.6),
    10.0: (10.5, 20.0, 2.0),
    12.0: (13.0, 24.0, 2.5),
    14.0: (15.0, 28.0, 2.5),
    16.0: (17.0, 30.0, 3.0),
    18.0: (19.0, 34.0, 3.0),
    20.0: (21.0, 37.0, 3.0),
}

STANDARD_SCREW_LENGTHS: tuple[float, ...] = (
    6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0, 60.0, 70.0, 80.0
)


@dataclass(frozen=True)
class FastenerSpec:
    kind: str  # "socket" | "button" | "washer" | "nut" | "pin"
    standard: str
    diameter_mm: float
    pitch_mm: float | None = None
    length_mm: float | None = None

    @property
    def label(self) -> str:
        d = f"{self.diameter_mm:g}"
        if self.kind in ("socket", "button"):
            return f"ISO4762 M{d}x{self.length_mm:g}" if self.kind == "socket" else f"ISO7380 M{d}x{self.length_mm:g}"
        if self.kind == "washer":
            return f"ISO7089 M{d}"
        if self.kind == "nut":
            return f"ISO4032 M{d}"
        return f"ISO2338 D{d}x{self.length_mm:g}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "standard": self.standard,
            "diameter_mm": self.diameter_mm,
            "pitch_mm": self.pitch_mm,
            "length_mm": self.length_mm,
            "label": self.label,
        }


def iso_metric_thread_from_bore(diameter_mm: float) -> dict[str, Any] | None:
    """Recognize ISO metric coarse tapped hole OR ISO 273 medium clearance hole from exact measured bore diameter."""
    if not isinstance(diameter_mm, (int, float)) or not isfinite(diameter_mm) or diameter_mm <= 0:
        return None
    val = float(diameter_mm)
    best: tuple[float, dict[str, Any]] | None = None

    # Evaluate ISO 68-1 minor diameter & ISO 2306 tap-drill bands
    for d, p, d1, tap, lo, hi in ISO_METRIC_INTERNAL_BORE_BANDS:
        std_tap = _STD_TAP_DRILL.get(d, tap)
        band_hi = max(hi, std_tap + 0.06)
        if lo <= val <= band_hi:
            dist = min(abs(val - d1), abs(val - tap), abs(val - std_tap))
            if best is None or dist < best[0]:
                best = (
                    dist,
                    {
                        "thread_size": f"M{d:g}",
                        "diameter_mm": d,
                        "pitch_mm": p,
                        "minor_diameter_mm": d1,
                        "tap_drill_mm": std_tap,
                        "hole_role": "tapped",
                    },
                )

    # Evaluate ISO 273 medium clearance holes in parallel and pick strictly closest standard diameter
    # (e.g. Ø6.600mm is exact M6 clearance dist=0.000 vs M8 minor D1=6.647mm dist=0.047)
    for d, clr in sorted(CLEARANCE_HOLE_MEDIUM.items()):
        dist = abs(val - clr)
        if dist <= 0.10:
            if best is None or dist < best[0] - 1e-6:
                best = (
                    dist,
                    {
                        "thread_size": f"M{d:g}",
                        "diameter_mm": d,
                        "pitch_mm": COARSE[d],
                        "clearance_diameter_mm": clr,
                        "hole_role": "clearance",
                    },
                )
    return None if best is None else best[1]


def tap_drill_diameter_mm(thread_spec: str) -> float:
    _, dia_dec, _ = parse_thread_spec(thread_spec)
    d = float(dia_dec)
    if d not in _STD_TAP_DRILL:
        raise ValueError(f"Unsupported metric thread diameter {thread_spec!r}")
    return _STD_TAP_DRILL[d]


def clearance_hole_diameter_mm(thread_spec: str) -> float:
    _, dia_dec, _ = parse_thread_spec(thread_spec)
    d = float(dia_dec)
    if d not in CLEARANCE_HOLE_MEDIUM:
        raise ValueError(f"Unsupported metric thread diameter {thread_spec!r}")
    return CLEARANCE_HOLE_MEDIUM[d]


def counterbore_spec_mm(thread_spec: str) -> tuple[float, float]:
    _, dia_dec, _ = parse_thread_spec(thread_spec)
    d = float(dia_dec)
    if d not in COUNTERBORE_ISO4762:
        raise ValueError(f"Unsupported ISO 4762 counterbore size {thread_spec!r}")
    return COUNTERBORE_ISO4762[d]


def recommend_fastener_for_thread(
    thread_spec: str,
    *,
    clamped_thickness_mm: float = 10.0,
    engagement_factor: float = 1.5,
    include_washer: bool = True,
) -> tuple[FastenerSpec, FastenerSpec | None]:
    """Select standard ISO 4762 socket head cap screw + optional ISO 7089 washer."""
    _, dia_dec, pitch_dec = parse_thread_spec(thread_spec)
    d = float(dia_dec)
    if d not in SOCKET:
        raise ValueError(f"Unsupported metric socket screw size {thread_spec!r}")
    pitch = float(pitch_dec) if pitch_dec is not None else COARSE[d]
    washer_spec: FastenerSpec | None = None
    washer_t = 0.0
    if include_washer and d in WASHER:
        washer_spec = FastenerSpec(
            kind="washer",
            standard="ISO 7089 / GB/T 97.1",
            diameter_mm=d,
            pitch_mm=pitch,
        )
        washer_t = WASHER[d][2]
    req_len = clamped_thickness_mm + washer_t + engagement_factor * d
    chosen = next((ln for ln in STANDARD_SCREW_LENGTHS if ln >= req_len - 1e-6), STANDARD_SCREW_LENGTHS[-1])
    screw = FastenerSpec(
        kind="socket",
        standard="ISO 4762 / GB/T 70.1",
        diameter_mm=d,
        pitch_mm=pitch,
        length_mm=chosen,
    )
    return screw, washer_spec
