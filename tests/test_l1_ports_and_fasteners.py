"""M1 Tests: L1 Strongly-Typed Ports, Decimal Exactness, K_6x6 Stiffness, Fasteners & Measured Hole Registration."""

from __future__ import annotations

from decimal import Decimal
import math

import pytest

from assembly_engine.domain.fasteners import (
    clearance_hole_diameter_mm,
    counterbore_spec_mm,
    iso_metric_thread_from_bore,
    recommend_fastener_for_thread,
    tap_drill_diameter_mm,
)
from assembly_engine.domain.hole_patterns import register_points
from assembly_engine.domain.ports import (
    INTERFACE_TYPES,
    PortDatum,
    StiffnessMatrix6x6,
    expand_pattern_positions_mm,
    interfaces_compatible,
    parse_decimal_exact,
    parse_thread_spec,
)


def test_decimal_exactness_and_thread_parsing() -> None:
    assert parse_decimal_exact("0.3000", "d") == Decimal("0.3")
    assert parse_decimal_exact(12.5, "d", positive=True) == Decimal("12.5")
    with pytest.raises(ValueError):
        parse_decimal_exact(-1, "d", positive=True)

    canon, d, p = parse_thread_spec(" m12 × 1.5 ")
    assert canon == "M12X1.5"
    assert d == Decimal("12")
    assert p == Decimal("1.5")


def test_12_canonical_interface_types_and_k6x6_defaults() -> None:
    assert len(INTERFACE_TYPES) == 12
    port = PortDatum.create(
        name="Motor Flange",
        interface_type="bolted-plane",
        origin_mm=(0.0, 0.0, 0.0),
        x_axis=(1.0, 0.0, 0.0),
        z_axis=(0.0, 0.0, 1.0),
        pattern={"kind": "rect", "count": 4, "thread": "M6", "pitch_x_mm": 64, "pitch_y_mm": 64},
    )
    assert port.port_uuid.startswith("port-")
    assert port.stiffness is not None
    assert len(port.stiffness.k_matrix) == 6
    assert port.stiffness.diagonal_k()[2] > 0.0

    # Custom K_6x6 round-trip
    custom_k = StiffnessMatrix6x6.from_diagonal((1e5, 2e5, 3e5, 4e7, 5e7, 6e7))
    rt = StiffnessMatrix6x6.from_dict(custom_k.to_dict())
    assert rt is not None
    assert rt.diagonal_k() == [1e5, 2e5, 3e5, 4e7, 5e7, 6e7]


def test_port_compatibility_matrix_and_decimal_mismatch() -> None:
    flange_m6 = PortDatum.create(
        name="Flange M6",
        interface_type="bolted-plane",
        origin_mm=(0, 0, 0),
        x_axis=(1, 0, 0),
        z_axis=(0, 0, 1),
        pattern={"kind": "rect", "count": 4, "thread": "M6", "pitch_x_mm": 64, "pitch_y_mm": 64},
    )
    flange_m8 = PortDatum.create(
        name="Flange M8",
        interface_type="bolted-plane",
        origin_mm=(0, 0, 0),
        x_axis=(1, 0, 0),
        z_axis=(0, 0, 1),
        pattern={"kind": "rect", "count": 4, "thread": "M8", "pitch_x_mm": 64, "pitch_y_mm": 64},
    )
    blank_plate = PortDatum.create(
        name="Blank Top",
        interface_type="clamp-plane",
        origin_mm=(0, 0, 16),
        x_axis=(1, 0, 0),
        z_axis=(0, 0, 1),
    )
    shaft_14 = PortDatum.create(
        name="Shaft 14",
        interface_type="shaft-axis",
        origin_mm=(0, 0, 0),
        x_axis=(1, 0, 0),
        z_axis=(0, 0, 1),
        size={"diameter": {"nominal": 14, "tolerance": "h6"}},
    )
    bore_14 = PortDatum.create(
        name="Bore 14",
        interface_type="bearing-bore",
        origin_mm=(0, 0, 0),
        x_axis=(1, 0, 0),
        z_axis=(0, 0, 1),
        size={"diameter": {"nominal": 14, "tolerance": "H7"}},
    )

    assert interfaces_compatible(flange_m6, flange_m6)[0] is True
    assert interfaces_compatible(blank_plate, flange_m6)[0] is True
    assert interfaces_compatible(flange_m6, flange_m8)[0] is False
    assert interfaces_compatible(shaft_14, bore_14)[0] is True
    assert interfaces_compatible(shaft_14, blank_plate)[0] is False


def test_bolt_pattern_expansion_and_fastener_tables() -> None:
    pts = expand_pattern_positions_mm(
        {"kind": "rect", "count": 4, "thread": "M6", "pitch_x_mm": 64, "pitch_y_mm": 64}
    )
    assert pts == [[-32.0, -32.0], [-32.0, 32.0], [32.0, -32.0], [32.0, 32.0]]

    # ISO metric bore recognition (M6 tap drill 5.0mm & ISO 273 clearance 6.6mm)
    tap_m6 = iso_metric_thread_from_bore(5.0)
    assert tap_m6 is not None and tap_m6["thread_size"] == "M6" and tap_m6["hole_role"] == "tapped"
    clr_m6 = iso_metric_thread_from_bore(6.6)
    assert clr_m6 is not None and clr_m6["thread_size"] == "M6" and clr_m6["hole_role"] == "clearance"

    assert tap_drill_diameter_mm("M6") == 5.0
    assert clearance_hole_diameter_mm("M6") == 6.6
    assert counterbore_spec_mm("M6") == (11.0, 6.4)

    screw, washer = recommend_fastener_for_thread("M6", clamped_thickness_mm=10.0, include_washer=True)
    assert screw.diameter_mm == 6.0 and screw.length_mm is not None and screw.length_mm >= 20.0
    assert washer is not None and washer.diameter_mm == 6.0


def test_measured_hole_pattern_se3_registration() -> None:
    src = [[-32.0, -32.0, 0.0], [32.0, -32.0, 0.0], [32.0, 32.0, 0.0], [-32.0, 32.0, 0.0]]
    # Rotate 90 deg around Z and translate by (100, 50, 16)
    tgt = [[-y + 100.0, x + 50.0, 16.0] for x, y, _ in src]
    res = register_points(src, tgt, source_normal=[0, 0, 1], target_normal=[0, 0, 1])
    assert res["state"] == "ambiguous"  # 4-fold symmetry of square
    assert len(res["candidates"]) == 4
    assert all(c["max_error_mm"] < 1e-6 and math.isclose(c["rotation_determinant"], 1.0, abs_tol=1e-6) for c in res["candidates"])
