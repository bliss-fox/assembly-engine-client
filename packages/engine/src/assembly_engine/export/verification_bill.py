"""Structured L0-L4 Engineering Verification Bill (JSON Deliverable)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

from ..domain.scene_graph import AssemblyDocument


def _fresh_only(report: dict[str, Any] | None, current_revision: int) -> tuple[dict[str, Any] | None, bool]:
    """Return `(report, was_stale)` — rejects stale reports verified against an older document revision!"""
    if report is None:
        return None, False
    ver_rev = report.get("verified_at_revision")
    if ver_rev is not None and int(ver_rev) != int(current_revision):
        return None, True
    return report, False


def build_verification_bill(
    doc: AssemblyDocument,
    *,
    l2_solve: dict[str, Any] | None = None,
    l3_static: dict[str, Any] | None = None,
    l3_swept: dict[str, Any] | None = None,
    l4a_dynamics: dict[str, Any] | None = None,
    l4b_insertion: dict[str, Any] | None = None,
    l4b_monte_carlo: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a complete structured L0-L4 engineering verification ledger (strictly revision-checked)."""
    stale_checks: list[str] = []
    l2_solve, stale = _fresh_only(l2_solve, doc.revision)
    if stale:
        stale_checks.append("l2_kinematics")
    l3_static, stale = _fresh_only(l3_static, doc.revision)
    if stale:
        stale_checks.append("l3_static")
    l3_swept, stale = _fresh_only(l3_swept, doc.revision)
    if stale:
        stale_checks.append("l3_swept")
    l4a_dynamics, stale = _fresh_only(l4a_dynamics, doc.revision)
    if stale:
        stale_checks.append("l4a_dynamics")
    l4b_insertion, stale = _fresh_only(l4b_insertion, doc.revision)
    if stale:
        stale_checks.append("l4b_insertion")
    l4b_monte_carlo, stale = _fresh_only(l4b_monte_carlo, doc.revision)
    if stale:
        stale_checks.append("l4b_monte_carlo")
    broken_ports = [
        {"definition_id": d.definition_id, "port_uuid": p.port_uuid, "note": p.health_note}
        for d in doc.definitions.values()
        for p in d.ports
        if p.health == "broken"
    ]
    failed_modifiers = [
        {"definition_id": d.definition_id, "op_id": m.op_id, "label": m.label, "diagnostic": m.diagnostic}
        for d in doc.definitions.values()
        for m in d.modifiers
        if m.status.value == "failed"
    ]

    checks = {
        "l1_zero_tnp_ports_healthy": len(broken_ports) == 0 and len(failed_modifiers) == 0,
        "l2_kinematics_consistent": (
            bool(l2_solve.get("converged")) if l2_solve is not None else None
        ),
        "l3_static_interference_clear": (
            bool(l3_static.get("passed")) if l3_static is not None else None
        ),
        "l3_swept_envelope_clear": (
            bool(l3_swept.get("passed")) if l3_swept is not None else None
        ),
        "l4a_motor_envelope_pass": (
            bool(l4a_dynamics.get("motor_envelope", {}).get("passed"))
            if l4a_dynamics is not None
            else None
        ),
        "l4b_tight_fit_no_jamming": (
            bool(l4b_insertion.get("passed")) if l4b_insertion is not None else None
        ),
    }

    evaluated_bools = [v for v in checks.values() if v is not None]
    overall_passed = (all(evaluated_bools) if evaluated_bools else True) and len(stale_checks) == 0

    return {
        "schema_version": 1,
        "generated_at_unix": round(time.time(), 3),
        "document": {
            "document_id": doc.document_id,
            "name": doc.name,
            "revision": doc.revision,
            "definition_count": len(doc.definitions),
            "instance_count": len(doc.instances),
            "mate_count": len(doc.mates),
            "kinematic_joint_count": len(doc.kinematic_joints),
            "coupling_count": len(doc.couplings),
        },
        "summary": {
            "overall_passed": overall_passed,
            "checks": checks,
            "stale_checks": stale_checks,
            "broken_ports": broken_ports,
            "failed_modifiers": failed_modifiers,
        },
        "l0_l1_assets": [
            {
                "definition_id": d.definition_id,
                "name": d.name,
                "source_kind": d.source.kind,
                "source_sha256": d.source.sha256[:16],
                "volume_mm3": round(d.geometry_cache.volume_mm3, 3),
                "modifier_count": len(d.modifiers),
                "port_count": len(d.ports),
                "local_port_sdf_rois": list(d.geometry_cache.local_port_sdf_rois),
            }
            for d in doc.definitions.values()
        ],
        "l2_kinematics": l2_solve,
        "l3_static": l3_static,
        "l3_swept": l3_swept,
        "l4a_dynamics": (
            {k: v for k, v in l4a_dynamics.items() if k != "frames"}
            if l4a_dynamics is not None
            else None
        ),
        "l4b_insertion": l4b_insertion,
        "l4b_monte_carlo": l4b_monte_carlo,
    }


def export_verification_bill(
    bill: dict[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out.with_name(f".{out.stem}.tmp{out.suffix}")
    tmp_out.write_text(json.dumps(bill, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_out, out)
    return {
        "output_path": str(out),
        "format": "VerificationBillJSON",
        "overall_passed": bill["summary"]["overall_passed"],
        "file_size_bytes": out.stat().st_size,
    }
