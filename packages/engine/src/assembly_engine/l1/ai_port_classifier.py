"""L1 Engineering Semantic Port Classifier & Pairing Recommender.

STRICT REDLINE (Architecture Spec Section 3.2):
- NEVER invents, interpolates, or modifies numeric dimensions (diameters, pitches, coordinates).
- Consumes ONLY 100% deterministic OCCT-extracted features and produces engineering semantic labels,
  confidence scores, and compatible Port pairing recommendations.
- Built-in baseline uses deterministic mechanical topology heuristics (`rule_heuristic`) with an
  optional pluggable external semantic model callback (`semantic_hook`) for future ML classifiers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ..domain.ports import PortDatum, interfaces_compatible
from ..domain.scene_graph import AssemblyDocument
from ..kernel.occt_backend import ExtractedFeatures


@dataclass(frozen=True)
class SnapRecommendation:
    parent_instance_id: str
    parent_port_uuid: str
    child_instance_id: str
    child_port_uuid: str
    score: float
    mate_kind: str
    rationale: str
    needs_counterpart_holes: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_instance_id": self.parent_instance_id,
            "parent_port_uuid": self.parent_port_uuid,
            "child_instance_id": self.child_instance_id,
            "child_port_uuid": self.child_port_uuid,
            "score": round(self.score, 3),
            "mate_kind": self.mate_kind,
            "rationale": self.rationale,
            "needs_counterpart_holes": self.needs_counterpart_holes,
        }


class PortClassifier:
    """Deterministic rule-heuristic baseline + pluggable ML semantic hook over OCCT feature tables."""

    def __init__(
        self,
        semantic_hook: Callable[[ExtractedFeatures, list[PortDatum], str], list[PortDatum]] | None = None,
    ) -> None:
        self._semantic_hook = semantic_hook

    def refine_ports(
        self,
        features: ExtractedFeatures,
        *,
        part_name: str,
    ) -> list[PortDatum]:
        """Annotate deterministic OCCT candidate ports with engineering semantic names & roles."""
        ports = list(features.candidate_ports)
        has_pilot = any(p.interface_type == "pilot-register" for p in ports)
        has_shaft = any(p.interface_type == "shaft-axis" for p in ports)
        has_bolted = any(p.interface_type == "bolted-plane" for p in ports)
        has_bore = any(p.interface_type == "bearing-bore" for p in ports)

        refined: list[PortDatum] = []
        for port in ports:
            p = PortDatum.from_dict(port.to_dict())
            if p.interface_type == "bolted-plane" and has_pilot and has_shaft:
                p.name = f"{part_name} Motor Mounting Flange ({p.pattern['count']}x {p.pattern['thread']})"  # type: ignore[index]
                p.semantic_source = "rule_heuristic"
                p.confidence = 0.96
            elif p.interface_type == "pilot-register" and has_bolted:
                diam = p.size.get("diameter")
                p.name = f"{part_name} Spigot Pilot Ø{diam}mm"
                p.semantic_source = "rule_heuristic"
                p.confidence = 0.95
            elif p.interface_type == "shaft-axis" and has_pilot:
                diam = p.size.get("diameter")
                p.name = f"{part_name} Output Drive Shaft Ø{diam}mm"
                p.semantic_source = "rule_heuristic"
                p.confidence = 0.95
            elif p.interface_type == "bearing-bore":
                diam = p.size.get("diameter")
                p.name = f"{part_name} Precision Bearing Bore Ø{diam}mm"
                p.semantic_source = "rule_heuristic"
                p.confidence = 0.94
            elif p.interface_type == "bolted-plane" and has_bore:
                p.name = f"{part_name} Pillow-Block Base ({p.pattern['count']}x {p.pattern['thread']})"  # type: ignore[index]
                p.semantic_source = "rule_heuristic"
                p.confidence = 0.93
            refined.append(p)
        if self._semantic_hook is not None:
            return self._semantic_hook(features, refined, part_name)
        return refined

    def recommend_mates(
        self,
        doc: AssemblyDocument,
        *,
        child_instance_id: str | None = None,
        limit: int = 12,
    ) -> list[SnapRecommendation]:
        """Rank compatible mechanical mating pairs across placed instances."""
        recs: list[SnapRecommendation] = []
        instances = list(doc.instances.values())
        for child in instances:
            if child_instance_id is not None and child.instance_id != child_instance_id:
                continue
            if child.owner_modifier_id is not None:
                continue
            c_def = doc.definitions.get(child.definition_id)
            if not c_def:
                continue
            for parent in instances:
                if parent.instance_id == child.instance_id or parent.owner_modifier_id is not None:
                    continue
                p_def = doc.definitions.get(parent.definition_id)
                if not p_def:
                    continue
                for cp in c_def.ports:
                    if cp.health == "broken":
                        continue
                    for pp in p_def.ports:
                        if pp.health == "broken":
                            continue
                        ok, _, _ = interfaces_compatible(pp, cp)
                        if not ok:
                            continue
                        score, mate_kind, rationale, needs_holes = self._score_pair(pp, cp, parent.fixed)
                        recs.append(
                            SnapRecommendation(
                                parent_instance_id=parent.instance_id,
                                parent_port_uuid=pp.port_uuid,
                                child_instance_id=child.instance_id,
                                child_port_uuid=cp.port_uuid,
                                score=score,
                                mate_kind=mate_kind,
                                rationale=rationale,
                                needs_counterpart_holes=needs_holes,
                            )
                        )
        recs.sort(key=lambda r: (-r.score, r.parent_instance_id, r.child_instance_id))
        return recs[:limit]

    @staticmethod
    def _score_pair(
        pp: PortDatum, cp: PortDatum, parent_is_fixed: bool
    ) -> tuple[float, str, str, bool]:
        pt, ct = pp.interface_type, cp.interface_type
        bonus = 0.08 if parent_is_fixed else 0.0
        if pt == "bolted-plane" and ct == "bolted-plane":
            return 0.95 + bonus, "coincident", "Exact Decimal bolt pattern & thread match", False
        if {pt, ct} == {"shaft-axis", "bearing-bore"}:
            return 0.94 + bonus, "coaxial", f"Exact nominal diameter journal fit Ø{pp.size.get('diameter')}mm", False
        if pt == "pilot-register" and ct == "pilot-register":
            return 0.92 + bonus, "coaxial", f"Precision spigot register Ø{pp.size.get('diameter')}mm", False
        if pt == "clamp-plane" and ct == "bolted-plane":
            return (
                0.88 + bonus,
                "coincident",
                "Bolted flange onto blank plate — ready for 1-click HolePatternOp projection",
                True,
            )
        if pt == "bolted-plane" and ct == "clamp-plane":
            return (
                0.80 + bonus,
                "coincident",
                "Blank plate onto bolted flange — ready for counter-part hole projection",
                True,
            )
        if pt == "shaft-axis" and ct == "shaft-axis":
            return 0.85 + bonus, "coaxial", f"Coaxial shaft coupling Ø{pp.size.get('diameter')}mm", False
        return 0.72 + bonus, pp.allowed_mates[0], f"Compatible {pt} <-> {ct} interface", False
