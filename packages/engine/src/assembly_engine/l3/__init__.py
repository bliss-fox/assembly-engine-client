"""L3 Two-Stage Exact Interference & Axial Insertability Engine (FCL/Coal BVH + OCCT B-Rep + Engineering Whitelist)."""

from .broadphase_fcl import BroadphaseCandidate, CorridorStepHit, FCLBroadphaseEngine
from .narrowphase_occt import NarrowphasePairResult, evaluate_narrowphase_pair
from .verifier import (
    CorridorReport,
    L3VerificationEngine,
    StaticVerificationReport,
    SweptVerificationReport,
)

__all__ = [
    "BroadphaseCandidate",
    "CorridorReport",
    "CorridorStepHit",
    "FCLBroadphaseEngine",
    "L3VerificationEngine",
    "NarrowphasePairResult",
    "StaticVerificationReport",
    "SweptVerificationReport",
    "evaluate_narrowphase_pair",
]
