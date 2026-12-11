"""L4-A Whole-Machine Multibody Dynamics, ChLinkBushing Indeterminate Reactions & Motor τ(t)-ω(t) Envelope."""

from .bushing_solver import (
    BushingFrameResult,
    BushingSupportInput,
    SupportReaction,
    solve_bushing_equilibrium,
)
from .dynamics_engine import (
    DynamicsFrame,
    DynamicsSimulationConfig,
    L4ADynamicsResult,
    run_l4a_dynamics,
)
from .motor_envelope import (
    MOTOR_PRESETS,
    MotorCurveNode,
    MotorCurveSpec,
    MotorEnvelopeReport,
    OperatingPointStatus,
    evaluate_motor_envelope,
    get_motor_preset,
)

__all__ = [
    "MOTOR_PRESETS",
    "BushingFrameResult",
    "BushingSupportInput",
    "DynamicsFrame",
    "DynamicsSimulationConfig",
    "L4ADynamicsResult",
    "MotorCurveNode",
    "MotorCurveSpec",
    "MotorEnvelopeReport",
    "OperatingPointStatus",
    "SupportReaction",
    "evaluate_motor_envelope",
    "get_motor_preset",
    "run_l4a_dynamics",
    "solve_bushing_equilibrium",
]
