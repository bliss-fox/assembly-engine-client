"""L2 Virtual-Constraint-Tolerant Kinematics (QR/SVD Reducer + SE(3) Mechanism Solver + Drag/Sweep)."""

from .constraint_graph import CompiledConstraintSystem, RigidClusterReport, compile_constraint_system
from .jacobian_reducer import (
    EquationMeta,
    JacobianReductionReport,
    OverConstraintConflict,
    VirtualConstraintRecord,
    analyze_jacobian_and_reduce,
)
from .kinematics_solver import (
    DragResult,
    MechanismSolveResult,
    SweepFrame,
    SweepResult,
    solve_drag_step,
    solve_mechanism,
    sweep_mechanism,
)

__all__ = [
    "CompiledConstraintSystem",
    "DragResult",
    "EquationMeta",
    "JacobianReductionReport",
    "MechanismSolveResult",
    "OverConstraintConflict",
    "RigidClusterReport",
    "SweepFrame",
    "SweepResult",
    "VirtualConstraintRecord",
    "analyze_jacobian_and_reduce",
    "compile_constraint_system",
    "solve_drag_step",
    "solve_mechanism",
    "sweep_mechanism",
]
