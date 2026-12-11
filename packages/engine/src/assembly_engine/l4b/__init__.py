"""L4-B Local Port ROI SDF + Tight-Fit Hydroelastic Contact Insertion (NVIDIA Warp GPU / CPU) + LAN Offload."""

from .contact_insertion import (
    OUTCOME_FORCE_EXCEEDED,
    OUTCOME_INSERTED_SMOOTH,
    OUTCOME_JAMMED,
    OUTCOME_MISSED_CHAMFER,
    TightFitInsertionConfig,
    resolve_compute_device,
    run_monte_carlo_yield,
    run_tight_fit_insertion,
)
from .remote_offload import (
    create_offload_worker_server,
    dispatch_remote_l4b,
    probe_remote_compute_node,
)
from .roi_sdf import LocalPortRoiSdf, eval_chamfered_bore_sdf_numpy, extract_port_roi_sdf

__all__ = [
    "OUTCOME_FORCE_EXCEEDED",
    "OUTCOME_INSERTED_SMOOTH",
    "OUTCOME_JAMMED",
    "OUTCOME_MISSED_CHAMFER",
    "LocalPortRoiSdf",
    "TightFitInsertionConfig",
    "create_offload_worker_server",
    "dispatch_remote_l4b",
    "eval_chamfered_bore_sdf_numpy",
    "extract_port_roi_sdf",
    "probe_remote_compute_node",
    "resolve_compute_device",
    "run_monte_carlo_yield",
    "run_tight_fit_insertion",
]
