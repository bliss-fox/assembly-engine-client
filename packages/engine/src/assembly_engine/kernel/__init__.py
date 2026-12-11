"""Native geometry kernel bridge (C++20 asm_kernel.pyd / OCCT 7.9 OCP backend)."""

from .occt_backend import (
    BRepKernel,
    ExtractedFeatures,
    VisualPickingMesh,
    get_kernel,
)

__all__ = [
    "BRepKernel",
    "ExtractedFeatures",
    "VisualPickingMesh",
    "get_kernel",
]
