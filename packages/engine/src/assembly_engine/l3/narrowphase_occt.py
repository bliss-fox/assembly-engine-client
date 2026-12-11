"""L3 Stage 2: Exact OCCT 7.9 B-Rep Narrowphase (Extrema/Common Volume mm³) + Thread & Press-Fit Engineering Whitelist.

Purifies exact annular nominal-thread certification from `nominal_thread_geometry.py`:
- Legitimate nominal metric thread engagement (screw major OD vs host tap-drill ID strictly inside
  the theoretical annular thread zone) is certified as `whitelisted_thread`.
- Screw head intrusion, bottoming-out, or any overlap outside the annular envelope STILL FAILS!
- Declared H7/p6 press-fit pairs within allowance are certified as `whitelisted_press_fit`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Quaternion, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.TopoDS import TopoDS_Shape

from ..domain.fasteners import COARSE, tap_drill_diameter_mm
from ..domain.kinematics import InterferenceWhitelistEntry
from ..domain.math3d import Transform3D
from ..domain.modifiers import HolePatternOp
from ..domain.scene_graph import AssemblyDocument


@dataclass
class NarrowphasePairResult:
    instance_a_id: str
    instance_b_id: str
    status: str  # "clear" | "touching" | "interference" | "whitelisted_thread" | "whitelisted_press_fit"
    min_distance_mm: float
    interference_volume_mm3: float
    outside_whitelist_volume_mm3: float = 0.0
    witness_point_a_mm: tuple[float, float, float] | None = None
    witness_point_b_mm: tuple[float, float, float] | None = None
    whitelist_reason: str = ""
    frame_index: int | None = None
    fraction: float | None = None

    @property
    def is_failure(self) -> bool:
        return self.status == "interference"

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_a_id": self.instance_a_id,
            "instance_b_id": self.instance_b_id,
            "status": self.status,
            "is_failure": self.is_failure,
            "min_distance_mm": round(self.min_distance_mm, 5),
            "interference_volume_mm3": round(self.interference_volume_mm3, 4),
            "outside_whitelist_volume_mm3": round(self.outside_whitelist_volume_mm3, 4),
            "witness_point_a_mm": [round(v, 3) for v in self.witness_point_a_mm] if self.witness_point_a_mm else None,
            "witness_point_b_mm": [round(v, 3) for v in self.witness_point_b_mm] if self.witness_point_b_mm else None,
            "whitelist_reason": self.whitelist_reason,
            "frame_index": self.frame_index,
            "fraction": round(self.fraction, 4) if self.fraction is not None else None,
        }


def _transform_shape(shape: TopoDS_Shape, tf: Transform3D) -> TopoDS_Shape:
    if tf == Transform3D():
        return shape
    trsf = gp_Trsf()
    qx, qy, qz, qw = tf.quaternion_xyzw
    tx, ty, tz = tf.translation_mm
    trsf.SetTransformation(gp_Quaternion(qx, qy, qz, qw), gp_Vec(tx, ty, tz))
    return BRepBuilderAPI_Transform(shape, trsf, True).Shape()


def _shape_volume_mm3(shape: TopoDS_Shape) -> float:
    if shape.IsNull():
        return 0.0
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    val = float(props.Mass())
    return abs(val) if math.isfinite(val) else 0.0


def _shape_center(shape: TopoDS_Shape) -> tuple[float, float, float] | None:
    if shape.IsNull():
        return None
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    if box.IsVoid():
        return None
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return (0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax))


def _certify_nominal_thread_overlap(
    doc: AssemblyDocument,
    inst_a_id: str,
    inst_b_id: str,
    poses: dict[str, Transform3D],
    overlap_shape: TopoDS_Shape,
    overlap_volume_mm3: float,
    *,
    outside_limit_mm3: float = 0.5,
) -> tuple[bool, float, str]:
    """Certify whether B-Rep overlap lies strictly inside a nominal metric thread engagement annulus.

    Returns `(is_certified, outside_annulus_volume_mm3, detail_reason)`.
    """
    ia = doc.instances[inst_a_id]
    ib = doc.instances[inst_b_id]
    da = doc.definitions[ia.definition_id]
    db = doc.definitions[ib.definition_id]

    screw_inst = screw_def = host_inst = host_def = None
    if da.source.kind == "standard_fastener" and da.source.generator_params.get("kind") in ("socket", "button"):
        screw_inst, screw_def, host_inst, host_def = ia, da, ib, db
    elif db.source.kind == "standard_fastener" and db.source.generator_params.get("kind") in ("socket", "button"):
        screw_inst, screw_def, host_inst, host_def = ib, db, ia, da

    if screw_inst is None or screw_def is None or host_inst is None or host_def is None:
        return False, overlap_volume_mm3, ""

    # Verify host actually has a matching tapped hole modifier OR explicit nominal_thread whitelist entry
    d_nom = float(screw_def.source.generator_params.get("diameter_mm", 0.0))
    length_mm = float(screw_def.source.generator_params.get("length_mm", 0.0))
    if d_nom <= 0.0 or length_mm <= 0.0:
        return False, overlap_volume_mm3, ""

    thread_str = f"M{d_nom:g}"
    drill_d: float | None = None

    # Check if host has a matching tapped HolePatternOp (either owner_modifier_id or matching thread_spec)
    for mod in host_def.modifiers:
        if isinstance(mod, HolePatternOp) and mod.enabled and mod.hole_kind == "tapped":
            if mod.op_id == screw_inst.owner_modifier_id or (
                mod.thread_spec and mod.thread_spec.upper() == thread_str.upper()
            ):
                drill_d = float(mod.diameter_mm)
                break

    # Also check explicit InterferenceWhitelistEntry(kind="nominal_thread")
    if drill_d is None:
        for entry in doc.interference_whitelist:
            if entry.kind == "nominal_thread" and entry.matches_pair(inst_a_id, inst_b_id):
                drill_d = tap_drill_diameter_mm(entry.thread_spec or thread_str)
                break

    if drill_d is None:
        return False, overlap_volume_mm3, ""

    # Construct exact theoretical annular thread engagement envelope around screw shank (-Z in screw local frame)
    screw_tf = poses.get(screw_inst.instance_id, screw_inst.transform)
    origin_w = np.asarray(screw_tf.translation_mm, dtype=np.float64)
    rot_w = screw_tf.rotation_matrix()
    shank_dir_w = -rot_w[:, 2]  # Convention in make_fastener_shape: bearing face at Z=0, shank extends along -Z

    outer_r = 0.5 * d_nom + 0.03
    inner_r = max(0.5 * drill_d - 0.03, 0.1)
    # Envelope covers the threaded shank zone strictly below the bearing plane Z=0 (head in +Z is NOT exempted!)
    ax = gp_Ax2(gp_Pnt(*origin_w.tolist()), gp_Dir(*shank_dir_w.tolist()))
    outer_cyl = BRepPrimAPI_MakeCylinder(ax, outer_r, length_mm + 0.05).Shape()
    inner_cyl = BRepPrimAPI_MakeCylinder(ax, inner_r, length_mm + 0.05).Shape()
    annulus = BRepAlgoAPI_Cut(outer_cyl, inner_cyl)
    annulus.Build()
    if not annulus.IsDone():
        return False, overlap_volume_mm3, ""

    residual_cut = BRepAlgoAPI_Cut(overlap_shape, annulus.Shape())
    residual_cut.Build()
    if not residual_cut.IsDone():
        return False, overlap_volume_mm3, ""
    outside_vol = _shape_volume_mm3(residual_cut.Shape())

    if outside_vol <= outside_limit_mm3:
        pitch = COARSE.get(d_nom, 1.0)
        return (
            True,
            outside_vol,
            f"Certified ISO {thread_str}x{pitch:g} nominal thread annulus (overlap {overlap_volume_mm3:.2f} mm³, outside {outside_vol:.4f} mm³)",
        )
    return (
        False,
        outside_vol,
        f"Thread whitelist REJECTED: {outside_vol:.2f} mm³ overlap lies outside {thread_str} annular zone (head/bottom collision!)",
    )


def _check_press_fit_whitelist(
    doc: AssemblyDocument,
    inst_a_id: str,
    inst_b_id: str,
    overlap_volume_mm3: float,
) -> tuple[bool, str]:
    for entry in doc.interference_whitelist:
        if entry.kind == "press_fit" and entry.matches_pair(inst_a_id, inst_b_id):
            if overlap_volume_mm3 <= entry.max_volume_mm3:
                return (
                    True,
                    f"Certified design press-fit ({entry.fit_grade or 'interference fit'}): "
                    f"{overlap_volume_mm3:.3f} mm³ <= {entry.max_volume_mm3:.1f} mm³ budget",
                )
            return (
                False,
                f"Press-fit allowance EXCEEDED ({overlap_volume_mm3:.2f} mm³ > {entry.max_volume_mm3:.1f} mm³)",
            )
    return False, ""


def evaluate_narrowphase_pair(
    doc: AssemblyDocument,
    evaluated_shapes: dict[str, TopoDS_Shape],
    poses: dict[str, Transform3D],
    inst_a_id: str,
    inst_b_id: str,
    *,
    volume_tol_mm3: float = 0.05,
    touch_tol_mm: float = 1e-3,
    frame_index: int | None = None,
    fraction: float | None = None,
) -> NarrowphasePairResult:
    """Run exact OCCT BRepExtrema + BRepAlgoAPI_Common + Engineering Whitelist certification on one pair."""
    ia = doc.instances[inst_a_id]
    ib = doc.instances[inst_b_id]
    sa = evaluated_shapes.get(ia.definition_id)
    sb = evaluated_shapes.get(ib.definition_id)
    if sa is None or sb is None:
        return NarrowphasePairResult(
            instance_a_id=inst_a_id,
            instance_b_id=inst_b_id,
            status="clear",
            min_distance_mm=float("inf"),
            interference_volume_mm3=0.0,
            frame_index=frame_index,
            fraction=fraction,
        )

    wa = _transform_shape(sa, poses.get(inst_a_id, ia.transform))
    wb = _transform_shape(sb, poses.get(inst_b_id, ib.transform))

    ext = BRepExtrema_DistShapeShape(wa, wb)
    ext.Perform()
    min_dist = float(ext.Value()) if ext.IsDone() and ext.NbSolution() > 0 else 0.0
    pt_a = pt_b = None
    if ext.IsDone() and ext.NbSolution() > 0:
        p1 = ext.PointOnShape1(1)
        p2 = ext.PointOnShape2(1)
        pt_a = (float(p1.X()), float(p1.Y()), float(p1.Z()))
        pt_b = (float(p2.X()), float(p2.Y()), float(p2.Z()))

    if min_dist > touch_tol_mm:
        return NarrowphasePairResult(
            instance_a_id=inst_a_id,
            instance_b_id=inst_b_id,
            status="clear",
            min_distance_mm=min_dist,
            interference_volume_mm3=0.0,
            witness_point_a_mm=pt_a,
            witness_point_b_mm=pt_b,
            frame_index=frame_index,
            fraction=fraction,
        )

    # Distance <= touch_tol: compute exact volumetric overlap using OCCT BRepAlgoAPI_Common
    common = BRepAlgoAPI_Common(wa, wb)
    common.Build()
    vol = _shape_volume_mm3(common.Shape()) if common.IsDone() else 0.0
    if vol <= volume_tol_mm3:
        return NarrowphasePairResult(
            instance_a_id=inst_a_id,
            instance_b_id=inst_b_id,
            status="touching",
            min_distance_mm=min_dist,
            interference_volume_mm3=vol,
            witness_point_a_mm=pt_a,
            witness_point_b_mm=pt_b,
            frame_index=frame_index,
            fraction=fraction,
        )

    center = _shape_center(common.Shape()) or pt_a

    # Engineering Whitelist #1: Exact nominal metric thread engagement annulus
    th_ok, outside_vol, th_reason = _certify_nominal_thread_overlap(
        doc, inst_a_id, inst_b_id, poses, common.Shape(), vol
    )
    if th_ok:
        return NarrowphasePairResult(
            instance_a_id=inst_a_id,
            instance_b_id=inst_b_id,
            status="whitelisted_thread",
            min_distance_mm=0.0,
            interference_volume_mm3=vol,
            outside_whitelist_volume_mm3=outside_vol,
            witness_point_a_mm=center,
            witness_point_b_mm=center,
            whitelist_reason=th_reason,
            frame_index=frame_index,
            fraction=fraction,
        )

    # Engineering Whitelist #2: Declared design press-fit / interference fit
    pf_ok, pf_reason = _check_press_fit_whitelist(doc, inst_a_id, inst_b_id, vol)
    if pf_ok:
        return NarrowphasePairResult(
            instance_a_id=inst_a_id,
            instance_b_id=inst_b_id,
            status="whitelisted_press_fit",
            min_distance_mm=0.0,
            interference_volume_mm3=vol,
            outside_whitelist_volume_mm3=0.0,
            witness_point_a_mm=center,
            witness_point_b_mm=center,
            whitelist_reason=pf_reason,
            frame_index=frame_index,
            fraction=fraction,
        )

    reason = th_reason or pf_reason or f"Solid B-Rep interference of {vol:.3f} mm³"
    return NarrowphasePairResult(
        instance_a_id=inst_a_id,
        instance_b_id=inst_b_id,
        status="interference",
        min_distance_mm=0.0,
        interference_volume_mm3=vol,
        outside_whitelist_volume_mm3=outside_vol if th_reason else vol,
        witness_point_a_mm=center,
        witness_point_b_mm=center,
        whitelist_reason=reason,
        frame_index=frame_index,
        fraction=fraction,
    )
