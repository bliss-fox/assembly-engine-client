"""OCCT 7.9 B-Rep Geometry Kernel (STEP AP214/AP242, Deterministic Features, 5 Modifiers, Zero-TNP, ID-Buffer Mesh).

Supports transparent delegation to compiled C++20 `asm_kernel.pyd` when present,
and runs natively on C++ OpenCASCADE Technology 7.9.3 (`OCP`) out-of-the-box.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import threading
from typing import Any, Iterator

import numpy as np

from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeShape,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
from OCP.BRepGProp import BRepGProp
from OCP.BRepLProp import BRepLProp_SLProps
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCP.GC import GC_MakeArcOfCircle
from OCP.GeomAbs import (
    GeomAbs_Circle,
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Ellipse,
    GeomAbs_Line,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Quaternion, gp_Trsf, gp_Vec
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.Interface import Interface_Static
from OCP.Message import Message
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Edge, TopoDS_Face, TopoDS_Shape
from OCP.TopTools import TopTools_IndexedMapOfShape

from ..domain.fasteners import (
    BUTTON,
    NUT,
    SOCKET,
    WASHER,
    FastenerSpec,
    iso_metric_thread_from_bore,
)
from ..domain.hole_patterns import cluster_sites
from ..domain.math3d import Transform3D, make_orthonormal_frame, unit_vec3
from ..domain.modifiers import (
    ChamferFilletOp,
    CutoutSlotOp,
    FaceOffsetOp,
    HolePatternOp,
    ModifierOp,
    StockBridgeOp,
)
from ..domain.ports import GeometricFingerprint, PortDatum
from ..domain.scene_graph import PortInheritanceRecord

try:
    import asm_kernel as _native_cpp_kernel  # type: ignore[import-not-found]
except Exception:
    _native_cpp_kernel = None

_OCCT_MESSENGER_LOCK = threading.Lock()


@contextmanager
def _silence_occt_messenger() -> Iterator[None]:
    """Suppress verbose OCCT C++ stdout transfer statistics so IPC stdout remains clean JSON."""
    with _OCCT_MESSENGER_LOCK:
        messenger = Message.DefaultMessenger_s()
        saved = [messenger.Printers().Value(i) for i in range(1, messenger.Printers().Length() + 1)]
        for printer in saved:
            messenger.RemovePrinter(printer)
        try:
            yield
        finally:
            for printer in saved:
                messenger.AddPrinter(printer)


@dataclass
class VisualPickingMesh:
    """Tessellated B-Rep mesh with exact brep_face_id & brep_edge_id encoded per vertex for GPU ID-Buffer."""

    positions: np.ndarray  # float32 (N, 3)
    normals: np.ndarray  # float32 (N, 3)
    indices: np.ndarray  # uint32 (M,)
    face_ids: np.ndarray  # uint32 (N,) — 1-based TopoDS_Face ID
    edge_positions: np.ndarray  # float32 (E, 3) — line-segment pairs
    edge_ids: np.ndarray  # uint32 (E,) — 1-based TopoDS_Edge ID

    @property
    def vertex_count(self) -> int:
        return int(self.positions.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.indices.shape[0] // 3)

    @property
    def edge_segment_count(self) -> int:
        return int(self.edge_positions.shape[0] // 2)


@dataclass
class ExtractedFeatures:
    """100% deterministic OCCT B-Rep feature extraction output (zero AI dimension guessing)."""

    volume_mm3: float
    center_of_mass_mm: tuple[float, float, float]
    bbox_min_mm: tuple[float, float, float]
    bbox_max_mm: tuple[float, float, float]
    face_count: int
    edge_count: int
    face_metadata: dict[int, dict[str, Any]] = field(default_factory=dict)
    edge_metadata: dict[int, dict[str, Any]] = field(default_factory=dict)
    hole_clusters: list[dict[str, Any]] = field(default_factory=list)
    candidate_ports: list[PortDatum] = field(default_factory=list)


def _gp_trsf_from_transform3d(tf: Transform3D) -> gp_Trsf:
    trsf = gp_Trsf()
    qx, qy, qz, qw = tf.quaternion_xyzw
    tx, ty, tz = tf.translation_mm
    trsf.SetTransformation(gp_Quaternion(qx, qy, qz, qw), gp_Vec(tx, ty, tz))
    return trsf


def _map_faces(shape: TopoDS_Shape) -> TopTools_IndexedMapOfShape:
    fmap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, fmap)
    return fmap


def _map_edges(shape: TopoDS_Shape) -> TopTools_IndexedMapOfShape:
    emap = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, emap)
    return emap


def _face_normal_and_info(face: TopoDS_Face, face_id: int) -> dict[str, Any]:
    surf = BRepAdaptor_Surface(face, True)
    stype = surf.GetType()
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    area = float(props.Mass())
    com = props.CentreOfMass()
    centroid = (float(com.X()), float(com.Y()), float(com.Z()))

    u1, u2 = surf.FirstUParameter(), surf.LastUParameter()
    v1, v2 = surf.FirstVParameter(), surf.LastVParameter()
    um = 0.5 * (u1 + u2) if math.isfinite(u1) and math.isfinite(u2) else 0.0
    vm = 0.5 * (v1 + v2) if math.isfinite(v1) and math.isfinite(v2) else 0.0

    reversed_face = face.Orientation() == TopAbs_REVERSED
    info: dict[str, Any] = {
        "face_id": face_id,
        "surface_kind": "other",
        "area_mm2": round(area, 4),
        "centroid_mm": [round(c, 4) for c in centroid],
        "normal_or_axis": [0.0, 0.0, 1.0],
        "radius_mm": None,
        "diameter_mm": None,
        "is_internal": None,
        "plane_offset_mm": None,
        "thread_guess": None,
        "axial_span_mm": None,
    }

    if stype == GeomAbs_Plane:
        pln = surf.Plane()
        d = pln.Axis().Direction()
        nx, ny, nz = float(d.X()), float(d.Y()), float(d.Z())
        if reversed_face:
            nx, ny, nz = -nx, -ny, -nz
        n_arr = unit_vec3((nx, ny, nz))
        offset = float(np.dot(n_arr, np.asarray(centroid, dtype=np.float64)))
        info.update(
            {
                "surface_kind": "plane",
                "normal_or_axis": [round(float(v), 6) for v in n_arr],
                "plane_offset_mm": round(offset, 4),
            }
        )
    elif stype == GeomAbs_Cylinder:
        cyl = surf.Cylinder()
        ax = cyl.Axis()
        loc = ax.Location()
        d = ax.Direction()
        axis_dir = unit_vec3((float(d.X()), float(d.Y()), float(d.Z())))
        # Determine internal (concave bore) vs external (convex shaft/boss)
        is_direct = bool(cyl.Position().Direct())
        is_internal = (reversed_face and is_direct) or ((not reversed_face) and (not is_direct))
        radius = float(cyl.Radius())
        diameter = round(2.0 * radius, 4)
        axial_span = abs(v2 - v1) if math.isfinite(v1) and math.isfinite(v2) else 0.0
        thread_info = iso_metric_thread_from_bore(diameter) if is_internal else None
        info.update(
            {
                "surface_kind": "cylinder",
                "normal_or_axis": [round(float(v), 6) for v in axis_dir],
                "axis_origin_mm": [round(float(loc.X()), 4), round(float(loc.Y()), 4), round(float(loc.Z()), 4)],
                "radius_mm": round(radius, 4),
                "diameter_mm": diameter,
                "is_internal": is_internal,
                "axial_span_mm": round(axial_span, 4),
                "u_span_rad": round(abs(u2 - u1), 4) if math.isfinite(u1) and math.isfinite(u2) else 0.0,
                "thread_guess": thread_info,
            }
        )
    elif stype == GeomAbs_Cone:
        cone = surf.Cone()
        d = cone.Axis().Direction()
        axis_dir = unit_vec3((float(d.X()), float(d.Y()), float(d.Z())))
        info.update(
            {
                "surface_kind": "cone",
                "normal_or_axis": [round(float(v), 6) for v in axis_dir],
                "radius_mm": round(float(cone.RefRadius()), 4),
                "semi_angle_deg": round(math.degrees(float(cone.SemiAngle())), 3),
            }
        )
    elif stype == GeomAbs_Torus:
        tor = surf.Torus()
        d = tor.Axis().Direction()
        axis_dir = unit_vec3((float(d.X()), float(d.Y()), float(d.Z())))
        info.update(
            {
                "surface_kind": "torus",
                "normal_or_axis": [round(float(v), 6) for v in axis_dir],
                "radius_mm": round(float(tor.MinorRadius()), 4),
            }
        )
    elif stype == GeomAbs_Sphere:
        sph = surf.Sphere()
        info.update(
            {
                "surface_kind": "sphere",
                "radius_mm": round(float(sph.Radius()), 4),
            }
        )
    else:
        slp = BRepLProp_SLProps(surf, um, vm, 1, 1e-6)
        if slp.IsNormalDefined():
            n = slp.Normal()
            nx, ny, nz = float(n.X()), float(n.Y()), float(n.Z())
            if reversed_face:
                nx, ny, nz = -nx, -ny, -nz
            info["normal_or_axis"] = [round(nx, 6), round(ny, 6), round(nz, 6)]
    return info


def _edge_info(edge: TopoDS_Edge, edge_id: int) -> dict[str, Any]:
    if BRep_Tool.Degenerated_s(edge):
        return {"edge_id": edge_id, "curve_kind": "degenerated", "length_mm": 0.0}
    crv = BRepAdaptor_Curve(edge)
    ctype = crv.GetType()
    f, l = crv.FirstParameter(), crv.LastParameter()
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(edge, props)
    length = float(props.Mass())
    p0 = crv.Value(f)
    p1 = crv.Value(l)
    pm = crv.Value(0.5 * (f + l))
    info: dict[str, Any] = {
        "edge_id": edge_id,
        "curve_kind": "other",
        "length_mm": round(length, 4),
        "start_mm": [round(float(p0.X()), 4), round(float(p0.Y()), 4), round(float(p0.Z()), 4)],
        "end_mm": [round(float(p1.X()), 4), round(float(p1.Y()), 4), round(float(p1.Z()), 4)],
        "midpoint_mm": [round(float(pm.X()), 4), round(float(pm.Y()), 4), round(float(pm.Z()), 4)],
        "radius_mm": None,
        "center_mm": None,
        "axis": None,
    }
    if ctype == GeomAbs_Line:
        info["curve_kind"] = "line"
    elif ctype == GeomAbs_Circle:
        circ = crv.Circle()
        c = circ.Location()
        d = circ.Axis().Direction()
        info.update(
            {
                "curve_kind": "circle",
                "radius_mm": round(float(circ.Radius()), 4),
                "diameter_mm": round(2.0 * float(circ.Radius()), 4),
                "center_mm": [round(float(c.X()), 4), round(float(c.Y()), 4), round(float(c.Z()), 4)],
                "axis": [round(float(d.X()), 6), round(float(d.Y()), 6), round(float(d.Z()), 6)],
            }
        )
    elif ctype == GeomAbs_Ellipse:
        info["curve_kind"] = "ellipse"
    return info


def _fingerprint_from_face_meta(meta: dict[str, Any]) -> GeometricFingerprint:
    n = meta["normal_or_axis"]
    c = meta["centroid_mm"]
    return GeometricFingerprint(
        surface_kind=str(meta["surface_kind"]),
        normal_or_axis=(float(n[0]), float(n[1]), float(n[2])),
        centroid_mm=(float(c[0]), float(c[1]), float(c[2])),
        radius_mm=float(meta["radius_mm"]) if meta.get("radius_mm") is not None else None,
        area_mm2=float(meta["area_mm2"]) if meta.get("area_mm2") is not None else None,
        plane_offset_mm=float(meta["plane_offset_mm"]) if meta.get("plane_offset_mm") is not None else None,
        is_internal=bool(meta["is_internal"]) if meta.get("is_internal") is not None else None,
    )


def _match_face_by_fingerprint(
    fp: GeometricFingerprint,
    face_metadata: dict[int, dict[str, Any]],
    *,
    allow_plane_shift_mm: float = 0.25,
) -> tuple[int | None, float]:
    """Match a topological face using geometric invariants (normal, plane offset / axis, radius, centroid)."""
    best_id: int | None = None
    best_score = float("inf")
    fn = unit_vec3(fp.normal_or_axis)
    fc = np.asarray(fp.centroid_mm, dtype=np.float64)

    for fid, meta in face_metadata.items():
        if meta["surface_kind"] != fp.surface_kind:
            continue
        mn = unit_vec3(meta["normal_or_axis"])
        dot = float(np.dot(fn, mn))
        if fp.surface_kind == "plane":
            if dot < 0.998:
                continue
            mc = np.asarray(meta["centroid_mm"], dtype=np.float64)
            plane_dist = abs(float(np.dot(mc - fc, fn)))
            if plane_dist > allow_plane_shift_mm:
                continue
            lateral_dist = float(np.linalg.norm((mc - fc) - np.dot(mc - fc, fn) * fn))
            score = plane_dist * 10.0 + lateral_dist * 0.05 + (1.0 - dot) * 100.0
        elif fp.surface_kind == "cylinder":
            if abs(dot) < 0.998:
                continue
            if fp.is_internal is not None and meta.get("is_internal") != fp.is_internal:
                continue
            if fp.radius_mm is not None and meta.get("radius_mm") is not None:
                r_err = abs(float(meta["radius_mm"]) - fp.radius_mm)
                if r_err > 0.15:
                    continue
            else:
                r_err = 0.0
            mc = np.asarray(meta["centroid_mm"], dtype=np.float64)
            radial_dist = float(np.linalg.norm(np.cross(mc - fc, fn)))
            if radial_dist > 0.5:
                continue
            score = radial_dist * 10.0 + r_err * 20.0 + (1.0 - abs(dot)) * 100.0
        else:
            mc = np.asarray(meta["centroid_mm"], dtype=np.float64)
            score = float(np.linalg.norm(mc - fc))
            if score > 2.0:
                continue
        if score < best_score:
            best_score = score
            best_id = fid
    return best_id, best_score


def _classify_hole_pattern_2d(
    points_2d: list[tuple[float, float]], thread_size: str
) -> dict[str, Any]:
    """Deterministically infer rect / circle / line / single / custom bolt pattern from measured 2D centers."""
    n = len(points_2d)
    if n == 1:
        return {"kind": "single", "count": 1, "thread": thread_size}
    arr = np.asarray(points_2d, dtype=np.float64)
    center = arr.mean(axis=0)
    rel = arr - center
    radii = np.linalg.norm(rel, axis=1)

    # Check rectangular 4-hole / 2-row pattern first
    xs = sorted(set(round(float(p[0]), 2) for p in rel))
    ys = sorted(set(round(float(p[1]), 2) for p in rel))
    if n == 4 and len(xs) == 2 and len(ys) == 2:
        px = round(xs[1] - xs[0], 3)
        py = round(ys[1] - ys[0], 3)
        if px > 1.0 and py > 1.0:
            return {
                "kind": "rect",
                "count": 4,
                "thread": thread_size,
                "pitch_x_mm": px,
                "pitch_y_mm": py,
            }
    if n == 2:
        dist = round(float(np.linalg.norm(arr[1] - arr[0])), 3)
        if dist > 1.0:
            return {"kind": "line", "count": 2, "thread": thread_size, "pitch_mm": dist}
    # Check bolt circle
    r_mean = float(radii.mean())
    if n >= 3 and r_mean > 1.0 and float(np.max(np.abs(radii - r_mean))) <= 0.12:
        return {
            "kind": "circle",
            "count": n,
            "thread": thread_size,
            "bolt_circle_diameter_mm": round(2.0 * r_mean, 3),
        }
    return {
        "kind": "custom",
        "count": n,
        "thread": thread_size,
        "positions_mm": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in rel],
    }


def _make_obround_slot_prism(
    origin: np.ndarray,
    x_dir: np.ndarray,
    y_dir: np.ndarray,
    z_dir: np.ndarray,
    width_mm: float,
    length_mm: float,
    depth_mm: float,
) -> TopoDS_Shape:
    """Create an exact B-Rep obround/stadium slot prism along z_dir."""
    r = 0.5 * width_mm
    if length_mm <= width_mm + 1e-4:
        ax = gp_Ax2(gp_Pnt(*origin.tolist()), gp_Dir(*z_dir.tolist()), gp_Dir(*x_dir.tolist()))
        return BRepPrimAPI_MakeCylinder(ax, r, depth_mm).Shape()

    half_straight = 0.5 * (length_mm - width_mm)
    c1 = origin - half_straight * x_dir
    c2 = origin + half_straight * x_dir

    p_top_l = gp_Pnt(*(c1 + r * y_dir).tolist())
    p_top_r = gp_Pnt(*(c2 + r * y_dir).tolist())
    p_mid_r = gp_Pnt(*(c2 + r * x_dir).tolist())
    p_bot_r = gp_Pnt(*(c2 - r * y_dir).tolist())
    p_bot_l = gp_Pnt(*(c1 - r * y_dir).tolist())
    p_mid_l = gp_Pnt(*(c1 - r * x_dir).tolist())

    e1 = BRepBuilderAPI_MakeEdge(p_top_l, p_top_r).Edge()
    arc_r = GC_MakeArcOfCircle(p_top_r, p_mid_r, p_bot_r).Value()
    e2 = BRepBuilderAPI_MakeEdge(arc_r).Edge()
    e3 = BRepBuilderAPI_MakeEdge(p_bot_r, p_bot_l).Edge()
    arc_l = GC_MakeArcOfCircle(p_bot_l, p_mid_l, p_top_l).Value()
    e4 = BRepBuilderAPI_MakeEdge(arc_l).Edge()

    wire = BRepBuilderAPI_MakeWire(e1, e2, e3, e4).Wire()
    face = BRepBuilderAPI_MakeFace(wire, True).Face()
    vec = gp_Vec(*(z_dir * depth_mm).tolist())
    return BRepPrimAPI_MakePrism(face, vec).Shape()


def _make_rect_prism(
    origin: np.ndarray,
    x_dir: np.ndarray,
    y_dir: np.ndarray,
    z_dir: np.ndarray,
    width_mm: float,
    length_mm: float,
    depth_mm: float,
) -> TopoDS_Shape:
    hx = 0.5 * length_mm
    hy = 0.5 * width_mm
    pts = [
        origin - hx * x_dir - hy * y_dir,
        origin + hx * x_dir - hy * y_dir,
        origin + hx * x_dir + hy * y_dir,
        origin - hx * x_dir + hy * y_dir,
    ]
    poly = BRepBuilderAPI_MakePolygon()
    for p in pts:
        poly.Add(gp_Pnt(*p.tolist()))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*(z_dir * depth_mm).tolist())).Shape()


class BRepKernel:
    """In-memory OCCT 7.9 B-Rep engine supporting STEP I/O, deterministic features, 5 modifiers, and picking meshes."""

    def __init__(self) -> None:
        caps = self.native_capabilities()
        # Only report C++ native OCCT backend when asm_kernel was actually compiled with OCCT support!
        self.backend_name = "asm_kernel_cpp" if caps["occt"] else "occt_7_9_ocp"

    @staticmethod
    def native_capabilities() -> dict[str, bool]:
        if _native_cpp_kernel is None:
            return {
                "loaded": False,
                "shm": False,
                "occt": False,
                "eigen": False,
                "coal": False,
                "chrono": False,
            }
        has_occt = bool(
            hasattr(_native_cpp_kernel, "BRepKernelNative")
            and _native_cpp_kernel.BRepKernelNative.has_occt_support()
        )
        has_eigen = bool(
            hasattr(_native_cpp_kernel, "has_eigen_support")
            and _native_cpp_kernel.has_eigen_support()
        )
        has_coal = bool(
            hasattr(_native_cpp_kernel, "CoalCheckerNative")
            and _native_cpp_kernel.CoalCheckerNative.has_coal_support()
        )
        has_chrono = bool(
            hasattr(_native_cpp_kernel, "ChronoDynamicsNative")
            and _native_cpp_kernel.ChronoDynamicsNative.has_chrono_support()
        )
        return {
            "loaded": True,
            "shm": hasattr(_native_cpp_kernel, "ShmWriter"),
            "occt": has_occt,
            "eigen": has_eigen,
            "coal": has_coal,
            "chrono": has_chrono,
        }

    # ------------------------------------------------------------------
    # STEP AP214 / AP242 Import & Export
    # ------------------------------------------------------------------
    def import_step(self, file_path: str | Path) -> tuple[TopoDS_Shape, str, int]:
        path = Path(file_path).resolve()
        if not path.exists():
            raise FileNotFoundError(f"STEP file not found: {path}")
        raw_bytes = path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        mtime_ns = path.stat().st_mtime_ns

        with _silence_occt_messenger():
            reader = STEPControl_Reader()
            status = reader.ReadFile(str(path))
            if status != IFSelect_RetDone:
                raise RuntimeError(f"OCCT STEPControl_Reader failed on {path} (status={status})")
            reader.TransferRoots()
            shape = reader.OneShape()
        if shape.IsNull():
            raise RuntimeError(f"Imported STEP file contains null B-Rep shape: {path}")
        return shape, sha256, mtime_ns

    def export_step_ap242(
        self,
        shapes_with_transforms: list[tuple[TopoDS_Shape, Transform3D]],
        output_path: str | Path,
    ) -> Path:
        out = Path(output_path).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        Interface_Static.SetCVal_s("write.step.schema", "AP242DIS")
        Interface_Static.SetCVal_s("write.step.unit", "MM")

        if len(shapes_with_transforms) == 1 and shapes_with_transforms[0][1] == Transform3D():
            export_shape = shapes_with_transforms[0][0]
        else:
            builder = BRep_Builder()
            compound = TopoDS_Compound()
            builder.MakeCompound(compound)
            for shape, tf in shapes_with_transforms:
                if tf == Transform3D():
                    builder.Add(compound, shape)
                else:
                    trsf = _gp_trsf_from_transform3d(tf)
                    moved = BRepBuilderAPI_Transform(shape, trsf, True).Shape()
                    builder.Add(compound, moved)
            export_shape = compound

        tmp_out = out.with_name(f".{out.stem}.tmp{out.suffix}")
        with _silence_occt_messenger():
            writer = STEPControl_Writer()
            writer.Transfer(export_shape, STEPControl_AsIs)
            status = writer.Write(str(tmp_out))
        if status != IFSelect_RetDone:
            if tmp_out.exists():
                tmp_out.unlink()
            raise RuntimeError(f"OCCT STEPControl_Writer AP242 failed writing {out} (status={status})")
        os.replace(tmp_out, out)
        return out

    # ------------------------------------------------------------------
    # Parametric Stock, Standard Fastener & Built-in Demo Part Builders
    # ------------------------------------------------------------------
    def make_plate_stock(self, width_mm: float, depth_mm: float, thickness_mm: float) -> TopoDS_Shape:
        return BRepPrimAPI_MakeBox(
            gp_Pnt(-0.5 * width_mm, -0.5 * depth_mm, 0.0),
            width_mm,
            depth_mm,
            thickness_mm,
        ).Shape()

    def make_bushing_stock(
        self, outer_diameter_mm: float, inner_diameter_mm: float, length_mm: float
    ) -> TopoDS_Shape:
        ax = gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0))
        outer = BRepPrimAPI_MakeCylinder(ax, 0.5 * outer_diameter_mm, length_mm).Shape()
        if inner_diameter_mm <= 0.1 or inner_diameter_mm >= outer_diameter_mm - 0.5:
            return outer
        inner = BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)),
            0.5 * inner_diameter_mm,
            length_mm + 2.0,
        ).Shape()
        cut = BRepAlgoAPI_Cut(outer, inner)
        cut.Build()
        return cut.Shape() if cut.IsDone() else outer

    def make_fastener_shape(self, spec: FastenerSpec) -> TopoDS_Shape:
        """Build exact B-Rep reference solid for ISO 4762 screw / ISO 7089 washer / ISO 4032 nut / ISO 2338 pin.

        Coordinate convention: bearing/seating face lies at Z=0, shank extends into -Z, head sits in +Z.
        """
        d = spec.diameter_mm
        if spec.kind in ("socket", "button"):
            table = SOCKET if spec.kind == "socket" else BUTTON
            hd, hh, af, s_depth = table[d]
            length = float(spec.length_mm or (3.0 * d))
            head = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 0.5 * hd, hh
            ).Shape()
            shank = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0.0, 0.0, -length), gp_Dir(0.0, 0.0, 1.0)), 0.5 * d, length + 0.2
            ).Shape()
            fused = BRepAlgoAPI_Fuse(head, shank)
            fused.Build()
            body = fused.Shape() if fused.IsDone() else head
            # Hex socket recess in top of head
            r_hex = af / math.sqrt(3.0)
            poly = BRepBuilderAPI_MakePolygon()
            for k in range(6):
                ang = k * math.pi / 3.0
                poly.Add(gp_Pnt(r_hex * math.cos(ang), r_hex * math.sin(ang), hh + 0.2))
            poly.Close()
            hex_face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
            hex_prism = BRepPrimAPI_MakePrism(hex_face, gp_Vec(0.0, 0.0, -(s_depth + 0.2))).Shape()
            cut = BRepAlgoAPI_Cut(body, hex_prism)
            cut.Build()
            return cut.Shape() if cut.IsDone() else body

        if spec.kind == "washer":
            bore, od, thk = WASHER[d]
            return self.make_bushing_stock(od, bore, thk)

        if spec.kind == "nut":
            af, h = NUT[d]
            r_hex = af / math.sqrt(3.0)
            poly = BRepBuilderAPI_MakePolygon()
            for k in range(6):
                ang = k * math.pi / 3.0
                poly.Add(gp_Pnt(r_hex * math.cos(ang), r_hex * math.sin(ang), 0.0))
            poly.Close()
            face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
            hex_body = BRepPrimAPI_MakePrism(face, gp_Vec(0.0, 0.0, h)).Shape()
            bore = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0.0, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 0.5 * (d - 0.8), h + 2.0
            ).Shape()
            cut = BRepAlgoAPI_Cut(hex_body, bore)
            cut.Build()
            return cut.Shape() if cut.IsDone() else hex_body

        # Dowel pin
        length = float(spec.length_mm or (2.5 * d))
        return BRepPrimAPI_MakeCylinder(
            gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 0.5 * d, length
        ).Shape()

    def make_demo_part(self, preset: str) -> TopoDS_Shape:
        """Build realistic mechanical B-Rep demo parts (pure OCCT solids, exportable to STEP)."""
        if preset == "baseplate":
            return self.make_plate_stock(200.0, 140.0, 16.0)

        if preset == "servo_motor":
            # 80x80mm servo motor: flange at Z=0 (10mm thick), body Z=[10..72], pilot boss Ø50 Z=[-3..0], shaft Ø14 Z=[-28..0]
            flange = BRepPrimAPI_MakeBox(gp_Pnt(-40.0, -40.0, 0.0), 80.0, 80.0, 10.0).Shape()
            body = BRepPrimAPI_MakeBox(gp_Pnt(-34.0, -34.0, 10.0), 68.0, 68.0, 62.0).Shape()
            pilot = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0.0, 0.0, -3.0), gp_Dir(0.0, 0.0, 1.0)), 25.0, 3.5
            ).Shape()
            shaft = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0.0, 0.0, -28.0), gp_Dir(0.0, 0.0, 1.0)), 7.0, 28.5
            ).Shape()
            s = flange
            for piece in (body, pilot, shaft):
                f = BRepAlgoAPI_Fuse(s, piece)
                f.Build()
                if f.IsDone():
                    s = f.Shape()
            # 4x M6 clearance holes (Ø6.6mm) on 64x64mm square flange pattern
            for sx in (-32.0, 32.0):
                for sy in (-32.0, 32.0):
                    hole = BRepPrimAPI_MakeCylinder(
                        gp_Ax2(gp_Pnt(sx, sy, -1.0), gp_Dir(0.0, 0.0, 1.0)), 3.3, 12.0
                    ).Shape()
                    c = BRepAlgoAPI_Cut(s, hole)
                    c.Build()
                    if c.IsDone():
                        s = c.Shape()
            return s

        if preset == "bearing_housing":
            # Pillow block housing: foot 96x40x12mm (Z=0..12), upright block 52x40x48mm (Z=12..60), Ø14mm bore along Y at Z=38
            foot = BRepPrimAPI_MakeBox(gp_Pnt(-48.0, -20.0, 0.0), 96.0, 40.0, 12.0).Shape()
            upright = BRepPrimAPI_MakeBox(gp_Pnt(-26.0, -20.0, 11.5), 52.0, 40.0, 48.5).Shape()
            f = BRepAlgoAPI_Fuse(foot, upright)
            f.Build()
            s = f.Shape() if f.IsDone() else foot
            # Ø14mm bearing bore along Y axis at (0, *, 38)
            bore = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0.0, -25.0, 38.0), gp_Dir(0.0, 1.0, 0.0)), 7.0, 50.0
            ).Shape()
            c = BRepAlgoAPI_Cut(s, bore)
            c.Build()
            if c.IsDone():
                s = c.Shape()
            # 2x M6 clearance mounting holes at X=±36, Y=0
            for sx in (-36.0, 36.0):
                h = BRepPrimAPI_MakeCylinder(
                    gp_Ax2(gp_Pnt(sx, 0.0, -1.0), gp_Dir(0.0, 0.0, 1.0)), 3.3, 14.0
                ).Shape()
                c2 = BRepAlgoAPI_Cut(s, h)
                c2.Build()
                if c2.IsDone():
                    s = c2.Shape()
            return s

        if preset == "drive_shaft":
            # Precision Ø14mm shaft (length 85mm) with Ø30x12mm coupling flange
            flange = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(0.0, 0.0, 1.0)), 15.0, 12.0
            ).Shape()
            shaft = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(0.0, 0.0, 11.5), gp_Dir(0.0, 0.0, 1.0)), 7.0, 73.5
            ).Shape()
            f = BRepAlgoAPI_Fuse(flange, shaft)
            f.Build()
            return f.Shape() if f.IsDone() else shaft

        if preset == "gantry_base":
            # M2 Dual-Rail Industrial Linear Actuator Bed: X[-20..220], Y[-85..85], Z[0..14]
            bed = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -85.0, 0.0), 240.0, 170.0, 14.0).Shape()
            rail_l = BRepPrimAPI_MakeBox(gp_Pnt(-10.0, -61.0, 13.5), 220.0, 12.0, 10.5).Shape()
            rail_r = BRepPrimAPI_MakeBox(gp_Pnt(-10.0, 49.0, 13.5), 220.0, 12.0, 10.5).Shape()
            end_front = BRepPrimAPI_MakeBox(gp_Pnt(-20.0, -72.0, 13.5), 10.0, 144.0, 32.5).Shape()
            end_rear = BRepPrimAPI_MakeBox(gp_Pnt(210.0, -72.0, 13.5), 10.0, 144.0, 32.5).Shape()
            s = bed
            for piece in (rail_l, rail_r, end_front, end_rear):
                f = BRepAlgoAPI_Fuse(s, piece)
                f.Build()
                if f.IsDone():
                    s = f.Shape()
            # Clearances bores for ballscrew shaft (Y=0, Z=26) & motor drive shaft (Y=-34, Z=26)
            for by in (0.0, -34.0):
                bore = BRepPrimAPI_MakeCylinder(
                    gp_Ax2(gp_Pnt(-24.0, by, 26.0), gp_Dir(1.0, 0.0, 0.0)), 8.2, 248.0
                ).Shape()
                c = BRepAlgoAPI_Cut(s, bore)
                c.Build()
                if c.IsDone():
                    s = c.Shape()
            return s

        if preset == "gantry_bridge":
            # Moving Gantry Saddle with 4 integral carriage blocks + ballscrew nut block (local X[-40..40])
            saddle = BRepPrimAPI_MakeBox(gp_Pnt(-40.0, -74.0, 36.0), 80.0, 148.0, 12.0).Shape()
            s = saddle
            # 4 carriage blocks riding cleanly above left/right rails (Z=24.3..36.5 -> 0.3mm nominal clearance)
            for cx in (-27.0, 27.0):
                for cy in (-55.0, 55.0):
                    shoe = BRepPrimAPI_MakeBox(
                        gp_Pnt(cx - 11.0, cy - 11.0, 24.3), 22.0, 22.0, 12.2
                    ).Shape()
                    f = BRepAlgoAPI_Fuse(s, shoe)
                    f.Build()
                    if f.IsDone():
                        s = f.Shape()
            # Center ballscrew nut housing
            nut_blk = BRepPrimAPI_MakeBox(gp_Pnt(-14.0, -14.0, 16.0), 28.0, 28.0, 20.5).Shape()
            f = BRepAlgoAPI_Fuse(s, nut_blk)
            f.Build()
            if f.IsDone():
                s = f.Shape()
            # Ø16.4mm clearance bore along X at Z=26 so Ø15.2mm ballscrew clears cleanly
            nut_bore = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(-18.0, 0.0, 26.0), gp_Dir(1.0, 0.0, 0.0)), 8.2, 36.0
            ).Shape()
            c = BRepAlgoAPI_Cut(s, nut_bore)
            c.Build()
            if c.IsDone():
                s = c.Shape()
            return s

        if preset == "gantry_ballscrew":
            # Ballscrew shaft Ø15.2mm along local X[-32..212] + Ø28mm toothed pulley at X[-36..-26] with phase keyway
            shaft = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(-28.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), 7.6, 240.0
            ).Shape()
            pulley = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(-38.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), 14.0, 11.0
            ).Shape()
            f = BRepAlgoAPI_Fuse(shaft, pulley)
            f.Build()
            s = f.Shape() if f.IsDone() else shaft
            # Phase index notch so pulley rotation is visually clear in 3D
            notch = BRepPrimAPI_MakeBox(gp_Pnt(-39.0, -2.5, 9.0), 13.0, 5.0, 7.0).Shape()
            c = BRepAlgoAPI_Cut(s, notch)
            c.Build()
            return c.Shape() if c.IsDone() else s

        if preset == "gantry_motor_pulley":
            # Drive pulley Ø16mm (2:1 belt ratio vs Ø28mm screw pulley) with visual phase index tab
            pulley = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(-12.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), 9.5, 12.0
            ).Shape()
            stub = BRepPrimAPI_MakeCylinder(
                gp_Ax2(gp_Pnt(-24.0, 0.0, 0.0), gp_Dir(1.0, 0.0, 0.0)), 5.0, 14.0
            ).Shape()
            f = BRepAlgoAPI_Fuse(pulley, stub)
            f.Build()
            s = f.Shape() if f.IsDone() else pulley
            notch = BRepPrimAPI_MakeBox(gp_Pnt(-13.0, -2.0, 6.0), 14.0, 4.0, 5.0).Shape()
            c = BRepAlgoAPI_Cut(s, notch)
            c.Build()
            return c.Shape() if c.IsDone() else s

        if preset == "gantry_obstacle":
            # Toggleable L3 interference test obstacle bracket sitting off-center (clears ballscrew at Y=0, hits gantry saddle!)
            return BRepPrimAPI_MakeBox(gp_Pnt(-7.0, -14.0, 0.0), 14.0, 28.0, 44.0).Shape()

        raise ValueError(f"Unknown demo part preset: {preset!r}")

    def compute_inertia_properties(
        self, shape: TopoDS_Shape, *, density_kg_m3: float = 2700.0
    ) -> dict[str, Any]:
        """Extract exact OCCT 7.9 mass (kg), COM (mm), and 3x3 inertia tensor about COM (kg*m^2)."""
        vol_props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, vol_props)
        vol_mm3 = max(0.0, float(vol_props.Mass()))
        rho_kg_mm3 = float(density_kg_m3) * 1e-9
        mass_kg = vol_mm3 * rho_kg_mm3
        com = vol_props.CentreOfMass()
        com_mm = (float(com.X()), float(com.Y()), float(com.Z()))
        mat = vol_props.MatrixOfInertia()  # In mm^5 for unit density
        scale = rho_kg_mm3 * 1e-6  # mm^5 * (kg/mm^3) * (m^2/mm^2) -> kg*m^2
        inertia = [
            [float(mat.Value(r, c)) * scale for c in range(1, 4)]
            for r in range(1, 4)
        ]
        return {
            "volume_mm3": vol_mm3,
            "density_kg_m3": float(density_kg_m3),
            "mass_kg": mass_kg,
            "center_of_mass_mm": com_mm,
            "inertia_tensor_kg_m2": inertia,
        }

    # ------------------------------------------------------------------
    # Deterministic Feature Extraction (100% OCCT, Zero AI Guessing)
    # ------------------------------------------------------------------
    def extract_features(self, shape: TopoDS_Shape, *, part_name: str = "Part") -> ExtractedFeatures:
        vol_props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, vol_props)
        volume = float(vol_props.Mass())
        com = vol_props.CentreOfMass()
        com_t = (float(com.X()), float(com.Y()), float(com.Z()))

        bbox = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, bbox, False, False)
        if bbox.IsVoid():
            xmin = ymin = zmin = xmax = ymax = zmax = 0.0
        else:
            xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()

        fmap = _map_faces(shape)
        emap = _map_edges(shape)

        face_meta: dict[int, dict[str, Any]] = {}
        planes: list[dict[str, Any]] = []
        cylinders: list[dict[str, Any]] = []

        for idx in range(1, fmap.Extent() + 1):
            face = TopoDS.Face_s(fmap.FindKey(idx))
            info = _face_normal_and_info(face, idx)
            face_meta[idx] = info
            if info["surface_kind"] == "plane":
                planes.append(info)
            elif info["surface_kind"] == "cylinder":
                cylinders.append(info)

        edge_meta: dict[int, dict[str, Any]] = {}
        for idx in range(1, emap.Extent() + 1):
            edge = TopoDS.Edge_s(emap.FindKey(idx))
            edge_meta[idx] = _edge_info(edge, idx)

        # Pair internal cylindrical bores with perpendicular planar faces to discover bolt-hole clusters
        sites: list[dict[str, Any]] = []
        for cyl in cylinders:
            if not cyl.get("is_internal"):
                continue
            diam = float(cyl["diameter_mm"])
            if diam < 1.5 or diam > 26.0:
                continue
            c_dir = unit_vec3(cyl["normal_or_axis"])
            # Use exact mathematical cylinder axis point (immune to surface seam/trim centroid drift!)
            c_axis_pt = np.asarray(cyl.get("axis_origin_mm") or cyl["centroid_mm"], dtype=np.float64)
            c_centroid = np.asarray(cyl["centroid_mm"], dtype=np.float64)
            span = float(cyl.get("axial_span_mm") or 10.0)

            for pln in planes:
                if float(pln["area_mm2"]) < 25.0:
                    continue
                p_n = unit_vec3(pln["normal_or_axis"])
                if abs(float(np.dot(c_dir, p_n))) < 0.998:
                    continue
                p_c = np.asarray(pln["centroid_mm"], dtype=np.float64)
                # Verify axial proximity using centroid, then project exact axis line onto plane!
                axial_gap = abs(float(np.dot(p_c - c_centroid, p_n)))
                if axial_gap > max(span * 0.65, 2.0) + 1.0:
                    continue
                t = float(np.dot(p_c - c_axis_pt, p_n) / np.dot(c_dir, p_n))
                pt_on_plane = c_axis_pt + t * c_dir
                sites.append(
                    {
                        "point": [round(float(v), 5) for v in pt_on_plane],
                        "axis": {
                            "id": f"cyl:{cyl['face_id']}",
                            "face_id": cyl["face_id"],
                            "geometry": {
                                "axis": {
                                    "directed_axis": [float(v) for v in c_dir],
                                    "diameter_mm": diam,
                                }
                            },
                        },
                        "plane": {
                            "id": f"pln:{pln['face_id']}",
                            "face_id": pln["face_id"],
                            "geometry": {
                                "plane": {
                                    "directed_normal": [float(v) for v in p_n],
                                    "measured_centroid_mm": list(pln["centroid_mm"]),
                                }
                            },
                        },
                    }
                )

        clusters = cluster_sites(sites, tolerance_mm=0.05) if sites else []
        candidate_ports: list[PortDatum] = []
        used_plane_ids: set[int] = set()

        # 1. Generate bolted-plane Ports from deterministic multi-hole clusters
        for c_idx, grp in enumerate(clusters):
            if grp["measured_count"] < 2:
                continue
            thread_info = iso_metric_thread_from_bore(grp["diameter_mm"])
            if thread_info is None:
                continue
            plane_face_id = int(grp["sites"][0]["plane"]["face_id"])
            if plane_face_id in used_plane_ids:
                continue
            pln = face_meta[plane_face_id]
            z_ax = unit_vec3(pln["normal_or_axis"])
            pts = np.asarray([s["point"] for s in grp["sites"]], dtype=np.float64)
            center = pts.mean(axis=0)
            # Deterministic X hint aligned with first two hole centers if possible
            x_hint = None
            if len(pts) >= 2:
                delta = pts[1] - pts[0]
                if float(np.linalg.norm(delta)) > 1e-3:
                    x_hint = delta
            x_ax, y_ax, z_ax = make_orthonormal_frame(z_ax, x_hint)
            pts_2d = [(float(np.dot(p - center, x_ax)), float(np.dot(p - center, y_ax))) for p in pts]
            pattern = _classify_hole_pattern_2d(pts_2d, thread_info["thread_size"])
            # For rect patterns, align x_axis strictly with box edges
            if pattern["kind"] == "rect":
                # Check if world axes align better with hole edges
                best_x, best_y = x_ax, y_ax
                for cand in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
                    if abs(float(np.dot(cand, z_ax))) < 0.9:
                        cx, cy, _ = make_orthonormal_frame(z_ax, cand)
                        c_pts = [(float(np.dot(p - center, cx)), float(np.dot(p - center, cy))) for p in pts]
                        c_pat = _classify_hole_pattern_2d(c_pts, thread_info["thread_size"])
                        if c_pat["kind"] == "rect":
                            best_x, best_y = cx, cy
                            pattern = c_pat
                            break
                x_ax, y_ax = best_x, best_y

            used_plane_ids.add(plane_face_id)
            candidate_ports.append(
                PortDatum.create(
                    name=f"{part_name} Bolted Flange #{c_idx + 1} ({pattern['count']}x {pattern['thread']})",
                    interface_type="bolted-plane",
                    origin_mm=(round(float(center[0]), 4), round(float(center[1]), 4), round(float(center[2]), 4)),
                    x_axis=(float(x_ax[0]), float(x_ax[1]), float(x_ax[2])),
                    z_axis=(float(z_ax[0]), float(z_ax[1]), float(z_ax[2])),
                    pattern=pattern,
                    anchor_face_id=plane_face_id,
                    fingerprint=_fingerprint_from_face_meta(pln),
                    semantic_source="deterministic",
                )
            )

        # 2. Generate shaft-axis, pilot-register, and bearing-bore Ports from exact cylindrical faces
        seen_cyl_keys: set[tuple[int, int, int, int, bool]] = set()
        for cyl in sorted(cylinders, key=lambda c: (-float(c["area_mm2"]), int(c["face_id"]))):
            diam = float(cyl["diameter_mm"])
            span = float(cyl.get("axial_span_mm") or 0.0)
            is_internal = bool(cyl["is_internal"])
            # Skip tiny fillets or fastener holes already represented in bolt clusters
            if diam < 7.5:
                continue
            if float(cyl.get("u_span_rad") or 0.0) < 3.0:
                continue
            c = cyl["centroid_mm"]
            dedup_key = (
                round(c[0] * 2),
                round(c[1] * 2),
                round(c[2] * 2),
                round(diam * 4),
                is_internal,
            )
            if dedup_key in seen_cyl_keys:
                continue
            seen_cyl_keys.add(dedup_key)
            z_ax = unit_vec3(cyl["normal_or_axis"])
            x_ax, _, z_ax = make_orthonormal_frame(z_ax)
            nom_diam = round(diam, 3)

            if is_internal:
                itype = "bearing-bore"
                label = f"{part_name} Bearing Bore Ø{nom_diam:g}"
            elif span <= 0.35 * diam and diam >= 20.0:
                itype = "pilot-register"
                label = f"{part_name} Pilot Register Ø{nom_diam:g}"
            else:
                itype = "shaft-axis"
                label = f"{part_name} Shaft Axis Ø{nom_diam:g}"

            candidate_ports.append(
                PortDatum.create(
                    name=label,
                    interface_type=itype,
                    origin_mm=(float(c[0]), float(c[1]), float(c[2])),
                    x_axis=(float(x_ax[0]), float(x_ax[1]), float(x_ax[2])),
                    z_axis=(float(z_ax[0]), float(z_ax[1]), float(z_ax[2])),
                    size={"diameter": nom_diam},
                    anchor_face_id=int(cyl["face_id"]),
                    fingerprint=_fingerprint_from_face_meta(cyl),
                    semantic_source="deterministic",
                )
            )

        # 3. Generate top mounting clamp-plane Ports on largest remaining planar faces (up to 2 major faces)
        major_planes = [
            p for p in sorted(planes, key=lambda x: -float(x["area_mm2"])) if int(p["face_id"]) not in used_plane_ids
        ]
        max_area = float(major_planes[0]["area_mm2"]) if major_planes else 0.0
        added_planes = 0
        for pln in major_planes:
            if added_planes >= 2:
                break
            if float(pln["area_mm2"]) < max(400.0, 0.35 * max_area):
                break
            z_ax = unit_vec3(pln["normal_or_axis"])
            x_ax, _, z_ax = make_orthonormal_frame(z_ax)
            c = pln["centroid_mm"]
            dir_tag = self._axis_human_tag(z_ax)
            candidate_ports.append(
                PortDatum.create(
                    name=f"{part_name} Mount Face ({dir_tag})",
                    interface_type="clamp-plane",
                    origin_mm=(float(c[0]), float(c[1]), float(c[2])),
                    x_axis=(float(x_ax[0]), float(x_ax[1]), float(x_ax[2])),
                    z_axis=(float(z_ax[0]), float(z_ax[1]), float(z_ax[2])),
                    anchor_face_id=int(pln["face_id"]),
                    fingerprint=_fingerprint_from_face_meta(pln),
                    semantic_source="deterministic",
                )
            )
            added_planes += 1

        return ExtractedFeatures(
            volume_mm3=volume,
            center_of_mass_mm=com_t,
            bbox_min_mm=(float(xmin), float(ymin), float(zmin)),
            bbox_max_mm=(float(xmax), float(ymax), float(zmax)),
            face_count=fmap.Extent(),
            edge_count=emap.Extent(),
            face_metadata=face_meta,
            edge_metadata=edge_meta,
            hole_clusters=clusters,
            candidate_ports=candidate_ports,
        )

    @staticmethod
    def _axis_human_tag(axis: np.ndarray) -> str:
        idx = int(np.argmax(np.abs(axis)))
        sign = "+" if axis[idx] >= 0 else "-"
        return f"{sign}{'XYZ'[idx]}"

    # ------------------------------------------------------------------
    # 5 In-Place Lightweight Feature Editing Operators + Zero-TNP Tracking
    # ------------------------------------------------------------------
    def apply_modifier(
        self,
        shape: TopoDS_Shape,
        op: ModifierOp,
        ports: list[PortDatum],
        face_metadata: dict[int, dict[str, Any]],
        edge_metadata: dict[int, dict[str, Any]],
    ) -> tuple[TopoDS_Shape, list[PortInheritanceRecord], list[PortDatum], str]:
        """Execute one whitelisted in-place B-Rep modifier and inherit all existing Ports via OCCT Modified/Generated."""
        new_shape, records, updated_ports, diag_msg, _ = self.apply_modifier_with_features(
            shape, op, ports, face_metadata, edge_metadata
        )
        return new_shape, records, updated_ports, diag_msg

    def apply_modifier_with_features(
        self,
        shape: TopoDS_Shape,
        op: ModifierOp,
        ports: list[PortDatum],
        face_metadata: dict[int, dict[str, Any]],
        edge_metadata: dict[int, dict[str, Any]],
        *,
        part_name: str = "Part",
    ) -> tuple[TopoDS_Shape, list[PortInheritanceRecord], list[PortDatum], str, ExtractedFeatures]:
        """Execute one modifier, inherit Ports via OCCT Modified/Generated, and return extracted features once."""
        old_fmap = _map_faces(shape)
        old_emap = _map_edges(shape)

        bbox = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, bbox, False, False)
        if bbox.IsVoid():
            diag = 100.0
        else:
            xmin, ymin, zmin, xmax, ymax, zmax = bbox.Get()
            diag = math.sqrt((xmax - xmin) ** 2 + (ymax - ymin) ** 2 + (zmax - zmin) ** 2)
        through_depth = max(diag + 20.0, 100.0)

        maker: BRepBuilderAPI_MakeShape | None = None
        new_shape: TopoDS_Shape = shape
        diag_msg = ""
        face_shift_for_port: dict[str, np.ndarray] = {}

        if isinstance(op, HolePatternOp):
            if not op.positions_2d_mm:
                raise ValueError("HolePatternOp requires at least one 2D hole position")
            if float(op.diameter_mm) <= 0.0:
                raise ValueError(f"HolePatternOp diameter_mm must be > 0, got {op.diameter_mm}")
            if op.depth_mm is not None and float(op.depth_mm) <= 0.0:
                raise ValueError(f"HolePatternOp depth_mm must be > 0, got {op.depth_mm}")
            origin, x_ax, y_ax, z_ax = self._resolve_op_frame(
                op.target_port_uuid, op.target_face_fingerprint, op.origin_mm, op.x_axis, op.z_axis, ports, face_metadata
            )
            # Drill goes into -z_ax (into solid from outward face normal z_ax)
            drill_dir = -z_ax
            depth = float(op.depth_mm) if op.depth_mm is not None else through_depth
            radius = 0.5 * float(op.diameter_mm)

            builder = BRep_Builder()
            tools = TopoDS_Compound()
            builder.MakeCompound(tools)
            for hx, hy in op.positions_2d_mm:
                center = origin + float(hx) * x_ax + float(hy) * y_ax - 1.0 * drill_dir
                ax = gp_Ax2(gp_Pnt(*center.tolist()), gp_Dir(*drill_dir.tolist()))
                cyl = BRepPrimAPI_MakeCylinder(ax, radius, depth + 1.5).Shape()
                builder.Add(tools, cyl)
                if (
                    op.hole_kind == "counterbore"
                    and op.counterbore_diameter_mm
                    and op.counterbore_depth_mm
                ):
                    cb_cyl = BRepPrimAPI_MakeCylinder(
                        ax, 0.5 * float(op.counterbore_diameter_mm), float(op.counterbore_depth_mm) + 1.0
                    ).Shape()
                    builder.Add(tools, cb_cyl)

            cut = BRepAlgoAPI_Cut(shape, tools)
            cut.Build()
            if not cut.IsDone():
                raise RuntimeError("OCCT BRepAlgoAPI_Cut failed for HolePatternOp")
            maker = cut
            new_shape = cut.Shape()
            diag_msg = f"Drilled {len(op.positions_2d_mm)}x {op.hole_kind} Ø{op.diameter_mm:g}mm holes"

        elif isinstance(op, CutoutSlotOp):
            if float(op.width_mm) <= 0.0 or float(op.length_mm) <= 0.0:
                raise ValueError(
                    f"CutoutSlotOp width_mm and length_mm must be > 0, got {op.width_mm}x{op.length_mm}"
                )
            if op.depth_mm is not None and float(op.depth_mm) <= 0.0:
                raise ValueError(f"CutoutSlotOp depth_mm must be > 0, got {op.depth_mm}")
            origin, x_ax, y_ax, z_ax = self._resolve_op_frame(
                op.target_port_uuid, op.target_face_fingerprint, op.origin_mm, op.x_axis, op.z_axis, ports, face_metadata
            )
            ang = math.radians(float(op.rotation_deg))
            rx = math.cos(ang) * x_ax + math.sin(ang) * y_ax
            ry = -math.sin(ang) * x_ax + math.cos(ang) * y_ax
            drill_dir = -z_ax
            depth = float(op.depth_mm) if op.depth_mm is not None else through_depth
            start = (
                origin
                + float(op.offset_2d_mm[0]) * x_ax
                + float(op.offset_2d_mm[1]) * y_ax
                - 1.0 * drill_dir
            )
            if op.shape == "circle":
                ax = gp_Ax2(gp_Pnt(*start.tolist()), gp_Dir(*drill_dir.tolist()))
                tool = BRepPrimAPI_MakeCylinder(ax, 0.5 * float(op.width_mm), depth + 1.5).Shape()
            elif op.shape == "rect":
                tool = _make_rect_prism(start, rx, ry, drill_dir, float(op.width_mm), float(op.length_mm), depth + 1.5)
            else:
                tool = _make_obround_slot_prism(
                    start, rx, ry, drill_dir, float(op.width_mm), float(op.length_mm), depth + 1.5
                )

            cut = BRepAlgoAPI_Cut(shape, tool)
            cut.Build()
            if not cut.IsDone():
                raise RuntimeError("OCCT BRepAlgoAPI_Cut failed for CutoutSlotOp")
            maker = cut
            new_shape = cut.Shape()
            diag_msg = f"Cut {op.shape} ({op.width_mm:g}x{op.length_mm:g}mm)"

        elif isinstance(op, ChamferFilletOp):
            if float(op.size_mm) <= 0.0:
                raise ValueError(f"ChamferFilletOp size_mm must be > 0, got {op.size_mm}")
            selected_edge_ids = self._resolve_target_edges(op, ports, edge_metadata)
            if not selected_edge_ids:
                raise ValueError("ChamferFilletOp could not resolve any matching B-Rep edges")
            if op.mode == "fillet":
                fillet = BRepFilletAPI_MakeFillet(shape)
                for eid in selected_edge_ids:
                    if 1 <= eid <= old_emap.Extent():
                        fillet.Add(float(op.size_mm), TopoDS.Edge_s(old_emap.FindKey(eid)))
                fillet.Build()
                if not fillet.IsDone():
                    raise RuntimeError(f"OCCT BRepFilletAPI_MakeFillet failed (R={op.size_mm}mm)")
                maker = fillet
                new_shape = fillet.Shape()
                diag_msg = f"Applied R{op.size_mm:g}mm fillet on {len(selected_edge_ids)} edge(s)"
            else:
                chamfer = BRepFilletAPI_MakeChamfer(shape)
                for eid in selected_edge_ids:
                    if 1 <= eid <= old_emap.Extent():
                        chamfer.Add(float(op.size_mm), TopoDS.Edge_s(old_emap.FindKey(eid)))
                chamfer.Build()
                if not chamfer.IsDone():
                    raise RuntimeError(f"OCCT BRepFilletAPI_MakeChamfer failed (C={op.size_mm}mm)")
                maker = chamfer
                new_shape = chamfer.Shape()
                diag_msg = f"Applied C{op.size_mm:g}mm guide chamfer on {len(selected_edge_ids)} edge(s)"

        elif isinstance(op, FaceOffsetOp):
            if abs(float(op.offset_mm)) < 1e-5:
                feats = self.extract_features(shape, part_name=part_name)
                return shape, [], ports, "Zero offset — no geometry change", feats
            fid = self._resolve_target_face_id(op, ports, face_metadata)
            if fid is None or not (1 <= fid <= old_fmap.Extent()):
                raise ValueError("FaceOffsetOp could not locate target planar face")
            fmeta = face_metadata[fid]
            if fmeta["surface_kind"] != "plane":
                raise ValueError(f"FaceOffsetOp requires a planar face, got {fmeta['surface_kind']!r}")
            face = TopoDS.Face_s(old_fmap.FindKey(fid))
            normal = unit_vec3(fmeta["normal_or_axis"])
            shift = normal * float(op.offset_mm)

            if op.offset_mm > 0.0:
                prism = BRepPrimAPI_MakePrism(face, gp_Vec(*shift.tolist())).Shape()
                fuse = BRepAlgoAPI_Fuse(shape, prism)
                fuse.Build()
                if not fuse.IsDone():
                    raise RuntimeError("OCCT BRepAlgoAPI_Fuse failed for positive FaceOffsetOp")
                maker = fuse
                new_shape = fuse.Shape()
            else:
                # Trim inward: lift face slightly outward (+0.1mm) before sweeping inward so
                # the cutting tool cleanly clears the original boundary plane with zero coplanar slivers!
                lead_in = normal * 0.1
                start_trsf = gp_Trsf()
                start_trsf.SetTranslation(gp_Vec(*lead_in.tolist()))
                lifted_face = BRepBuilderAPI_Transform(face, start_trsf, True).Shape()
                cut_vec = normal * (float(op.offset_mm) - 0.1)
                prism = BRepPrimAPI_MakePrism(lifted_face, gp_Vec(*cut_vec.tolist())).Shape()
                cut = BRepAlgoAPI_Cut(shape, prism)
                cut.Build()
                if not cut.IsDone():
                    raise RuntimeError("OCCT BRepAlgoAPI_Cut failed for negative FaceOffsetOp")
                maker = cut
                new_shape = cut.Shape()

            # Record expected origin translation for any Port anchored on the offset face
            for port in ports:
                if port.anchor_face_id == fid:
                    face_shift_for_port[port.port_uuid] = shift
            diag_msg = f"Offset planar face #{fid} by {op.offset_mm:+g}mm"

        elif isinstance(op, StockBridgeOp):
            if op.stock_kind == "bushing":
                new_shape = self.make_bushing_stock(
                    op.outer_diameter_mm, op.inner_diameter_mm, op.thickness_mm
                )
            else:
                new_shape = self.make_plate_stock(op.width_mm, op.depth_mm, op.thickness_mm)
            diag_msg = f"Generated {op.stock_kind} stock ({op.width_mm:g}x{op.depth_mm:g}x{op.thickness_mm:g}mm)"

        else:
            raise ValueError(f"Unsupported modifier operator: {op.op_type!r}")

        if not BRepCheck_Analyzer(new_shape).IsValid():
            # Still allow if OCCT shape is non-null, but flag warning in diagnostics
            diag_msg += " [BRepCheck warning]"

        # Zero-TNP Port Inheritance using OCCT Modified() / Generated() + Geometric Fingerprint fallback
        new_features = self.extract_features(new_shape, part_name=part_name)
        new_fmap = _map_faces(new_shape)
        inheritance_records, updated_ports = self._inherit_ports(
            old_fmap=old_fmap,
            new_fmap=new_fmap,
            maker=maker,
            ports=ports,
            new_face_metadata=new_features.face_metadata,
            face_shift_for_port=face_shift_for_port,
        )
        return new_shape, inheritance_records, updated_ports, diag_msg, new_features

    def _resolve_op_frame(
        self,
        target_port_uuid: str | None,
        target_fp: GeometricFingerprint | None,
        origin_mm: tuple[float, float, float],
        x_axis: tuple[float, float, float],
        z_axis: tuple[float, float, float],
        ports: list[PortDatum],
        face_metadata: dict[int, dict[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if target_port_uuid:
            for p in ports:
                if p.port_uuid == target_port_uuid:
                    x, y, z = make_orthonormal_frame(p.z_axis, p.x_axis)
                    return np.asarray(p.origin_mm, dtype=np.float64), x, y, z
        if target_fp is not None:
            fid, _ = _match_face_by_fingerprint(target_fp, face_metadata)
            if fid is not None:
                fm = face_metadata[fid]
                x, y, z = make_orthonormal_frame(fm["normal_or_axis"], x_axis)
                return np.asarray(fm["centroid_mm"], dtype=np.float64), x, y, z
        x, y, z = make_orthonormal_frame(z_axis, x_axis)
        return np.asarray(origin_mm, dtype=np.float64), x, y, z

    def _resolve_target_face_id(
        self,
        op: FaceOffsetOp,
        ports: list[PortDatum],
        face_metadata: dict[int, dict[str, Any]],
    ) -> int | None:
        if op.target_port_uuid:
            for p in ports:
                if p.port_uuid == op.target_port_uuid:
                    if p.anchor_face_id in face_metadata:
                        return p.anchor_face_id
                    if p.fingerprint:
                        fid, _ = _match_face_by_fingerprint(p.fingerprint, face_metadata)
                        if fid is not None:
                            return fid
        if op.target_face_fingerprint is not None:
            fid, _ = _match_face_by_fingerprint(op.target_face_fingerprint, face_metadata)
            if fid is not None:
                return fid
        if op.target_face_id is not None and op.target_face_id in face_metadata:
            return op.target_face_id
        return None

    def _resolve_target_edges(
        self,
        op: ChamferFilletOp,
        ports: list[PortDatum],
        edge_metadata: dict[int, dict[str, Any]],
    ) -> list[int]:
        resolved: list[int] = []

        # 1. Resilient midpoint lookup (survives topological re-indexing across hot-reload!)
        if op.edge_midpoints_mm:
            for target_pt in op.edge_midpoints_mm:
                t_arr = np.asarray(target_pt, dtype=np.float64)
                best_eid, best_d = None, 0.5
                for eid, em in edge_metadata.items():
                    mid = em.get("midpoint_mm")
                    if not mid:
                        continue
                    d = float(np.linalg.norm(np.asarray(mid, dtype=np.float64) - t_arr))
                    if d < best_d:
                        best_d = d
                        best_eid = eid
                if best_eid is not None and best_eid not in resolved:
                    resolved.append(best_eid)

        # 2. Circular edge lookup near a Port or point (ideal for hole/shaft guide chamfers!)
        if not resolved and (op.target_port_uuid or op.select_circular_near_mm is not None):
            center_ref: np.ndarray | None = None
            target_r = op.select_radius_mm
            if op.select_circular_near_mm is not None:
                center_ref = np.asarray(op.select_circular_near_mm, dtype=np.float64)
            elif op.target_port_uuid:
                for p in ports:
                    if p.port_uuid == op.target_port_uuid:
                        center_ref = np.asarray(p.origin_mm, dtype=np.float64)
                        if target_r is None and isinstance(p.size.get("diameter"), (int, float)):
                            target_r = 0.5 * float(p.size["diameter"])
                        break
            if center_ref is not None:
                for eid, em in edge_metadata.items():
                    if em.get("curve_kind") != "circle" or em.get("center_mm") is None:
                        continue
                    if target_r is not None:
                        if abs(float(em["radius_mm"]) - target_r) > op.radius_tolerance_mm:
                            continue
                    dist = float(np.linalg.norm(np.asarray(em["center_mm"], dtype=np.float64) - center_ref))
                    if dist <= 5.0 or (target_r is not None and dist <= 40.0):
                        resolved.append(eid)
                # Prefer closest circular edge(s) when multiple exist (e.g. both ends of a hole/shaft)
                if len(resolved) > 2:
                    resolved.sort(
                        key=lambda eid: float(
                            np.linalg.norm(
                                np.asarray(edge_metadata[eid]["center_mm"], dtype=np.float64) - center_ref
                            )
                        )
                    )
                    resolved = resolved[:2]

        # 3. Direct edge ID fallback
        if not resolved and op.target_edge_ids:
            resolved = [eid for eid in op.target_edge_ids if eid in edge_metadata]

        return resolved

    def _inherit_ports(
        self,
        *,
        old_fmap: TopTools_IndexedMapOfShape,
        new_fmap: TopTools_IndexedMapOfShape,
        maker: BRepBuilderAPI_MakeShape | None,
        ports: list[PortDatum],
        new_face_metadata: dict[int, dict[str, Any]],
        face_shift_for_port: dict[str, np.ndarray],
    ) -> tuple[list[PortInheritanceRecord], list[PortDatum]]:
        """Zero-TNP Port inheritance: OCCT Modified()/Generated() first, then geometric invariant fingerprint."""
        records: list[PortInheritanceRecord] = []
        updated: list[PortDatum] = []

        for port in ports:
            prev_fid = port.anchor_face_id
            # Pure coordinate-frame / datum Ports have no B-Rep face anchor to lose -> preserve valid!
            if prev_fid is None and port.fingerprint is None:
                preserved = PortDatum.from_dict(port.to_dict())
                preserved.health = "valid"
                preserved.health_note = "Datum frame Port preserved"
                records.append(
                    PortInheritanceRecord(
                        port_uuid=port.port_uuid,
                        previous_face_id=None,
                        new_face_id=None,
                        strategy="frame_datum",
                        status="valid",
                        message="Datum frame Port preserved",
                    )
                )
                updated.append(preserved)
                continue

            new_fid: int | None = None
            strategy = "broken"
            status = "broken"
            note = ""

            # Step A: Query OCCT topological evolution directly from the boolean/fillet/offset op
            if maker is not None and prev_fid is not None and 1 <= prev_fid <= old_fmap.Extent():
                old_face = old_fmap.FindKey(prev_fid)
                if not maker.IsDeleted(old_face):
                    mod_list = maker.Modified(old_face)
                    if mod_list.Size() > 0:
                        # Pick the modified face that best matches the geometric fingerprint
                        best_mod_id = None
                        best_area = -1.0
                        for cand in mod_list:
                            idx = new_fmap.FindIndex(cand)
                            if idx > 0:
                                area = float(new_face_metadata.get(idx, {}).get("area_mm2", 0.0))
                                if area > best_area:
                                    best_area = area
                                    best_mod_id = idx
                        if best_mod_id is not None:
                            new_fid = best_mod_id
                            strategy = "occt_modified"
                            status = "evolved"
                            note = f"Inherited via OCCT Modified(): face #{prev_fid} -> #{new_fid}"
                    else:
                        idx = new_fmap.FindIndex(old_face)
                        if idx > 0:
                            new_fid = idx
                            strategy = "occt_unchanged"
                            status = "valid"
                            note = f"Preserved unchanged face #{prev_fid} -> #{new_fid}"
                if new_fid is None:
                    gen_list = maker.Generated(old_face)
                    if gen_list.Size() > 0:
                        for cand in gen_list:
                            idx = new_fmap.FindIndex(cand)
                            if idx > 0:
                                new_fid = idx
                                strategy = "occt_generated"
                                status = "evolved"
                                note = f"Inherited via OCCT Generated(): face #{prev_fid} -> #{new_fid}"
                                break

            # Step B: Geometric invariant fingerprint fallback (also handles FaceOffset shifted plane!)
            shift = face_shift_for_port.get(port.port_uuid)
            if new_fid is None and port.fingerprint is not None:
                query_fp = port.fingerprint
                allow_shift = 0.25
                if shift is not None:
                    shifted_c = np.asarray(query_fp.centroid_mm, dtype=np.float64) + shift
                    query_fp = GeometricFingerprint(
                        surface_kind=query_fp.surface_kind,
                        normal_or_axis=query_fp.normal_or_axis,
                        centroid_mm=(float(shifted_c[0]), float(shifted_c[1]), float(shifted_c[2])),
                        radius_mm=query_fp.radius_mm,
                        area_mm2=query_fp.area_mm2,
                        plane_offset_mm=(
                            (query_fp.plane_offset_mm + float(np.dot(shift, unit_vec3(query_fp.normal_or_axis))))
                            if query_fp.plane_offset_mm is not None
                            else None
                        ),
                        is_internal=query_fp.is_internal,
                    )
                    allow_shift = 0.5
                matched_id, _ = _match_face_by_fingerprint(
                    query_fp, new_face_metadata, allow_plane_shift_mm=allow_shift
                )
                if matched_id is not None:
                    new_fid = matched_id
                    strategy = "fingerprint"
                    status = "evolved"
                    note = f"Inherited via geometric fingerprint: face #{prev_fid} -> #{new_fid}"

            new_port = PortDatum.from_dict(port.to_dict())
            if new_fid is not None:
                new_port.anchor_face_id = new_fid
                new_port.fingerprint = _fingerprint_from_face_meta(new_face_metadata[new_fid])
                if shift is not None:
                    o = np.asarray(new_port.origin_mm, dtype=np.float64) + shift
                    new_port.origin_mm = (round(float(o[0]), 4), round(float(o[1]), 4), round(float(o[2]), 4))
                new_port.health = status
                new_port.health_note = note
            else:
                new_port.anchor_face_id = None
                new_port.health = "broken"
                note = f"Anchor face #{prev_fid} was eliminated and no invariant match survived"
                new_port.health_note = note

            records.append(
                PortInheritanceRecord(
                    port_uuid=port.port_uuid,
                    previous_face_id=prev_fid,
                    new_face_id=new_fid,
                    strategy=strategy,
                    status=status,
                    message=note,
                )
            )
            updated.append(new_port)
        return records, updated

    def rebind_ports_after_reload(
        self,
        new_shape: TopoDS_Shape,
        existing_ports: list[PortDatum],
        new_face_metadata: dict[int, dict[str, Any]],
    ) -> tuple[list[PortInheritanceRecord], list[PortDatum]]:
        """Re-inherit existing Port UUIDs onto a hot-reloaded external STEP using geometric fingerprints."""
        records: list[PortInheritanceRecord] = []
        updated: list[PortDatum] = []
        for port in existing_ports:
            prev_fid = port.anchor_face_id
            new_port = PortDatum.from_dict(port.to_dict())
            if prev_fid is None and port.fingerprint is None:
                new_port.health = "valid"
                new_port.health_note = "Datum frame Port preserved across reload"
                records.append(
                    PortInheritanceRecord(
                        port_uuid=port.port_uuid,
                        previous_face_id=None,
                        new_face_id=None,
                        strategy="frame_datum",
                        status="valid",
                        message="Datum frame Port preserved across reload",
                    )
                )
                updated.append(new_port)
                continue
            matched_id = None
            if port.fingerprint is not None:
                matched_id, _ = _match_face_by_fingerprint(
                    port.fingerprint, new_face_metadata, allow_plane_shift_mm=1.0
                )
            if matched_id is not None:
                fm = new_face_metadata[matched_id]
                new_port.anchor_face_id = matched_id
                new_port.fingerprint = _fingerprint_from_face_meta(fm)
                # Update origin slightly if plane translated during external CAD edit
                if fm["surface_kind"] == "plane":
                    n = unit_vec3(fm["normal_or_axis"])
                    c = np.asarray(fm["centroid_mm"], dtype=np.float64)
                    o = np.asarray(new_port.origin_mm, dtype=np.float64)
                    o_proj = o + float(np.dot(c - o, n)) * n
                    new_port.origin_mm = (
                        round(float(o_proj[0]), 4),
                        round(float(o_proj[1]), 4),
                        round(float(o_proj[2]), 4),
                    )
                new_port.health = "evolved"
                msg = f"Re-anchored across STEP hot-reload: face #{prev_fid} -> #{matched_id}"
                new_port.health_note = msg
                records.append(
                    PortInheritanceRecord(
                        port_uuid=port.port_uuid,
                        previous_face_id=prev_fid,
                        new_face_id=matched_id,
                        strategy="fingerprint",
                        status="evolved",
                        message=msg,
                    )
                )
            else:
                new_port.anchor_face_id = None
                new_port.health = "broken"
                msg = "External STEP edit broke original anchor geometry; re-anchor required"
                new_port.health_note = msg
                records.append(
                    PortInheritanceRecord(
                        port_uuid=port.port_uuid,
                        previous_face_id=prev_fid,
                        new_face_id=None,
                        strategy="broken",
                        status="broken",
                        message=msg,
                    )
                )
            updated.append(new_port)
        return records, updated

    # ------------------------------------------------------------------
    # Visual Picking Mesh Tessellation (with brep_face_id & brep_edge_id)
    # ------------------------------------------------------------------
    def tessellate_with_topology_ids(
        self,
        shape: TopoDS_Shape,
        *,
        linear_deflection: float = 0.18,
        angular_deflection: float = 0.35,
    ) -> VisualPickingMesh:
        BRepMesh_IncrementalMesh(shape, linear_deflection, False, angular_deflection, True)

        fmap = _map_faces(shape)
        emap = _map_edges(shape)

        pos_chunks: list[np.ndarray] = []
        norm_chunks: list[np.ndarray] = []
        idx_chunks: list[np.ndarray] = []
        fid_chunks: list[np.ndarray] = []
        vertex_offset = 0

        for face_id in range(1, fmap.Extent() + 1):
            face = TopoDS.Face_s(fmap.FindKey(face_id))
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is None or tri.NbNodes() == 0 or tri.NbTriangles() == 0:
                continue

            trsf = loc.Transformation()
            reversed_face = face.Orientation() == TopAbs_REVERSED
            n_nodes = tri.NbNodes()
            n_tris = tri.NbTriangles()

            verts = np.empty((n_nodes, 3), dtype=np.float32)
            for i in range(1, n_nodes + 1):
                p = tri.Node(i).Transformed(trsf)
                verts[i - 1] = (float(p.X()), float(p.Y()), float(p.Z()))

            tris = np.empty((n_tris, 3), dtype=np.uint32)
            for t in range(1, n_tris + 1):
                i1, i2, i3 = tri.Triangle(t).Get()
                if reversed_face:
                    tris[t - 1] = (i1 - 1, i3 - 1, i2 - 1)
                else:
                    tris[t - 1] = (i1 - 1, i2 - 1, i3 - 1)

            # Compute smooth vertex normals per face (sharp crease preserved across distinct B-Rep faces!)
            norms = np.zeros((n_nodes, 3), dtype=np.float32)
            v0 = verts[tris[:, 0]]
            v1 = verts[tris[:, 1]]
            v2 = verts[tris[:, 2]]
            fn = np.cross(v1 - v0, v2 - v0)
            np.add.at(norms, tris[:, 0], fn)
            np.add.at(norms, tris[:, 1], fn)
            np.add.at(norms, tris[:, 2], fn)
            lengths = np.linalg.norm(norms, axis=1, keepdims=True)
            lengths = np.where(lengths < 1e-8, 1.0, lengths)
            norms /= lengths

            pos_chunks.append(verts)
            norm_chunks.append(norms)
            idx_chunks.append((tris.reshape(-1) + np.uint32(vertex_offset)).astype(np.uint32))
            fid_chunks.append(np.full((n_nodes,), face_id, dtype=np.uint32))
            vertex_offset += n_nodes

        if pos_chunks:
            positions = np.concatenate(pos_chunks, axis=0)
            normals = np.concatenate(norm_chunks, axis=0)
            indices = np.concatenate(idx_chunks, axis=0)
            face_ids = np.concatenate(fid_chunks, axis=0)
        else:
            positions = np.zeros((0, 3), dtype=np.float32)
            normals = np.zeros((0, 3), dtype=np.float32)
            indices = np.zeros((0,), dtype=np.uint32)
            face_ids = np.zeros((0,), dtype=np.uint32)

        # Sample B-Rep edges into segment pairs with exact brep_edge_id
        edge_pos_list: list[tuple[float, float, float]] = []
        edge_id_list: list[int] = []
        for edge_id in range(1, emap.Extent() + 1):
            edge = TopoDS.Edge_s(emap.FindKey(edge_id))
            if BRep_Tool.Degenerated_s(edge):
                continue
            crv = BRepAdaptor_Curve(edge)
            f, l = crv.FirstParameter(), crv.LastParameter()
            if not (math.isfinite(f) and math.isfinite(l)) or abs(l - f) < 1e-9:
                continue
            ctype = crv.GetType()
            if ctype == GeomAbs_Line:
                steps = 1
            elif ctype == GeomAbs_Circle:
                steps = max(12, min(48, int(math.ceil(abs(l - f) / (math.pi / 16.0)))))
            else:
                steps = 16
            pts: list[tuple[float, float, float]] = []
            for s_idx in range(steps + 1):
                u = f + (l - f) * (s_idx / steps)
                p = crv.Value(u)
                pts.append((float(p.X()), float(p.Y()), float(p.Z())))
            for s_idx in range(steps):
                edge_pos_list.append(pts[s_idx])
                edge_pos_list.append(pts[s_idx + 1])
                edge_id_list.append(edge_id)
                edge_id_list.append(edge_id)

        if edge_pos_list:
            edge_positions = np.asarray(edge_pos_list, dtype=np.float32)
            edge_ids = np.asarray(edge_id_list, dtype=np.uint32)
        else:
            edge_positions = np.zeros((0, 3), dtype=np.float32)
            edge_ids = np.zeros((0,), dtype=np.uint32)

        return VisualPickingMesh(
            positions=positions,
            normals=normals,
            indices=indices,
            face_ids=face_ids,
            edge_positions=edge_positions,
            edge_ids=edge_ids,
        )


_DEFAULT_KERNEL: BRepKernel | None = None


def get_kernel() -> BRepKernel:
    global _DEFAULT_KERNEL
    if _DEFAULT_KERNEL is None:
        _DEFAULT_KERNEL = BRepKernel()
    return _DEFAULT_KERNEL
