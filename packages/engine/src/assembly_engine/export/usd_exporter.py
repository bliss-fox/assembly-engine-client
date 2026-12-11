"""Pixar OpenUSD (`pxr`) Scene Exporter for Assembly Engine Client (Z-Up, Millimeter MetersPerUnit=0.001)."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from ..domain.scene_graph import AssemblyDocument
from ..kernel.occt_backend import VisualPickingMesh


def _safe_prim_name(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", raw.strip())
    if not cleaned or cleaned[0].isdigit():
        cleaned = "P_" + cleaned
    return cleaned


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.55, 0.62, 0.70)
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def export_assembly_to_usd(
    doc: AssemblyDocument,
    visual_meshes: dict[str, VisualPickingMesh],
    output_path: str | Path,
) -> dict[str, Any]:
    """Export placed assembly scene graph & exact OCCT visual meshes to a standard OpenUSD (.usda/.usdc) stage."""
    out = Path(output_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 0.001)  # Millimeters

    root_xform = UsdGeom.Xform.Define(stage, "/Assembly")
    stage.SetDefaultPrim(root_xform.GetPrim())
    root_prim = root_xform.GetPrim()
    root_prim.CreateAttribute("assemblyEngine:documentId", Sdf.ValueTypeNames.String).Set(doc.document_id)
    root_prim.CreateAttribute("assemblyEngine:name", Sdf.ValueTypeNames.String).Set(doc.name)
    root_prim.CreateAttribute("assemblyEngine:revision", Sdf.ValueTypeNames.Int).Set(doc.revision)

    # Define reusable prototype meshes under /Assembly/Prototypes
    UsdGeom.Scope.Define(stage, "/Assembly/Prototypes")
    exported_instances = 0
    total_triangles = 0

    for inst_id, inst in sorted(doc.instances.items()):
        if not inst.visible:
            continue
        defn = doc.definitions.get(inst.definition_id)
        mesh_data = visual_meshes.get(inst.definition_id)
        if defn is None or mesh_data is None or mesh_data.triangle_count == 0:
            continue

        prim_path = f"/Assembly/{_safe_prim_name(inst_id)}"
        xf = UsdGeom.Xform.Define(stage, prim_path)
        tx, ty, tz = inst.transform.translation_mm
        qx, qy, qz, qw = inst.transform.quaternion_xyzw
        xf.AddTranslateOp().Set(Gf.Vec3d(tx, ty, tz))
        xf.AddOrientOp().Set(Gf.Quatf(qw, qx, qy, qz))

        mesh_prim = UsdGeom.Mesh.Define(stage, f"{prim_path}/Geometry")
        pts = [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in mesh_data.positions]
        norms = [Gf.Vec3f(float(n[0]), float(n[1]), float(n[2])) for n in mesh_data.normals]
        tri_count = mesh_data.triangle_count
        counts = Vt.IntArray([3] * tri_count)
        indices = Vt.IntArray([int(i) for i in mesh_data.indices])

        mesh_prim.GetPointsAttr().Set(Vt.Vec3fArray(pts))
        mesh_prim.GetFaceVertexCountsAttr().Set(counts)
        mesh_prim.GetFaceVertexIndicesAttr().Set(indices)
        mesh_prim.GetNormalsAttr().Set(Vt.Vec3fArray(norms))
        mesh_prim.SetNormalsInterpolation(UsdGeom.Tokens.vertex)

        rgb = _hex_to_rgb(defn.color_hex)
        mesh_prim.GetDisplayColorAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*rgb)]))

        # Preserve engineering provenance metadata on USD prim
        p = xf.GetPrim()
        p.CreateAttribute("assemblyEngine:instanceId", Sdf.ValueTypeNames.String).Set(inst_id)
        p.CreateAttribute("assemblyEngine:definitionId", Sdf.ValueTypeNames.String).Set(inst.definition_id)
        p.CreateAttribute("assemblyEngine:material", Sdf.ValueTypeNames.String).Set(defn.material_name)
        p.CreateAttribute("assemblyEngine:volumeMm3", Sdf.ValueTypeNames.Double).Set(defn.geometry_cache.volume_mm3)
        p.CreateAttribute("assemblyEngine:portUuids", Sdf.ValueTypeNames.StringArray).Set(
            [pt.port_uuid for pt in defn.ports]
        )

        exported_instances += 1
        total_triangles += tri_count

    stage.GetRootLayer().Save()
    return {
        "output_path": str(out),
        "format": "OpenUSD",
        "up_axis": "Z",
        "meters_per_unit": 0.001,
        "exported_instances": exported_instances,
        "total_triangles": total_triangles,
        "file_size_bytes": out.stat().st_size,
    }
