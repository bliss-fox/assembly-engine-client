#include "asm_kernel/brep_kernel.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#ifdef ASM_KERNEL_HAS_OCCT
#include <Bnd_Box.hxx>
#include <BRep_Builder.hxx>
#include <BRep_Tool.hxx>
#include <BRepAdaptor_Curve.hxx>
#include <BRepAlgoAPI_Cut.hxx>
#include <BRepBndLib.hxx>
#include <BRepGProp.hxx>
#include <BRepMesh_IncrementalMesh.hxx>
#include <BRepPrimAPI_MakeCylinder.hxx>
#include <GProp_GProps.hxx>
#include <Interface_Static.hxx>
#include <Poly_Triangulation.hxx>
#include <STEPControl_Reader.hxx>
#include <STEPControl_Writer.hxx>
#include <TopExp.hxx>
#include <TopTools_IndexedMapOfShape.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Compound.hxx>
#include <TopoDS_Edge.hxx>
#include <TopoDS_Face.hxx>
#include <TopoDS_Shape.hxx>
#include <gp_Ax2.hxx>
#endif

namespace asm_kernel {

struct BRepKernelNative::Impl {
    uint64_t next_handle = 1;
#ifdef ASM_KERNEL_HAS_OCCT
    std::unordered_map<uint64_t, TopoDS_Shape> shapes;
#endif
};

BRepKernelNative::BRepKernelNative() : impl_(std::make_unique<Impl>()) {}
BRepKernelNative::~BRepKernelNative() = default;

bool BRepKernelNative::has_occt_support() noexcept {
#ifdef ASM_KERNEL_HAS_OCCT
    return true;
#else
    return false;
#endif
}

uint64_t BRepKernelNative::import_step(const std::string& step_path) {
#ifdef ASM_KERNEL_HAS_OCCT
    STEPControl_Reader reader;
    if (reader.ReadFile(step_path.c_str()) != IFSelect_RetDone) {
        throw std::runtime_error("STEPControl_Reader failed on: " + step_path);
    }
    reader.TransferRoots();
    TopoDS_Shape shape = reader.OneShape();
    if (shape.IsNull()) {
        throw std::runtime_error("STEP shape is null: " + step_path);
    }
    const uint64_t h = impl_->next_handle++;
    impl_->shapes.emplace(h, std::move(shape));
    return h;
#else
    (void)step_path;
    throw std::runtime_error("asm_kernel built without OpenCASCADE support");
#endif
}

void BRepKernelNative::export_step_ap242(uint64_t shape_handle, const std::string& output_path) const {
#ifdef ASM_KERNEL_HAS_OCCT
    auto it = impl_->shapes.find(shape_handle);
    if (it == impl_->shapes.end()) {
        throw std::runtime_error("Unknown shape handle");
    }
    Interface_Static::SetCVal("write.step.schema", "AP242DIS");
    Interface_Static::SetCVal("write.step.unit", "MM");
    STEPControl_Writer writer;
    writer.Transfer(it->second, STEPControl_AsIs);
    if (writer.Write(output_path.c_str()) != IFSelect_RetDone) {
        throw std::runtime_error("STEPControl_Writer failed: " + output_path);
    }
#else
    (void)shape_handle;
    (void)output_path;
    throw std::runtime_error("asm_kernel built without OpenCASCADE support");
#endif
}

BRepMassProperties BRepKernelNative::compute_mass_properties(uint64_t shape_handle) const {
#ifdef ASM_KERNEL_HAS_OCCT
    auto it = impl_->shapes.find(shape_handle);
    if (it == impl_->shapes.end()) {
        throw std::runtime_error("Unknown shape handle");
    }
    const TopoDS_Shape& shape = it->second;
    BRepMassProperties out{};

    GProp_GProps props;
    BRepGProp::VolumeProperties(shape, props);
    out.volume_mm3 = props.Mass();
    const gp_Pnt com = props.CentreOfMass();
    out.center_of_mass_mm = {com.X(), com.Y(), com.Z()};

    Bnd_Box box;
    BRepBndLib::AddOptimal(shape, box, false, false);
    Standard_Real xmin, ymin, zmin, xmax, ymax, zmax;
    box.Get(xmin, ymin, zmin, xmax, ymax, zmax);
    out.bbox_min_mm = {xmin, ymin, zmin};
    out.bbox_max_mm = {xmax, ymax, zmax};

    TopTools_IndexedMapOfShape fmap, emap;
    TopExp::MapShapes(shape, TopAbs_FACE, fmap);
    TopExp::MapShapes(shape, TopAbs_EDGE, emap);
    out.face_count = fmap.Extent();
    out.edge_count = emap.Extent();
    return out;
#else
    (void)shape_handle;
    throw std::runtime_error("asm_kernel built without OpenCASCADE support");
#endif
}

PickingMeshData BRepKernelNative::tessellate_with_topology_ids(
    uint64_t shape_handle,
    double linear_deflection,
    double angular_deflection
) const {
#ifdef ASM_KERNEL_HAS_OCCT
    auto it = impl_->shapes.find(shape_handle);
    if (it == impl_->shapes.end()) {
        throw std::runtime_error("Unknown shape handle");
    }
    const TopoDS_Shape& shape = it->second;
    BRepMesh_IncrementalMesh mesher(shape, linear_deflection, false, angular_deflection, true);
    (void)mesher;

    TopTools_IndexedMapOfShape fmap, emap;
    TopExp::MapShapes(shape, TopAbs_FACE, fmap);
    TopExp::MapShapes(shape, TopAbs_EDGE, emap);

    PickingMeshData out;
    uint32_t vertex_offset = 0;

    for (int fid = 1; fid <= fmap.Extent(); ++fid) {
        const TopoDS_Face& face = TopoDS::Face(fmap.FindKey(fid));
        TopLoc_Location loc;
        Handle(Poly_Triangulation) tri = BRep_Tool::Triangulation(face, loc);
        if (tri.IsNull() || tri->NbNodes() == 0 || tri->NbTriangles() == 0) {
            continue;
        }
        const gp_Trsf trsf = loc.Transformation();
        const bool rev = (face.Orientation() == TopAbs_REVERSED);
        const int n_nodes = tri->NbNodes();
        const int n_tris = tri->NbTriangles();

        const size_t base_v = out.positions.size() / 3;
        out.positions.resize((base_v + n_nodes) * 3);
        out.normals.resize((base_v + n_nodes) * 3, 0.0f);
        out.face_ids.resize(base_v + n_nodes, static_cast<uint32_t>(fid));

        for (int i = 1; i <= n_nodes; ++i) {
            gp_Pnt p = tri->Node(i).Transformed(trsf);
            const size_t idx = (base_v + static_cast<size_t>(i - 1)) * 3;
            out.positions[idx + 0] = static_cast<float>(p.X());
            out.positions[idx + 1] = static_cast<float>(p.Y());
            out.positions[idx + 2] = static_cast<float>(p.Z());
        }

        for (int t = 1; t <= n_tris; ++t) {
            Standard_Integer i1, i2, i3;
            tri->Triangle(t).Get(i1, i2, i3);
            if (rev) std::swap(i2, i3);
            const uint32_t a = vertex_offset + static_cast<uint32_t>(i1 - 1);
            const uint32_t b = vertex_offset + static_cast<uint32_t>(i2 - 1);
            const uint32_t c = vertex_offset + static_cast<uint32_t>(i3 - 1);
            out.indices.push_back(a);
            out.indices.push_back(b);
            out.indices.push_back(c);

            const float ax = out.positions[a * 3 + 0], ay = out.positions[a * 3 + 1], az = out.positions[a * 3 + 2];
            const float bx = out.positions[b * 3 + 0], by = out.positions[b * 3 + 1], bz = out.positions[b * 3 + 2];
            const float cx = out.positions[c * 3 + 0], cy = out.positions[c * 3 + 1], cz = out.positions[c * 3 + 2];
            const float ux = bx - ax, uy = by - ay, uz = bz - az;
            const float vx = cx - ax, vy = cy - ay, vz = cz - az;
            const float nx = uy * vz - uz * vy;
            const float ny = uz * vx - ux * vz;
            const float nz = ux * vy - uy * vx;

            for (uint32_t k : {a, b, c}) {
                out.normals[k * 3 + 0] += nx;
                out.normals[k * 3 + 1] += ny;
                out.normals[k * 3 + 2] += nz;
            }
        }

        for (int i = 0; i < n_nodes; ++i) {
            const size_t idx = (base_v + static_cast<size_t>(i)) * 3;
            const float nx = out.normals[idx + 0];
            const float ny = out.normals[idx + 1];
            const float nz = out.normals[idx + 2];
            const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (len > 1e-8f) {
                out.normals[idx + 0] = nx / len;
                out.normals[idx + 1] = ny / len;
                out.normals[idx + 2] = nz / len;
            } else {
                out.normals[idx + 2] = 1.0f;
            }
        }

        vertex_offset += static_cast<uint32_t>(n_nodes);
    }

    for (int eid = 1; eid <= emap.Extent(); ++eid) {
        const TopoDS_Edge& edge = TopoDS::Edge(emap.FindKey(eid));
        if (BRep_Tool::Degenerated(edge)) continue;
        BRepAdaptor_Curve crv(edge);
        const double f = crv.FirstParameter();
        const double l = crv.LastParameter();
        if (!std::isfinite(f) || !std::isfinite(l) || std::abs(l - f) < 1e-9) continue;
        const int steps = (crv.GetType() == GeomAbs_Line) ? 1 : 24;
        for (int s = 0; s < steps; ++s) {
            const double u0 = f + (l - f) * (static_cast<double>(s) / steps);
            const double u1 = f + (l - f) * (static_cast<double>(s + 1) / steps);
            const gp_Pnt p0 = crv.Value(u0);
            const gp_Pnt p1 = crv.Value(u1);
            out.edge_positions.push_back(static_cast<float>(p0.X()));
            out.edge_positions.push_back(static_cast<float>(p0.Y()));
            out.edge_positions.push_back(static_cast<float>(p0.Z()));
            out.edge_positions.push_back(static_cast<float>(p1.X()));
            out.edge_positions.push_back(static_cast<float>(p1.Y()));
            out.edge_positions.push_back(static_cast<float>(p1.Z()));
            out.edge_ids.push_back(static_cast<uint32_t>(eid));
            out.edge_ids.push_back(static_cast<uint32_t>(eid));
        }
    }

    return out;
#else
    (void)shape_handle;
    (void)linear_deflection;
    (void)angular_deflection;
    throw std::runtime_error("asm_kernel built without OpenCASCADE support");
#endif
}

std::pair<uint64_t, std::vector<FaceEvolutionEntry>> BRepKernelNative::cut_cylindrical_holes(
    uint64_t shape_handle,
    const std::vector<std::array<double, 3>>& origins_mm,
    const std::array<double, 3>& drill_dir,
    double diameter_mm,
    double depth_mm
) {
#ifdef ASM_KERNEL_HAS_OCCT
    auto it = impl_->shapes.find(shape_handle);
    if (it == impl_->shapes.end()) {
        throw std::runtime_error("Unknown shape handle");
    }
    const TopoDS_Shape& base = it->second;
    if (origins_mm.empty()) {
        throw std::invalid_argument("cut_cylindrical_holes requires at least one hole origin");
    }
    if (diameter_mm <= 0.0 || depth_mm <= 0.0) {
        throw std::invalid_argument("cut_cylindrical_holes requires positive diameter_mm and depth_mm");
    }
    const double dir_len = std::sqrt(
        drill_dir[0] * drill_dir[0] + drill_dir[1] * drill_dir[1] + drill_dir[2] * drill_dir[2]
    );
    if (dir_len <= 1e-12) {
        throw std::invalid_argument("cut_cylindrical_holes requires non-zero drill_dir");
    }
    TopTools_IndexedMapOfShape old_fmap;
    TopExp::MapShapes(base, TopAbs_FACE, old_fmap);

    BRep_Builder builder;
    TopoDS_Compound tools;
    builder.MakeCompound(tools);
    const gp_Dir dir(drill_dir[0] / dir_len, drill_dir[1] / dir_len, drill_dir[2] / dir_len);
    for (const auto& o : origins_mm) {
        gp_Ax2 ax(gp_Pnt(o[0], o[1], o[2]), dir);
        builder.Add(tools, BRepPrimAPI_MakeCylinder(ax, 0.5 * diameter_mm, depth_mm).Shape());
    }

    BRepAlgoAPI_Cut cut(base, tools);
    cut.Build();
    if (!cut.IsDone()) {
        throw std::runtime_error("OCCT BRepAlgoAPI_Cut failed");
    }
    TopoDS_Shape result = cut.Shape();
    TopTools_IndexedMapOfShape new_fmap;
    TopExp::MapShapes(result, TopAbs_FACE, new_fmap);

    std::vector<FaceEvolutionEntry> evolution;
    evolution.reserve(static_cast<size_t>(old_fmap.Extent()));
    for (int fid = 1; fid <= old_fmap.Extent(); ++fid) {
        const TopoDS_Shape& old_face = old_fmap.FindKey(fid);
        FaceEvolutionEntry entry;
        entry.old_face_id = fid;
        entry.deleted = cut.IsDeleted(old_face);
        for (const auto& m : cut.Modified(old_face)) {
            int nidx = new_fmap.FindIndex(m);
            if (nidx > 0) entry.modified_face_ids.push_back(nidx);
        }
        for (const auto& g : cut.Generated(old_face)) {
            int nidx = new_fmap.FindIndex(g);
            if (nidx > 0) entry.generated_face_ids.push_back(nidx);
        }
        evolution.push_back(std::move(entry));
    }

    const uint64_t new_handle = impl_->next_handle++;
    impl_->shapes.emplace(new_handle, std::move(result));
    return {new_handle, std::move(evolution)};
#else
    (void)shape_handle;
    (void)origins_mm;
    (void)drill_dir;
    (void)diameter_mm;
    (void)depth_mm;
    throw std::runtime_error("asm_kernel built without OpenCASCADE support");
#endif
}

void BRepKernelNative::release_shape(uint64_t shape_handle) {
#ifdef ASM_KERNEL_HAS_OCCT
    impl_->shapes.erase(shape_handle);
#else
    (void)shape_handle;
#endif
}

} // namespace asm_kernel
