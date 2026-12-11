#include "asm_kernel/brep_kernel.hpp"
#include "asm_kernel/l2_svd_reducer.hpp"
#include "asm_kernel/l3_coal_checker.hpp"
#include "asm_kernel/l4a_chrono_dynamics.hpp"
#include "asm_kernel/ondsel_extensions.hpp"
#include "asm_kernel/shm_writer.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace asm_kernel;

NB_MODULE(asm_kernel, m) {
    m.doc() = "C++20 Assembly Engine Native Microkernel (OCCT 7.9 + Zero-Copy Windows SHM)";

    nb::class_<PickingMeshData>(m, "PickingMeshData")
        .def(nb::init<>())
        .def_rw("positions", &PickingMeshData::positions)
        .def_rw("normals", &PickingMeshData::normals)
        .def_rw("face_ids", &PickingMeshData::face_ids)
        .def_rw("indices", &PickingMeshData::indices)
        .def_rw("edge_positions", &PickingMeshData::edge_positions)
        .def_rw("edge_ids", &PickingMeshData::edge_ids);

    nb::class_<InstancePoseRecord>(m, "InstancePoseRecord")
        .def(nb::init<>())
        .def_rw("instance_id", &InstancePoseRecord::instance_id)
        .def_rw("flags", &InstancePoseRecord::flags)
        .def_rw("translation_mm", &InstancePoseRecord::translation_mm)
        .def_rw("quaternion_xyzw", &InstancePoseRecord::quaternion_xyzw);

    nb::class_<FaceEvolutionEntry>(m, "FaceEvolutionEntry")
        .def_ro("old_face_id", &FaceEvolutionEntry::old_face_id)
        .def_ro("modified_face_ids", &FaceEvolutionEntry::modified_face_ids)
        .def_ro("generated_face_ids", &FaceEvolutionEntry::generated_face_ids)
        .def_ro("deleted", &FaceEvolutionEntry::deleted);

    nb::class_<BRepMassProperties>(m, "BRepMassProperties")
        .def_ro("volume_mm3", &BRepMassProperties::volume_mm3)
        .def_ro("center_of_mass_mm", &BRepMassProperties::center_of_mass_mm)
        .def_ro("bbox_min_mm", &BRepMassProperties::bbox_min_mm)
        .def_ro("bbox_max_mm", &BRepMassProperties::bbox_max_mm)
        .def_ro("face_count", &BRepMassProperties::face_count)
        .def_ro("edge_count", &BRepMassProperties::edge_count);

    nb::class_<ShmWriter>(m, "ShmWriter")
        .def(nb::init<std::string, size_t>(), nb::arg("tag_name"), nb::arg("capacity_bytes"))
        .def("publish_meshes", &ShmWriter::publish_meshes, nb::arg("meshes"), nb::arg("revision"), nb::call_guard<nb::gil_scoped_release>())
        .def("publish_poses", &ShmWriter::publish_poses, nb::arg("poses"), nb::arg("revision"), nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("tag_name", &ShmWriter::tag_name)
        .def_prop_ro("capacity_bytes", &ShmWriter::capacity_bytes);

    nb::class_<BRepKernelNative>(m, "BRepKernelNative")
        .def(nb::init<>())
        .def("import_step", &BRepKernelNative::import_step, nb::arg("step_path"), nb::call_guard<nb::gil_scoped_release>())
        .def("export_step_ap242", &BRepKernelNative::export_step_ap242, nb::arg("shape_handle"), nb::arg("output_path"), nb::call_guard<nb::gil_scoped_release>())
        .def("compute_mass_properties", &BRepKernelNative::compute_mass_properties, nb::arg("shape_handle"), nb::call_guard<nb::gil_scoped_release>())
        .def(
            "tessellate_with_topology_ids",
            &BRepKernelNative::tessellate_with_topology_ids,
            nb::arg("shape_handle"),
            nb::arg("linear_deflection") = 0.18,
            nb::arg("angular_deflection") = 0.35,
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def(
            "cut_cylindrical_holes",
            &BRepKernelNative::cut_cylindrical_holes,
            nb::arg("shape_handle"),
            nb::arg("origins_mm"),
            nb::arg("drill_dir"),
            nb::arg("diameter_mm"),
            nb::arg("depth_mm"),
            nb::call_guard<nb::gil_scoped_release>()
        )
        .def("release_shape", &BRepKernelNative::release_shape, nb::arg("shape_handle"))
        .def_static("has_occt_support", &BRepKernelNative::has_occt_support);

    nb::class_<ConflictDiagnostic>(m, "ConflictDiagnostic")
        .def_ro("conflict_index", &ConflictDiagnostic::conflict_index)
        .def_ro("residual_mm", &ConflictDiagnostic::residual_mm)
        .def_ro("involved_row_indices", &ConflictDiagnostic::involved_row_indices);

    nb::class_<SvdReductionOutput>(m, "SvdReductionOutput")
        .def_ro("total_variables", &SvdReductionOutput::total_variables)
        .def_ro("total_equations", &SvdReductionOutput::total_equations)
        .def_ro("numerical_rank", &SvdReductionOutput::numerical_rank)
        .def_ro("actual_dof", &SvdReductionOutput::actual_dof)
        .def_ro("independent_rows", &SvdReductionOutput::independent_rows)
        .def_ro("virtual_redundant_rows", &SvdReductionOutput::virtual_redundant_rows)
        .def_ro("overconstraint_conflicts", &SvdReductionOutput::overconstraint_conflicts)
        .def_ro("singular_values", &SvdReductionOutput::singular_values);

    m.def("has_eigen_support", &has_eigen_support);
    m.def(
        "reduce_jacobian_eigen",
        &reduce_jacobian_eigen,
        nb::arg("jacobian_row_major"),
        nb::arg("rows"),
        nb::arg("cols"),
        nb::arg("residuals"),
        nb::arg("rank_rtol") = 1e-6,
        nb::arg("consistency_tol_mm") = 0.05,
        nb::call_guard<nb::gil_scoped_release>()
    );

    nb::class_<BroadphaseHit>(m, "BroadphaseHit")
        .def_ro("instance_a_id", &BroadphaseHit::instance_a_id)
        .def_ro("instance_b_id", &BroadphaseHit::instance_b_id)
        .def_ro("colliding", &BroadphaseHit::colliding)
        .def_ro("distance_mm", &BroadphaseHit::distance_mm);

    nb::class_<CoalCheckerNative>(m, "CoalCheckerNative")
        .def(nb::init<>())
        .def("register_mesh", &CoalCheckerNative::register_mesh, nb::call_guard<nb::gil_scoped_release>())
        .def("check_pair_distances", &CoalCheckerNative::check_pair_distances, nb::call_guard<nb::gil_scoped_release>())
        .def_static("has_coal_support", &CoalCheckerNative::has_coal_support);

    nb::class_<ChronoBushingPortSpec>(m, "ChronoBushingPortSpec")
        .def(nb::init<>())
        .def_rw("support_id", &ChronoBushingPortSpec::support_id)
        .def_rw("world_pos_mm", &ChronoBushingPortSpec::world_pos_mm)
        .def_rw("world_quat_xyzw", &ChronoBushingPortSpec::world_quat_xyzw)
        .def_rw("k_diag", &ChronoBushingPortSpec::k_diag)
        .def_rw("c_diag", &ChronoBushingPortSpec::c_diag)
        .def_rw("friction_mu", &ChronoBushingPortSpec::friction_mu);

    nb::class_<ChronoSupportReactionSample>(m, "ChronoSupportReactionSample")
        .def_ro("support_id", &ChronoSupportReactionSample::support_id)
        .def_ro("reaction_force_n", &ChronoSupportReactionSample::reaction_force_n)
        .def_ro("reaction_moment_nm", &ChronoSupportReactionSample::reaction_moment_nm);

    nb::class_<ChronoTimeSample>(m, "ChronoTimeSample")
        .def_ro("time_s", &ChronoTimeSample::time_s)
        .def_ro("stroke_mm", &ChronoTimeSample::stroke_mm)
        .def_ro("motor_torque_nm", &ChronoTimeSample::motor_torque_nm)
        .def_ro("com_deflection_mm", &ChronoTimeSample::com_deflection_mm)
        .def_ro("com_tilt_mrad", &ChronoTimeSample::com_tilt_mrad)
        .def_ro("reactions", &ChronoTimeSample::reactions);

    nb::class_<ChronoDynamicsNative>(m, "ChronoDynamicsNative")
        .def(nb::init<>())
        .def("simulate_bushing_gantry", &ChronoDynamicsNative::simulate_bushing_gantry, nb::call_guard<nb::gil_scoped_release>())
        .def_static("has_chrono_support", &ChronoDynamicsNative::has_chrono_support);
}
