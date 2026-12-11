#pragma once

#include "asm_kernel/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace asm_kernel {

class BRepKernelNative {
public:
    BRepKernelNative();
    ~BRepKernelNative();

    uint64_t import_step(const std::string& step_path);
    void export_step_ap242(uint64_t shape_handle, const std::string& output_path) const;

    BRepMassProperties compute_mass_properties(uint64_t shape_handle) const;
    PickingMeshData tessellate_with_topology_ids(
        uint64_t shape_handle,
        double linear_deflection = 0.18,
        double angular_deflection = 0.35
    ) const;

    // Boolean cut with exact OCCT Modified()/Generated()/IsDeleted() evolution tracking
    std::pair<uint64_t, std::vector<FaceEvolutionEntry>> cut_cylindrical_holes(
        uint64_t shape_handle,
        const std::vector<std::array<double, 3>>& origins_mm,
        const std::array<double, 3>& drill_dir,
        double diameter_mm,
        double depth_mm
    );

    void release_shape(uint64_t shape_handle);
    static bool has_occt_support() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace asm_kernel
