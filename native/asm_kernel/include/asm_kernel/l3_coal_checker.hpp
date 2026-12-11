#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace asm_kernel {

struct BroadphaseHit {
    std::string instance_a_id;
    std::string instance_b_id;
    bool colliding = false;
    double distance_mm = 0.0;
};

class CoalCheckerNative {
public:
    CoalCheckerNative();
    ~CoalCheckerNative();

    void register_mesh(
        const std::string& definition_id,
        const std::vector<float>& positions,
        const std::vector<uint32_t>& indices
    );

    std::vector<BroadphaseHit> check_pair_distances(
        const std::vector<std::string>& instance_ids,
        const std::vector<std::string>& definition_ids,
        const std::vector<std::array<double, 3>>& translations_mm,
        const std::vector<std::array<double, 4>>& quaternions_xyzw,
        double clearance_eps_mm = 0.25
    ) const;

    static bool has_coal_support() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace asm_kernel
