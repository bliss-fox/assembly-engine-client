#include "asm_kernel/l3_coal_checker.hpp"

#include <stdexcept>
#include <unordered_map>

#ifdef ASM_KERNEL_HAS_COAL
#include <coal/BVH/BVH_model.h>
#include <coal/collision.h>
#include <coal/distance.h>
#include <coal/math/transform.h>
#endif

namespace asm_kernel {

struct CoalCheckerNative::Impl {
#ifdef ASM_KERNEL_HAS_COAL
    std::unordered_map<std::string, std::shared_ptr<coal::BVHModel<coal::OBBRSS>>> models;
#endif
};

CoalCheckerNative::CoalCheckerNative() : impl_(std::make_unique<Impl>()) {}
CoalCheckerNative::~CoalCheckerNative() = default;

bool CoalCheckerNative::has_coal_support() noexcept {
#ifdef ASM_KERNEL_HAS_COAL
    return true;
#else
    return false;
#endif
}

void CoalCheckerNative::register_mesh(
    const std::string& definition_id,
    const std::vector<float>& positions,
    const std::vector<uint32_t>& indices
) {
#ifdef ASM_KERNEL_HAS_COAL
    auto model = std::make_shared<coal::BVHModel<coal::OBBRSS>>();
    const size_t nv = positions.size() / 3;
    const size_t nt = indices.size() / 3;
    std::vector<coal::Vec3s> verts(nv);
    for (size_t i = 0; i < nv; ++i) {
        verts[i] = coal::Vec3s(positions[3 * i], positions[3 * i + 1], positions[3 * i + 2]);
    }
    std::vector<coal::Triangle> tris(nt);
    for (size_t t = 0; t < nt; ++t) {
        tris[t] = coal::Triangle(indices[3 * t], indices[3 * t + 1], indices[3 * t + 2]);
    }
    model->beginModel(nt, nv);
    model->addSubModel(verts, tris);
    model->endModel();
    impl_->models[definition_id] = std::move(model);
#else
    (void)definition_id;
    (void)positions;
    (void)indices;
    throw std::runtime_error("asm_kernel built without Coal (HPP-FCL) support");
#endif
}

std::vector<BroadphaseHit> CoalCheckerNative::check_pair_distances(
    const std::vector<std::string>& instance_ids,
    const std::vector<std::string>& definition_ids,
    const std::vector<std::array<double, 3>>& translations_mm,
    const std::vector<std::array<double, 4>>& quaternions_xyzw,
    double clearance_eps_mm
) const {
#ifdef ASM_KERNEL_HAS_COAL
    std::vector<BroadphaseHit> hits;
    const size_t n = instance_ids.size();
    std::vector<coal::Transform3s> tfs(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& q = quaternions_xyzw[i];
        coal::Quatf quat(q[3], q[0], q[1], q[2]);
        tfs[i] = coal::Transform3s(
            quat.toRotationMatrix(),
            coal::Vec3s(translations_mm[i][0], translations_mm[i][1], translations_mm[i][2])
        );
    }

    coal::CollisionRequest col_req;
    coal::DistanceRequest dist_req;
    for (size_t i = 0; i < n; ++i) {
        auto it_a = impl_->models.find(definition_ids[i]);
        if (it_a == impl_->models.end()) continue;
        for (size_t j = i + 1; j < n; ++j) {
            auto it_b = impl_->models.find(definition_ids[j]);
            if (it_b == impl_->models.end()) continue;

            coal::CollisionResult col_res;
            coal::collide(it_a->second.get(), tfs[i], it_b->second.get(), tfs[j], col_req, col_res);
            if (col_res.isCollision()) {
                hits.push_back({instance_ids[i], instance_ids[j], true, 0.0});
                continue;
            }
            coal::DistanceResult dist_res;
            const double d = coal::distance(
                it_a->second.get(), tfs[i], it_b->second.get(), tfs[j], dist_req, dist_res
            );
            if (d <= clearance_eps_mm) {
                hits.push_back({instance_ids[i], instance_ids[j], false, d});
            }
        }
    }
    return hits;
#else
    (void)instance_ids;
    (void)definition_ids;
    (void)translations_mm;
    (void)quaternions_xyzw;
    (void)clearance_eps_mm;
    throw std::runtime_error("asm_kernel built without Coal (HPP-FCL) support");
#endif
}

} // namespace asm_kernel
