#include "asm_kernel/l4a_chrono_dynamics.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#ifdef ASM_KERNEL_HAS_CHRONO
#include <chrono/core/ChMatrix.h>
#include <chrono/functions/ChFunction.h>
#include <chrono/physics/ChBody.h>
#include <chrono/physics/ChLinkBushing.h>
#include <chrono/physics/ChLinkMotorLinearPosition.h>
#include <chrono/physics/ChSystemNSC.h>
#endif

namespace asm_kernel {

#ifdef ASM_KERNEL_HAS_CHRONO
namespace {
// C2-continuous 5th-order minimum-jerk rest-to-rest trajectory: s(u) = stroke * (10u^3 - 15u^4 + 6u^5)
class MinJerkLinearFunction : public chrono::ChFunction {
public:
    MinJerkLinearFunction(double stroke_m, double move_time_s)
        : stroke_m_(stroke_m), move_time_s_(std::max(move_time_s, 1e-4)) {}

    MinJerkLinearFunction* Clone() const override { return new MinJerkLinearFunction(*this); }

    double GetVal(double t) const override {
        const double u = std::clamp(t / move_time_s_, 0.0, 1.0);
        return stroke_m_ * (10.0 * u * u * u - 15.0 * u * u * u * u + 6.0 * u * u * u * u * u);
    }

    double GetDer(double t) const override {
        if (t <= 0.0 || t >= move_time_s_) return 0.0;
        const double u = t / move_time_s_;
        return (stroke_m_ / move_time_s_) * (30.0 * u * u - 60.0 * u * u * u + 30.0 * u * u * u * u);
    }

    double GetDer2(double t) const override {
        if (t <= 0.0 || t >= move_time_s_) return 0.0;
        const double u = t / move_time_s_;
        return (stroke_m_ / (move_time_s_ * move_time_s_)) * (60.0 * u - 180.0 * u * u + 120.0 * u * u * u);
    }

private:
    double stroke_m_;
    double move_time_s_;
};
} // namespace
#endif

struct ChronoDynamicsNative::Impl {};

ChronoDynamicsNative::ChronoDynamicsNative() : impl_(std::make_unique<Impl>()) {}
ChronoDynamicsNative::~ChronoDynamicsNative() = default;

bool ChronoDynamicsNative::has_chrono_support() noexcept {
#ifdef ASM_KERNEL_HAS_CHRONO
    return true;
#else
    return false;
#endif
}

std::vector<ChronoTimeSample> ChronoDynamicsNative::simulate_bushing_gantry(
    double moving_mass_kg,
    const std::array<double, 3>& inertia_diag_kg_m2,
    const std::array<double, 3>& com_world_mm,
    const std::vector<ChronoBushingPortSpec>& bushing_supports,
    double stroke_mm,
    double move_time_s,
    double effective_lead_mm,
    double dt_s
) {
#ifdef ASM_KERNEL_HAS_CHRONO
    using namespace chrono;
    ChSystemNSC sys;
    sys.SetGravitationalAcceleration(ChVector3d(0.0, 0.0, -9.80665));

    // Grounded frame body (meters in SI Chrono)
    auto ground = chrono_types::make_shared<ChBody>();
    ground->SetFixed(true);
    sys.AddBody(ground);

    // Moving body with exact OCCT-extracted mass & inertia tensor
    auto body = chrono_types::make_shared<ChBody>();
    body->SetMass(moving_mass_kg);
    body->SetInertiaXX(ChVector3d(inertia_diag_kg_m2[0], inertia_diag_kg_m2[1], inertia_diag_kg_m2[2]));
    const ChVector3d init_pos(com_world_mm[0] * 1e-3, com_world_mm[1] * 1e-3, com_world_mm[2] * 1e-3);
    body->SetPos(init_pos);
    sys.AddBody(body);

    // Compile every redundant Port (K_6x6, C_6x6) into a true 6-DOF ChLinkBushing!
    std::vector<std::pair<std::string, std::shared_ptr<ChLinkBushing>>> bushings;
    for (const auto& sup : bushing_supports) {
        ChMatrixNM<double, 6, 6> K = ChMatrixNM<double, 6, 6>::Zero();
        ChMatrixNM<double, 6, 6> R = ChMatrixNM<double, 6, 6>::Zero();
        // Convert [N/mm -> N/m] (*1e3) and [N*mm/rad -> N*m/rad] (*1e-3)
        for (int i = 0; i < 3; ++i) {
            K(i, i) = sup.k_diag[i] * 1e3;
            R(i, i) = sup.c_diag[i] * 1e3;
        }
        for (int i = 3; i < 6; ++i) {
            K(i, i) = sup.k_diag[i] * 1e-3;
            R(i, i) = sup.c_diag[i] * 1e-3;
        }
        auto bush = chrono_types::make_shared<ChLinkBushing>(ChLinkBushing::Mount);
        ChFrame<> frame(
            ChVector3d(sup.world_pos_mm[0] * 1e-3, sup.world_pos_mm[1] * 1e-3, sup.world_pos_mm[2] * 1e-3),
            ChQuaternion<>(sup.world_quat_xyzw[3], sup.world_quat_xyzw[0], sup.world_quat_xyzw[1], sup.world_quat_xyzw[2])
        );
        bush->Initialize(body, ground, frame, K, R);
        sys.AddLink(bush);
        bushings.emplace_back(sup.support_id, bush);
    }

    // Linear drive actuator motor along X with FREE guide constraint so ChLinkBushing carries transverse/tilt loads!
    auto motor = chrono_types::make_shared<ChLinkMotorLinearPosition>();
    motor->SetGuideConstraint(ChLinkMotorLinear::GuideConstraint::FREE);
    motor->Initialize(body, ground, ChFrame<>(init_pos, QUNIT));
    auto fn = chrono_types::make_shared<MinJerkLinearFunction>(stroke_mm * 1e-3, move_time_s);
    motor->SetMotionFunction(fn);
    sys.AddLink(motor);

    const double lead_m = effective_lead_mm * 1e-3;
    std::vector<ChronoTimeSample> samples;
    const int steps = std::max(2, static_cast<int>(std::ceil(move_time_s / std::max(dt_s, 1e-4))));
    for (int i = 0; i <= steps; ++i) {
        sys.DoStepDynamics(dt_s);
        ChronoTimeSample s;
        s.time_s = sys.GetChTime();
        const ChVector3d cur_p = body->GetPos();
        const ChVector3d rot_vec = body->GetRot().GetRotVec();
        s.stroke_mm = (cur_p.x() - init_pos.x()) * 1e3;
        s.com_deflection_mm = {0.0, (cur_p.y() - init_pos.y()) * 1e3, (cur_p.z() - init_pos.z()) * 1e3};
        s.com_tilt_mrad = {rot_vec.x() * 1e3, rot_vec.y() * 1e3, rot_vec.z() * 1e3};
        const double axial_force_n = motor->GetMotorForce();
        s.motor_torque_nm = axial_force_n * (lead_m / (2.0 * 3.141592653589793));

        for (const auto& [sid, bush] : bushings) {
            const ChWrenchd wr = bush->GetReaction2Wrench();
            ChronoSupportReactionSample r;
            r.support_id = sid;
            r.reaction_force_n = {wr.force.x(), wr.force.y(), wr.force.z()};
            r.reaction_moment_nm = {wr.torque.x(), wr.torque.y(), wr.torque.z()};
            s.reactions.push_back(std::move(r));
        }
        samples.push_back(std::move(s));
    }
    return samples;
#else
    (void)moving_mass_kg;
    (void)inertia_diag_kg_m2;
    (void)com_world_mm;
    (void)bushing_supports;
    (void)stroke_mm;
    (void)move_time_s;
    (void)effective_lead_mm;
    (void)dt_s;
    throw std::runtime_error("asm_kernel built without Project Chrono support");
#endif
}

} // namespace asm_kernel
