#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace asm_kernel {

struct ChronoBushingPortSpec {
    std::string support_id;
    std::array<double, 3> world_pos_mm{0.0, 0.0, 0.0};
    std::array<double, 4> world_quat_xyzw{0.0, 0.0, 0.0, 1.0};
    // Diagonal 6-DOF stiffness [N/mm, N*mm/rad] & damping [N*s/mm, N*mm*s/rad]
    std::array<double, 6> k_diag{3.5e5, 3.5e5, 0.0, 2.0e8, 2.0e8, 1.5e8};
    std::array<double, 6> c_diag{700.0, 700.0, 0.0, 4.0e5, 4.0e5, 3.0e5};
    double friction_mu = 0.015;
};

struct ChronoSupportReactionSample {
    std::string support_id;
    std::array<double, 3> reaction_force_n{0.0, 0.0, 0.0};
    std::array<double, 3> reaction_moment_nm{0.0, 0.0, 0.0};
};

struct ChronoTimeSample {
    double time_s = 0.0;
    double stroke_mm = 0.0;
    double motor_torque_nm = 0.0;
    std::array<double, 3> com_deflection_mm{0.0, 0.0, 0.0};
    std::array<double, 3> com_tilt_mrad{0.0, 0.0, 0.0};
    std::vector<ChronoSupportReactionSample> reactions;
};

// Native C++20 Project Chrono (Chrono::Cascade + ChSystemNSC + ChLinkBushing) L4-A solver (BSD-3-Clause).
class ChronoDynamicsNative {
public:
    ChronoDynamicsNative();
    ~ChronoDynamicsNative();

    std::vector<ChronoTimeSample> simulate_bushing_gantry(
        double moving_mass_kg,
        const std::array<double, 3>& inertia_diag_kg_m2,
        const std::array<double, 3>& com_world_mm,
        const std::vector<ChronoBushingPortSpec>& bushing_supports,
        double stroke_mm,
        double move_time_s,
        double effective_lead_mm,
        double dt_s = 0.005
    );

    static bool has_chrono_support() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace asm_kernel
