#pragma once

#include <cstdint>
#include <vector>

namespace asm_kernel {

struct ConflictDiagnostic {
    int32_t conflict_index = 0;
    double residual_mm = 0.0;
    std::vector<int32_t> involved_row_indices;
};

struct SvdReductionOutput {
    int32_t total_variables = 0;
    int32_t total_equations = 0;
    int32_t numerical_rank = 0;
    int32_t actual_dof = 0;
    std::vector<int32_t> independent_rows;
    std::vector<int32_t> virtual_redundant_rows;
    std::vector<ConflictDiagnostic> overconstraint_conflicts;
    std::vector<double> singular_values;
};

// Column-Pivoted QR + JacobiSVD rank-revealing virtual constraint reducer (Eigen3 MPL-2.0).
bool has_eigen_support() noexcept;

SvdReductionOutput reduce_jacobian_eigen(
    const std::vector<double>& jacobian_row_major,
    int32_t rows,
    int32_t cols,
    const std::vector<double>& residuals,
    double rank_rtol = 1e-6,
    double consistency_tol_mm = 0.05
);

} // namespace asm_kernel
