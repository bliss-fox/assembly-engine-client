#include "asm_kernel/l2_svd_reducer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

#ifdef ASM_KERNEL_HAS_EIGEN
#include <Eigen/Dense>
#endif

namespace asm_kernel {

bool has_eigen_support() noexcept {
#ifdef ASM_KERNEL_HAS_EIGEN
    return true;
#else
    return false;
#endif
}

SvdReductionOutput reduce_jacobian_eigen(
    const std::vector<double>& jacobian_row_major,
    int32_t rows,
    int32_t cols,
    const std::vector<double>& residuals,
    double rank_rtol,
    double consistency_tol_mm
) {
    SvdReductionOutput out;
    out.total_equations = rows;
    out.total_variables = cols;
    if (rows == 0 || cols == 0) {
        out.actual_dof = cols;
        return out;
    }
    if (static_cast<int64_t>(jacobian_row_major.size()) != static_cast<int64_t>(rows) * cols) {
        throw std::invalid_argument("Jacobian buffer size mismatch");
    }
    if (static_cast<int32_t>(residuals.size()) != rows) {
        throw std::invalid_argument("Residual vector size mismatch");
    }

#ifdef ASM_KERNEL_HAS_EIGEN
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> J(
        jacobian_row_major.data(), rows, cols
    );
    Eigen::Map<const Eigen::VectorXd> g(residuals.data(), rows);

    // 1. Full JacobiSVD for numerical rank, left nullspace U[:, rank:], and singular spectrum
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(J, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::VectorXd& s = svd.singularValues();
    out.singular_values.assign(s.data(), s.data() + s.size());

    const double sigma_max = (s.size() > 0) ? s(0) : 0.0;
    const double tol = std::max(sigma_max, 1.0) * rank_rtol;
    int32_t rank = 0;
    for (Eigen::Index i = 0; i < s.size(); ++i) {
        if (s(i) > tol) ++rank;
    }
    out.numerical_rank = rank;
    out.actual_dof = std::max(0, cols - rank);

    // 2. Column-Pivoted Householder QR on J^T to select numerically stable independent rows
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(J.transpose());
    const auto& perm = qr.colsPermutation().indices();
    out.independent_rows.reserve(static_cast<size_t>(rank));
    for (int32_t i = 0; i < rank; ++i) {
        out.independent_rows.push_back(static_cast<int32_t>(perm(i)));
    }
    std::sort(out.independent_rows.begin(), out.independent_rows.end());

    // 3. Project residual onto left nullspace U[:, rank:] to separate virtual constraints vs conflicts
    std::unordered_set<int32_t> conflict_rows;
    if (rows > rank) {
        const Eigen::MatrixXd U_null = svd.matrixU().rightCols(rows - rank);
        const Eigen::VectorXd proj = U_null.transpose() * g;
        for (Eigen::Index k = 0; k < proj.size(); ++k) {
            const double mag = std::abs(proj(k));
            if (mag > consistency_tol_mm) {
                const Eigen::VectorXd col = U_null.col(k);
                const double max_w = col.cwiseAbs().maxCoeff();
                ConflictDiagnostic diag;
                diag.conflict_index = static_cast<int32_t>(out.overconstraint_conflicts.size() + 1);
                diag.residual_mm = mag;
                for (int32_t r = 0; r < rows; ++r) {
                    if (std::abs(col(r)) >= 0.12 * max_w) {
                        diag.involved_row_indices.push_back(r);
                        conflict_rows.insert(r);
                    }
                }
                out.overconstraint_conflicts.push_back(std::move(diag));
            }
        }
        for (int32_t i = rank; i < rows; ++i) {
            const int32_t r_idx = static_cast<int32_t>(perm(i));
            if (conflict_rows.find(r_idx) == conflict_rows.end()) {
                out.virtual_redundant_rows.push_back(r_idx);
            }
        }
        std::sort(out.virtual_redundant_rows.begin(), out.virtual_redundant_rows.end());
    }
    return out;
#else
    (void)rank_rtol;
    (void)consistency_tol_mm;
    throw std::runtime_error("asm_kernel built without Eigen3 support");
#endif
}

} // namespace asm_kernel
