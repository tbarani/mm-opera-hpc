/*!
 * \file   AndersonAcceleration.hxx
 * \brief  Type-II Anderson acceleration for small fixed-size fixed-point
 *         problems with rank-deficiency safeguards.
 * \date   02/12/2026
 */

#ifndef LIB_MM_OPERA_HPC_ANDERSONACCELERATION_HXX
#define LIB_MM_OPERA_HPC_ANDERSONACCELERATION_HXX

#include <array>
#include <cmath>
#include <cstddef>
#include <deque>
#include "MM_OPERA_HPC/Config.hxx"

namespace mm_opera_hpc {

  /*!
   * \brief Type-II Anderson acceleration for a fixed-point iteration
   * \f$x_{k+1} = g(x_k)\f$ in \f$\mathbb{R}^N\f$.
   *
   * Given the current iterate \f$x_k\f$ and the fixed-point map evaluation
   * \f$g_k = g(x_k)\f$ with residual \f$f_k = g_k - x_k\f$, this class
   * minimizes \f$\|f_k - \Delta F_k \gamma\|_2\f$ over the most recent
   * linearly independent residual differences using a column-normalized
   * two-pass Modified Gram-Schmidt QR decomposition (ordered from newest to
   * oldest). Nearly collinear columns whose orthogonalized sine falls below
   * \c drop_tolerance are skipped, ensuring numerical stability even when the
   * residual evolves in a lower-dimensional subspace or when the history depth
   * exceeds \c N.
   *
   * \tparam N: dimension of the unknown vector
   * \tparam Real: floating-point scalar type
   */
  template <std::size_t N, typename Real = mfem_mgis::real>
  struct AndersonAcceleration {
    static_assert(N > 0, "AndersonAcceleration dimension N must be positive");

    //! \brief fixed-size vector type
    using Vector = std::array<Real, N>;

    /*!
     * \brief constructor
     * \param[in] order: maximum number of previous difference pairs stored
     *                   (\c 0 disables Anderson acceleration and falls back to
     *                   damped fixed-point iteration)
     * \param[in] beta: damping (mixing) parameter in \f$(0, 1]\f$
     * \param[in] drop_tol: orthogonalization sine threshold in \f$[0, 1)\f$
     *                      below which a candidate difference column is
     *                      considered linearly dependent and skipped
     */
    explicit AndersonAcceleration(
        const std::size_t order = N,
        const Real beta = Real{1},
        const Real drop_tol = Real{1e-6}) noexcept
        : max_order(order), damping(beta), drop_tolerance(drop_tol) {}

    //! \brief clear the stored iteration history
    void reset() noexcept {
      this->has_previous = false;
      this->dx_history.clear();
      this->df_history.clear();
    }

    //! \brief return the number of difference pairs currently stored
    [[nodiscard]] std::size_t historySize() const noexcept {
      return this->df_history.size();
    }

    /*!
     * \brief compute the next iterate from the current iterate \p x and the
     *        fixed-point evaluation \p g = g(x)
     * \param[in] x: current iterate \f$x_k\f$
     * \param[in] g: fixed-point evaluation \f$g(x_k)\f$
     * \return next iterate \f$x_{k+1}\f$
     */
    [[nodiscard]] Vector computeNextIterate(const Vector &x,
                                            const Vector &g) noexcept {
      Vector f{};
      for (std::size_t i = 0; i != N; ++i) {
        f[i] = g[i] - x[i];
      }

      const auto damped_picard = [&]() noexcept {
        Vector x_next{};
        for (std::size_t i = 0; i != N; ++i) {
          x_next[i] = x[i] + this->damping * f[i];
        }
        return x_next;
      };

      if (this->max_order == 0) {
        return damped_picard();
      }

      if (!this->has_previous) {
        this->x_prev = x;
        this->f_prev = f;
        this->has_previous = true;
        return damped_picard();
      }

      Vector dx{};
      Vector df{};
      for (std::size_t i = 0; i != N; ++i) {
        dx[i] = x[i] - this->x_prev[i];
        df[i] = f[i] - this->f_prev[i];
      }
      this->x_prev = x;
      this->f_prev = f;

      const auto df_norm = norm(df);
      if (df_norm > Real{0} && std::isfinite(df_norm)) {
        if (this->df_history.size() == this->max_order) {
          this->dx_history.pop_front();
          this->df_history.pop_front();
        }
        this->dx_history.push_back(dx);
        this->df_history.push_back(df);
      }

      const auto n_hist = this->df_history.size();
      if (n_hist == 0) {
        return damped_picard();
      }

      // Build column-normalized QR factorization from newest to oldest columns
      std::array<Vector, N> Q{};
      std::array<std::array<Real, N>, N> R{};
      std::array<std::size_t, N> selected_indices{};
      std::array<Real, N> selected_norms{};
      std::size_t p = 0;

      for (std::size_t rev = 0; rev != n_hist && p != N; ++rev) {
        const auto idx = n_hist - 1 - rev;
        const auto &df_col = this->df_history[idx];
        const auto col_norm = norm(df_col);
        if (!(col_norm > Real{0}) || !std::isfinite(col_norm)) {
          continue;
        }
        Vector v{};
        for (std::size_t i = 0; i != N; ++i) {
          v[i] = df_col[i] / col_norm;
        }
        std::array<Real, N> r_col{};
        // Two-pass Modified Gram-Schmidt for orthogonality to machine precision
        for (int pass = 0; pass != 2; ++pass) {
          for (std::size_t row = 0; row != p; ++row) {
            const auto proj = dot(Q[row], v);
            r_col[row] += proj;
            for (std::size_t i = 0; i != N; ++i) {
              v[i] -= proj * Q[row][i];
            }
          }
        }
        const auto v_norm = norm(v);
        if (!(v_norm > this->drop_tolerance) || !std::isfinite(v_norm)) {
          continue;
        }
        for (std::size_t i = 0; i != N; ++i) {
          Q[p][i] = v[i] / v_norm;
        }
        for (std::size_t row = 0; row != p; ++row) {
          R[row][p] = r_col[row];
        }
        R[p][p] = v_norm;
        selected_indices[p] = idx;
        selected_norms[p] = col_norm;
        ++p;
      }

      if (p == 0) {
        return damped_picard();
      }

      // Back-substitution for R * gamma_hat = Q^T * f
      std::array<Real, N> gamma_hat{};
      for (std::size_t rev = 0; rev != p; ++rev) {
        const auto row = p - 1 - rev;
        auto sum = dot(Q[row], f);
        for (std::size_t col = row + 1; col != p; ++col) {
          sum -= R[row][col] * gamma_hat[col];
        }
        gamma_hat[row] = sum / R[row][row];
      }

      // Combine iterates: x_bar = x - dX * gamma, f_bar = f - dF * gamma,
      // x_next = x_bar + beta * f_bar
      Vector x_bar = x;
      Vector f_bar = f;
      for (std::size_t col = 0; col != p; ++col) {
        const auto idx = selected_indices[col];
        const auto gamma_c = gamma_hat[col] / selected_norms[col];
        for (std::size_t i = 0; i != N; ++i) {
          x_bar[i] -= gamma_c * this->dx_history[idx][i];
          f_bar[i] -= gamma_c * this->df_history[idx][i];
        }
      }

      Vector x_next{};
      for (std::size_t i = 0; i != N; ++i) {
        x_next[i] = x_bar[i] + this->damping * f_bar[i];
        if (!std::isfinite(x_next[i])) {
          this->reset();
          return damped_picard();
        }
      }
      return x_next;
    }

   private:
    [[nodiscard]] static Real dot(const Vector &a, const Vector &b) noexcept {
      Real sum = Real{0};
      for (std::size_t i = 0; i != N; ++i) {
        sum += a[i] * b[i];
      }
      return sum;
    }

    [[nodiscard]] static Real norm(const Vector &v) noexcept {
      Real max_abs = Real{0};
      for (const auto val : v) {
        const auto a = std::abs(val);
        if (a > max_abs) {
          max_abs = a;
        }
      }
      if (max_abs == Real{0}) {
        return Real{0};
      }
      Real sum = Real{0};
      for (const auto val : v) {
        const auto s = val / max_abs;
        sum += s * s;
      }
      return max_abs * std::sqrt(sum);
    }

    std::size_t max_order;
    Real damping;
    Real drop_tolerance;
    bool has_previous = false;
    Vector x_prev{};
    Vector f_prev{};
    std::deque<Vector> dx_history;
    std::deque<Vector> df_history;
  };

}  // end of namespace mm_opera_hpc

#endif /* LIB_MM_OPERA_HPC_ANDERSONACCELERATION_HXX */
