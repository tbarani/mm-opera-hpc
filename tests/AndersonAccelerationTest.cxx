/*!
 * \file   AndersonAccelerationTest.cxx
 * \brief  Unit tests for mm_opera_hpc::AndersonAcceleration
 * \date   02/12/2026
 */

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include "MM_OPERA_HPC/AndersonAcceleration.hxx"

namespace {

  using Vec2 = std::array<double, 2u>;

  double norm2(const Vec2 &v) {
    return std::hypot(v[0], v[1]);
  }

  bool expect(const bool cond, const char *msg) {
    if (!cond) {
      std::cerr << "FAIL: " << msg << std::endl;
      return false;
    }
    return true;
  }

  // Test 1: Anisotropic 2D linear system with soft tangent vs stiff
  // preconditioner (mimicking viscoplastic softening). Anderson(m >= 2)
  // should converge to machine precision in 3 evaluations (x0 -> x1 -> x2 -> x3).
  bool testLinearAnisotropic() {
    // True system: A * x = b, with A anisotropic and ~10x softer than M
    const auto residual = [](const Vec2 &x) -> Vec2 {
      const double s0 = 18.0 * (x[0] - 0.97) + 7.5 * (x[1] - 0.94);
      const double s1 = 7.5 * (x[0] - 0.97) + 12.0 * (x[1] - 0.94);
      return {s0, s1};
    };
    // Stiff isotropic elastic preconditioner M^{-1}
    const auto g_map = [&](const Vec2 &x) -> Vec2 {
      const auto s = residual(x);
      return {x[0] - (0.008 * s[0] - 0.002 * s[1]),
              x[1] - (-0.002 * s[0] + 0.008 * s[1])};
    };

    const Vec2 x_init = {1.0, 1.0};
    const double tol = 1e-12;

    // Plain Picard (order = 0)
    int picard_iters = 0;
    {
      mm_opera_hpc::AndersonAcceleration<2u, double> aa(0, 1.0);
      Vec2 x = x_init;
      while (norm2(residual(x)) > tol && picard_iters < 500) {
        x = aa.computeNextIterate(x, g_map(x));
        ++picard_iters;
      }
      if (!expect(norm2(residual(x)) <= tol, "Picard converged on linear system")) {
        return false;
      }
    }

    // Anderson order = 2 and order = 4 (order > N)
    for (const std::size_t order : {std::size_t{2}, std::size_t{4}}) {
      mm_opera_hpc::AndersonAcceleration<2u, double> aa(order, 1.0);
      Vec2 x = x_init;
      int iters = 0;
      while (norm2(residual(x)) > tol && iters < 20) {
        x = aa.computeNextIterate(x, g_map(x));
        ++iters;
      }
      if (!expect(norm2(residual(x)) <= tol,
                  "Anderson converged on anisotropic linear system")) {
        return false;
      }
      if (!expect(iters <= 3,
                  "Anderson converged in <= 3 steps on 2D linear system")) {
        return false;
      }
      if (!expect(std::abs(x[0] - 0.97) < 1e-12 && std::abs(x[1] - 0.94) < 1e-12,
                  "Anderson reached exact linear solution")) {
        return false;
      }
      if (!expect(iters < picard_iters,
                  "Anderson used fewer iterations than Picard")) {
        return false;
      }
    }
    return true;
  }

  // Test 2: Symmetric 2D problem where residuals are strictly collinear along (1,1).
  // Rank-deficiency safeguard must drop collinear columns cleanly without NaN/blowup.
  bool testCollinearResiduals() {
    const auto residual = [](const Vec2 &x) -> Vec2 {
      const double s0 = 15.0 * (x[0] - 0.95) + 6.0 * (x[1] - 0.95);
      const double s1 = 6.0 * (x[0] - 0.95) + 15.0 * (x[1] - 0.95);
      return {s0, s1};
    };
    const auto g_map = [&](const Vec2 &x) -> Vec2 {
      const auto s = residual(x);
      return {x[0] - 0.005 * s[0], x[1] - 0.005 * s[1]};
    };

    mm_opera_hpc::AndersonAcceleration<2u, double> aa(3, 1.0);
    Vec2 x = {1.0, 1.0};
    int iters = 0;
    while (norm2(residual(x)) > 1e-12 && iters < 10) {
      x = aa.computeNextIterate(x, g_map(x));
      if (!expect(std::isfinite(x[0]) && std::isfinite(x[1]),
                  "Iterates remain finite on collinear residuals")) {
        return false;
      }
      ++iters;
    }
    return expect(norm2(residual(x)) <= 1e-12,
                  "Converged on collinear residuals") &&
           expect(iters <= 2,
                  "Converged in <= 2 steps on 1D subspace linear system") &&
           expect(std::abs(x[0] - 0.95) < 1e-12 && std::abs(x[1] - 0.95) < 1e-12,
                  "Reached exact solution on collinear system");
  }

  // Test 3: Nearly collinear residuals (1e-10 asymmetry)
  bool testNearlyCollinearResiduals() {
    const auto residual = [](const Vec2 &x) -> Vec2 {
      const double s0 = 15.0 * (x[0] - 0.95) + 6.0 * (x[1] - 0.9500000001);
      const double s1 = 6.0 * (x[0] - 0.95) + 15.0 * (x[1] - 0.9500000001);
      return {s0, s1};
    };
    const auto g_map = [&](const Vec2 &x) -> Vec2 {
      const auto s = residual(x);
      return {x[0] - 0.005 * s[0], x[1] - 0.005 * s[1]};
    };

    mm_opera_hpc::AndersonAcceleration<2u, double> aa(2, 1.0);
    Vec2 x = {1.0, 1.0};
    int iters = 0;
    while (norm2(residual(x)) > 1e-11 && iters < 20) {
      x = aa.computeNextIterate(x, g_map(x));
      if (!expect(std::isfinite(x[0]) && std::isfinite(x[1]),
                  "Iterates remain finite on nearly collinear residuals")) {
        return false;
      }
      ++iters;
    }
    return expect(norm2(residual(x)) <= 1e-11,
                  "Converged on nearly collinear residuals");
  }

  // Test 4: Nonlinear coupled 2D fixed-point problem
  bool testNonlinearCoupled() {
    const auto residual = [](const Vec2 &x) -> Vec2 {
      const double e0 = x[0] - 1.0;
      const double e1 = x[1] - 1.0;
      // Nonlinear coupled response mimicking finite strain + hardening
      const double s0 = 20.0 * e0 + 9.0 * e1 + 30.0 * e0 * e0 * e0 + 1.2;
      const double s1 = 9.0 * e0 + 14.0 * e1 + 25.0 * e1 * e1 * e1 + 0.8;
      return {s0, s1};
    };
    // Stiff elastic-like preconditioner
    const auto g_map = [&](const Vec2 &x) -> Vec2 {
      const auto s = residual(x);
      return {x[0] - (0.006 * s[0] - 0.0015 * s[1]),
              x[1] - (-0.0015 * s[0] + 0.006 * s[1])};
    };

    const double tol = 1e-11;

    Vec2 x_picard = {1.0, 1.0};
    int picard_iters = 0;
    {
      mm_opera_hpc::AndersonAcceleration<2u, double> aa(0, 1.0);
      while (norm2(residual(x_picard)) > tol && picard_iters < 500) {
        x_picard = aa.computeNextIterate(x_picard, g_map(x_picard));
        ++picard_iters;
      }
      if (!expect(norm2(residual(x_picard)) <= tol,
                  "Picard converged on nonlinear system")) {
        return false;
      }
    }

    // Undamped and damped Anderson acceleration
    for (const double beta : {1.0, 0.8}) {
      mm_opera_hpc::AndersonAcceleration<2u, double> aa(2, beta);
      Vec2 x = {1.0, 1.0};
      int iters = 0;
      while (norm2(residual(x)) > tol && iters < 50) {
        x = aa.computeNextIterate(x, g_map(x));
        ++iters;
      }
      if (!expect(norm2(residual(x)) <= tol,
                  "Anderson converged on nonlinear system")) {
        return false;
      }
      if (!expect(std::abs(x[0] - x_picard[0]) < 1e-10 &&
                      std::abs(x[1] - x_picard[1]) < 1e-10,
                  "Anderson matched Picard solution on nonlinear system")) {
        return false;
      }
      if (!expect(iters * 3 < picard_iters,
                  "Anderson significantly reduced nonlinear iterations")) {
        return false;
      }
    }
    return true;
  }

  // Test 5: History size bounds, damping when order == 0, and reset()
  bool testHistoryAndDamping() {
    // Order 0 with damping 0.5
    {
      mm_opera_hpc::AndersonAcceleration<2u, double> aa(0, 0.5);
      const Vec2 x = {1.0, 2.0};
      const Vec2 g = {3.0, 6.0};
      const Vec2 next = aa.computeNextIterate(x, g);
      if (!expect(std::abs(next[0] - 2.0) < 1e-15 &&
                      std::abs(next[1] - 4.0) < 1e-15,
                  "Order 0 applies exact damped Picard update")) {
        return false;
      }
      if (!expect(aa.historySize() == 0, "Order 0 stores no history")) {
        return false;
      }
    }

    // History cap and reset
    {
      mm_opera_hpc::AndersonAcceleration<2u, double> aa(2, 1.0);
      (void)aa.computeNextIterate({0.0, 0.0}, {1.0, 0.5});
      if (!expect(aa.historySize() == 0, "First step initializes prev only")) {
        return false;
      }
      (void)aa.computeNextIterate({1.0, 0.5}, {1.4, 0.8});
      if (!expect(aa.historySize() == 1, "Second step stores 1 diff")) {
        return false;
      }
      (void)aa.computeNextIterate({1.4, 0.8}, {1.5, 0.85});
      if (!expect(aa.historySize() == 2, "Third step stores 2 diffs")) {
        return false;
      }
      (void)aa.computeNextIterate({1.5, 0.85}, {1.52, 0.86});
      if (!expect(aa.historySize() == 2, "History size capped at max_order")) {
        return false;
      }
      aa.reset();
      if (!expect(aa.historySize() == 0, "reset() clears history")) {
        return false;
      }
    }
    return true;
  }

}  // namespace

int main() {
  bool ok = true;
  ok &= testLinearAnisotropic();
  ok &= testCollinearResiduals();
  ok &= testNearlyCollinearResiduals();
  ok &= testNonlinearCoupled();
  ok &= testHistoryAndDamping();
  if (!ok) {
    return EXIT_FAILURE;
  }
  std::cout << "All AndersonAcceleration tests passed." << std::endl;
  return EXIT_SUCCESS;
}
