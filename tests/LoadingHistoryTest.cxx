/*!
 * \file   tests/LoadingHistoryTest.cxx
 * \brief  Tests of the `LoadingHistory` utilities
 * \date   02/12/2026
 */

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <array>
#include <cmath>
#include <limits>
#include <vector>
#include <cstdlib>
#include <sstream>
#include <iostream>
#include "TFEL/Tests/TestCase.hxx"
#include "TFEL/Tests/TestProxy.hxx"
#include "TFEL/Tests/TestManager.hxx"
#include "MM_OPERA_HPC/LoadingHistory.hxx"

struct LoadingHistoryTest final : public tfel::tests::TestCase {
  LoadingHistoryTest()
      : tfel::tests::TestCase("MM_OPERA_HPC", "LoadingHistoryTest") {
  }  // end of LoadingHistoryTest

  tfel::tests::TestResult execute() override {
    this->testScalarParsingAndValidation();
    this->testScalarEvaluation();
    this->testScalarEvolution();
    this->testStrainRateIntegration();
    this->testDiagonalStrainHistory();
    this->testTemporalSequenceHelpers();
    return this->result;
  }  // end of execute

 private:
  static bool approx(const mfem_mgis::real a,
                     const mfem_mgis::real b,
                     const mfem_mgis::real tol = mfem_mgis::real{1e-13}) {
    return std::abs(a - b) <= tol;
  }  // end of approx

  template <typename T>
  void checkInvalid(mfem_mgis::Context &ctx, const std::optional<T> &res) {
    TFEL_TESTS_CHECK(mfem_mgis::isInvalid(res));
    TFEL_TESTS_CHECK(!ctx.getRawErrorMessage().empty());
    ctx.clearErrorMessages();
  }  // end of checkInvalid

  void testScalarParsingAndValidation() {
    auto ctx = mfem_mgis::Context{};
    std::istringstream valid(
        "# time rate comment\n"
        "\n"
        "  0.0   5.0e-4  # initial rate\n"
        "10.0   1.0e-3\n"
        "25.0   0.0\n");
    const auto opt_h =
        mm_opera_hpc::ScalarTimeHistory::read(ctx, valid, "valid");
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_h));
    const auto &h = *opt_h;
    TFEL_TESTS_ASSERT(h.times.size() == 3u);
    TFEL_TESTS_CHECK(approx(h.times[0], 0.0) && approx(h.values[0], 5e-4));
    TFEL_TESTS_CHECK(approx(h.times[1], 10.0) && approx(h.values[1], 1e-3));
    TFEL_TESTS_CHECK(approx(h.times[2], 25.0) && approx(h.values[2], 0.0));

    auto bad_nonmono = std::istringstream("0.0 1.0\n1.0 2.0\n1.0 3.0\n");
    this->checkInvalid(ctx,
                       mm_opera_hpc::ScalarTimeHistory::read(ctx, bad_nonmono));

    auto bad_trailing = std::istringstream("0.0 1.0 extra\n");
    this->checkInvalid(
        ctx, mm_opera_hpc::ScalarTimeHistory::read(ctx, bad_trailing));

    auto bad_cols = std::istringstream("0.0\n");
    this->checkInvalid(ctx,
                       mm_opera_hpc::ScalarTimeHistory::read(ctx, bad_cols));

    auto bad_nan = std::istringstream("0.0 nan\n");
    this->checkInvalid(ctx,
                       mm_opera_hpc::ScalarTimeHistory::read(ctx, bad_nan));

    auto bad_empty = std::istringstream("# only comments\n   \n");
    this->checkInvalid(ctx,
                       mm_opera_hpc::ScalarTimeHistory::read(ctx, bad_empty));

    this->checkInvalid(ctx, mm_opera_hpc::ScalarTimeHistory::read(
                                ctx,
                                "/nonexistent/loading_history_missing_file.txt"));
  }  // end of testScalarParsingAndValidation

  void testScalarEvaluation() {
    auto ctx = mfem_mgis::Context{};
    mm_opera_hpc::ScalarTimeHistory h;
    h.times = {1.0, 3.0, 7.0};
    h.values = {2.0, 6.0, 2.0};
    for (const auto &[t, expected] :
         std::array<std::pair<double, double>, 6u>{{{0.0, 2.0},
                                                    {1.0, 2.0},
                                                    {2.0, 4.0},
                                                    {5.0, 4.0},
                                                    {7.0, 2.0},
                                                    {10.0, 2.0}}}) {
      const auto v = h.evaluate(ctx, t);
      TFEL_TESTS_ASSERT(mfem_mgis::isValid(v));
      TFEL_TESTS_CHECK(approx(*v, expected));
    }

    mm_opera_hpc::ScalarTimeHistory single;
    single.times = {2.5};
    single.values = {1.25};
    const auto s0 = single.evaluate(ctx, 0.0);
    const auto s5 = single.evaluate(ctx, 5.0);
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(s0));
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(s5));
    TFEL_TESTS_CHECK(approx(*s0, 1.25));
    TFEL_TESTS_CHECK(approx(*s5, 1.25));

    mm_opera_hpc::ScalarTimeHistory empty_h;
    this->checkInvalid(ctx, empty_h.evaluate(ctx, 0.0));
  }  // end of testScalarEvaluation

  void testScalarEvolution() {
    auto ctx = mfem_mgis::Context{};
    mm_opera_hpc::ScalarTimeHistory h;
    h.times = {1.0, 3.0, 7.0};
    h.values = {1200.0, 1600.0, 1400.0};
    const auto opt_T = h.buildScalarEvolution(ctx, mfem_mgis::real{0});
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_T));
    const auto &T = *opt_T;

    // out-of-order evaluations (clamping, knots, midpoints)
    for (const auto &[t, expected] :
         std::array<std::pair<double, double>, 6u>{{{10.0, 1400.0},
                                                    {2.0, 1400.0},
                                                    {0.0, 1200.0},
                                                    {5.0, 1500.0},
                                                    {3.0, 1600.0},
                                                    {1.0, 1200.0}}}) {
      TFEL_TESTS_CHECK(approx(T(t), expected));
    }

    // unbounded history allows negative values
    mm_opera_hpc::ScalarTimeHistory unbounded;
    unbounded.times = {0.0, 2.0};
    unbounded.values = {-10.0, 10.0};
    const auto opt_u = unbounded.buildScalarEvolution(ctx);
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_u));
    TFEL_TESTS_CHECK(approx((*opt_u)(1.0), 0.0));
    TFEL_TESTS_CHECK(approx((*opt_u)(0.0), -10.0));

    // invalid cases: value == lb, value < lb, empty history, NaN lower bound
    mm_opera_hpc::ScalarTimeHistory zero_temp;
    zero_temp.times = {0.0, 1.0};
    zero_temp.values = {300.0, 0.0};
    this->checkInvalid(ctx, zero_temp.buildScalarEvolution(ctx, 0.0));

    mm_opera_hpc::ScalarTimeHistory neg_temp;
    neg_temp.times = {0.0, 1.0};
    neg_temp.values = {-5.0, 300.0};
    this->checkInvalid(ctx, neg_temp.buildScalarEvolution(ctx, 0.0));

    mm_opera_hpc::ScalarTimeHistory empty_h;
    this->checkInvalid(ctx, empty_h.buildScalarEvolution(ctx, 0.0));

    this->checkInvalid(
        ctx, h.buildScalarEvolution(ctx,
                                    std::numeric_limits<double>::quiet_NaN()));
  }  // end of testScalarEvolution

  void testStrainRateIntegration() {
    auto ctx = mfem_mgis::Context{};
    // constant rate engineering: Fzz(t) = 1 + r * t
    {
      mm_opera_hpc::ScalarTimeHistory h;
      h.times = {0.0, 10.0};
      h.values = {5e-4, 5e-4};
      const auto opt_fzz = h.buildAxialDeformationGradientFromStrainRate(
          ctx, mm_opera_hpc::StrainRateInterpolation::LINEAR,
          mm_opera_hpc::StrainMeasure::ENGINEERING);
      TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_fzz));
      const auto &fzz = *opt_fzz;
      for (const double t : {0.0, 0.4, 5.0, 10.0, 15.0}) {
        TFEL_TESTS_CHECK(approx(fzz(t), 1.0 + 5e-4 * t));
      }
    }

    // piecewise-linear ramp rate: r(0)=0, r(2)=2e-3, r(4)=0
    {
      mm_opera_hpc::ScalarTimeHistory h;
      h.times = {0.0, 2.0, 4.0};
      h.values = {0.0, 2e-3, 0.0};
      const auto opt_fzz_eng = h.buildAxialDeformationGradientFromStrainRate(
          ctx, mm_opera_hpc::StrainRateInterpolation::LINEAR,
          mm_opera_hpc::StrainMeasure::ENGINEERING);
      const auto opt_fzz_log = h.buildAxialDeformationGradientFromStrainRate(
          ctx, mm_opera_hpc::StrainRateInterpolation::LINEAR,
          mm_opera_hpc::StrainMeasure::LOGARITHMIC);
      TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_fzz_eng));
      TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_fzz_log));
      const auto &fzz_eng = *opt_fzz_eng;
      const auto &fzz_log = *opt_fzz_log;

      const auto exact_I = [](const double t) {
        if (t <= 2.0) {
          return 5e-4 * t * t;
        }
        const double tau = t - 2.0;
        return 2e-3 + 2e-3 * tau - 5e-4 * tau * tau;
      };

      // out-of-order evaluations verify statelessness under substepping/reverts
      for (const double t : {4.0, 1.0, 3.25, 0.5, 2.0, 0.0, 2.75}) {
        const double I = exact_I(t);
        TFEL_TESTS_CHECK(approx(fzz_eng(t), 1.0 + I, 1e-14));
        TFEL_TESTS_CHECK(approx(fzz_log(t), std::exp(I), 1e-14));
      }
    }

    // piecewise-constant rate: ramp [0,2) at 1e-3, hold [2,5) at 0,
    // ramp [5,7] at -5e-4
    {
      mm_opera_hpc::ScalarTimeHistory h;
      h.times = {0.0, 2.0, 5.0, 7.0};
      h.values = {1e-3, 0.0, -5e-4, -5e-4};
      const auto opt_fzz = h.buildAxialDeformationGradientFromStrainRate(
          ctx, mm_opera_hpc::StrainRateInterpolation::CONSTANT,
          mm_opera_hpc::StrainMeasure::ENGINEERING);
      TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_fzz));
      const auto &fzz = *opt_fzz;
      TFEL_TESTS_CHECK(approx(fzz(0.0), 1.0));
      TFEL_TESTS_CHECK(approx(fzz(1.5), 1.0 + 1.5e-3));
      TFEL_TESTS_CHECK(approx(fzz(2.0), 1.0 + 2.0e-3));
      TFEL_TESTS_CHECK(approx(fzz(3.5), 1.0 + 2.0e-3));
      TFEL_TESTS_CHECK(approx(fzz(5.0), 1.0 + 2.0e-3));
      TFEL_TESTS_CHECK(approx(fzz(6.0), 1.0 + 1.5e-3));
      TFEL_TESTS_CHECK(approx(fzz(7.0), 1.0 + 1.0e-3));
    }

    // history starting at t > 0 clamps to initial rate on [0, t0]
    {
      mm_opera_hpc::ScalarTimeHistory h;
      h.times = {2.0, 4.0};
      h.values = {1e-3, 3e-3};
      const auto opt_fzz = h.buildAxialDeformationGradientFromStrainRate(
          ctx, mm_opera_hpc::StrainRateInterpolation::LINEAR,
          mm_opera_hpc::StrainMeasure::ENGINEERING);
      TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_fzz));
      const auto &fzz = *opt_fzz;
      TFEL_TESTS_CHECK(approx(fzz(0.0), 1.0));
      TFEL_TESTS_CHECK(approx(fzz(2.0), 1.0 + 2e-3));
      TFEL_TESTS_CHECK(approx(fzz(4.0), 1.0 + 2e-3 + 4e-3));
    }
  }  // end of testStrainRateIntegration

  void testDiagonalStrainHistory() {
    auto ctx = mfem_mgis::Context{};
    std::istringstream in(
        "# t exx eyy ezz\n"
        "0.0  0.0    0.0    0.0\n"
        "2.0 -0.01  -0.02   0.04\n"
        "4.0 -0.01  -0.02   0.04\n");
    const auto opt_s = mm_opera_hpc::DiagonalStrainHistory::read(ctx, in);
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_s));
    const auto &s = *opt_s;

    const auto s1 = s.evaluate(ctx, 1.0);
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(s1));
    TFEL_TESTS_CHECK(approx((*s1)[0], -0.005) && approx((*s1)[1], -0.01) &&
                     approx((*s1)[2], 0.02));

    const auto opt_F_eng = s.buildDiagonalDeformationGradientEvolution(
        ctx, mm_opera_hpc::StrainMeasure::ENGINEERING);
    const auto opt_F_log = s.buildDiagonalDeformationGradientEvolution(
        ctx, mm_opera_hpc::StrainMeasure::LOGARITHMIC);
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_F_eng));
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_F_log));
    const auto &F_eng = *opt_F_eng;
    const auto &F_log = *opt_F_log;

    const auto F0 = F_eng(0.0);
    const auto F1 = F_eng(1.0);
    const auto F2 = F_eng(2.0);
    const auto F5 = F_eng(5.0);

    TFEL_TESTS_CHECK(approx(F0[0], 1.0) && approx(F0[1], 1.0) &&
                     approx(F0[2], 1.0));
    TFEL_TESTS_CHECK(approx(F1[0], 0.995) && approx(F1[1], 0.99) &&
                     approx(F1[2], 1.02));
    TFEL_TESTS_CHECK(approx(F2[0], 0.99) && approx(F2[1], 0.98) &&
                     approx(F2[2], 1.04) && approx(F5[2], 1.04));

    const auto Fl1 = F_log(1.0);
    TFEL_TESTS_CHECK(approx(Fl1[0], std::exp(-0.005)) &&
                     approx(Fl1[1], std::exp(-0.01)) &&
                     approx(Fl1[2], std::exp(0.02)));

    auto empty_s = mm_opera_hpc::DiagonalStrainHistory{};
    this->checkInvalid(ctx, empty_s.evaluate(ctx, 0.0));

    auto bad_neg_f = mm_opera_hpc::DiagonalStrainHistory{};
    bad_neg_f.times = {0.0, 1.0};
    bad_neg_f.strains = {{{0.0, -1.0}, {0.0, 0.0}, {0.0, 0.0}}};
    this->checkInvalid(
        ctx, bad_neg_f.buildDiagonalDeformationGradientEvolution(
                 ctx, mm_opera_hpc::StrainMeasure::ENGINEERING));
  }  // end of testDiagonalStrainHistory

  void testTemporalSequenceHelpers() {
    auto ctx = mfem_mgis::Context{};
    const std::vector<double> base = {0.0, 0.5, 1.0, 1.5, 2.0};
    const std::vector<double> knots = {-1.0, 0.0, 0.25, 1.0 + 1e-14, 1.75, 5.0};
    const auto opt_merged =
        mm_opera_hpc::mergeTemporalSequences(ctx, base, knots);
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_merged));
    const auto &merged = *opt_merged;
    const std::vector<double> expected = {0.0, 0.25, 0.5, 1.0, 1.5, 1.75, 2.0};
    TFEL_TESTS_ASSERT(merged.size() == expected.size());
    for (std::size_t i = 0; i != expected.size(); ++i) {
      TFEL_TESTS_CHECK(approx(merged[i], expected[i]));
    }

    const auto opt_from_knots =
        mm_opera_hpc::buildTemporalSequencesFromKnots(ctx, {0.5, 1.0, 2.0});
    TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_from_knots));
    const auto &from_knots = *opt_from_knots;
    TFEL_TESTS_ASSERT(from_knots.size() == 4u);
    TFEL_TESTS_CHECK(approx(from_knots[0], 0.0) &&
                     approx(from_knots[1], 0.5) &&
                     approx(from_knots[3], 2.0));

    this->checkInvalid(
        ctx, mm_opera_hpc::buildTemporalSequencesFromKnots(ctx, {-0.1, 1.0}));
    this->checkInvalid(
        ctx, mm_opera_hpc::buildTemporalSequencesFromKnots(ctx, {0.0}));

    // union of multiple knot lists up to max(t_end)
    {
      const auto opt_union = mm_opera_hpc::buildTemporalSequencesFromKnotLists(
          ctx, {{0.0, 1.0, 2.0}, {0.5, 1.0 + 1e-14, 3.5}});
      TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_union));
      const auto &u = *opt_union;
      const std::vector<double> u_expected = {0.0, 0.5, 1.0, 2.0, 3.5};
      TFEL_TESTS_ASSERT(u.size() == u_expected.size());
      for (std::size_t i = 0; i != u_expected.size(); ++i) {
        TFEL_TESTS_CHECK(approx(u[i], u_expected[i]));
      }
    }

    // prepends 0.0 when earliest knot > 0
    {
      const auto opt_union = mm_opera_hpc::buildTemporalSequencesFromKnotLists(
          ctx, {{0.5, 2.0}, {1.0, 1.5}});
      TFEL_TESTS_ASSERT(mfem_mgis::isValid(opt_union));
      const auto &u = *opt_union;
      const std::vector<double> u_expected = {0.0, 0.5, 1.0, 1.5, 2.0};
      TFEL_TESTS_ASSERT(u.size() == u_expected.size());
      for (std::size_t i = 0; i != u_expected.size(); ++i) {
        TFEL_TESTS_CHECK(approx(u[i], u_expected[i]));
      }
    }

    // invalid knot-lists cases
    this->checkInvalid(
        ctx, mm_opera_hpc::buildTemporalSequencesFromKnotLists(ctx, {}));
    this->checkInvalid(
        ctx, mm_opera_hpc::buildTemporalSequencesFromKnotLists(ctx, {{}}));
    this->checkInvalid(ctx, mm_opera_hpc::buildTemporalSequencesFromKnotLists(
                                ctx, {{-0.1, 1.0}}));
    this->checkInvalid(ctx, mm_opera_hpc::buildTemporalSequencesFromKnotLists(
                                ctx, {{0.0, 1.0, 1.0}}));
    this->checkInvalid(
        ctx, mm_opera_hpc::buildTemporalSequencesFromKnotLists(ctx, {{0.0}}));
  }  // end of testTemporalSequenceHelpers
};  // end of struct LoadingHistoryTest

TFEL_TESTS_GENERATE_PROXY(LoadingHistoryTest, "LoadingHistoryTest");

int main() {
  auto &m = tfel::tests::TestManager::getTestManager();
  m.addTestOutput(std::cout);
  m.addXMLTestOutput("LoadingHistoryTest.xml");
  return m.execute().success() ? EXIT_SUCCESS : EXIT_FAILURE;
}  // end of main
