/*!
 * \file   src/LoadingHistory.cxx
 * \brief  Implementation of LoadingHistory utilities
 * \date   02/12/2026
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <istream>
#include <sstream>
#include <string>
#include <utility>
#include "TFEL/Math/LinearInterpolation.hxx"
#include "MM_OPERA_HPC/LoadingHistory.hxx"

namespace mm_opera_hpc {

  template <std::size_t NCols, typename RowHandler>
  [[nodiscard]] static bool parseTabularStream(mfem_mgis::Context &ctx,
                                               std::istream &in,
                                               std::string_view source_name,
                                               RowHandler &&on_row) noexcept {
    std::string line;
    auto line_number = std::size_t{0};
    auto has_previous_time = false;
    auto previous_time = mfem_mgis::real{0};

    while (std::getline(in, line)) {
      ++line_number;
      if (const auto comment_pos = line.find('#');
          comment_pos != std::string::npos) {
        line.erase(comment_pos);
      }
      std::istringstream iss(line);
      auto t = mfem_mgis::real{};
      if (!(iss >> t)) {
        // blank or whitespace-only line after stripping comments
        continue;
      }
      if (!std::isfinite(t)) {
        return ctx.registerErrorMessage(std::string(source_name) + ":" +
                                        std::to_string(line_number) +
                                        ": non-finite timestamp");
      }
      if (has_previous_time && (t <= previous_time)) {
        return ctx.registerErrorMessage(
            std::string(source_name) + ":" + std::to_string(line_number) +
            ": timestamps must be strictly increasing");
      }
      auto cols = std::array<mfem_mgis::real, NCols>{};
      for (std::size_t i = 0; i != NCols; ++i) {
        if (!(iss >> cols[i])) {
          return ctx.registerErrorMessage(
              std::string(source_name) + ":" + std::to_string(line_number) +
              ": expected " + std::to_string(NCols + 1) + " columns");
        }
        if (!std::isfinite(cols[i])) {
          return ctx.registerErrorMessage(
              std::string(source_name) + ":" + std::to_string(line_number) +
              ": non-finite value in column " + std::to_string(i + 2));
        }
      }
      std::string extra;
      if (iss >> extra) {
        return ctx.registerErrorMessage(
            std::string(source_name) + ":" + std::to_string(line_number) +
            ": unexpected trailing token '" + extra + "'");
      }
      previous_time = t;
      has_previous_time = true;
      on_row(t, cols);
    }

    if (!has_previous_time) {
      return ctx.registerErrorMessage(std::string(source_name) +
                                      ": loading history contains no data rows");
    }
    return true;
  }  // end of parseTabularStream

  template <typename HistoryType>
  [[nodiscard]] static std::optional<HistoryType> readFromFile(
      mfem_mgis::Context &ctx, std::string_view filename) noexcept {
    std::ifstream input(std::string{filename});
    if (!input.is_open()) {
      return ctx.registerErrorMessage("cannot open loading history file '" +
                                      std::string(filename) + "'");
    }
    return HistoryType::read(ctx, input, filename);
  }  // end of readFromFile

  [[nodiscard]] static bool validateScalarHistory(
      mfem_mgis::Context &ctx,
      const ScalarTimeHistory &history,
      std::string_view caller) noexcept {
    if (history.times.empty() ||
        (history.times.size() != history.values.size())) {
      return ctx.registerErrorMessage(std::string(caller) +
                                      ": invalid or empty time history");
    }
    for (std::size_t i = 0; i != history.times.size(); ++i) {
      if (!std::isfinite(history.times[i]) ||
          !std::isfinite(history.values[i])) {
        return ctx.registerErrorMessage(std::string(caller) +
                                        ": non-finite entry in history");
      }
      if ((i > 0) && (history.times[i] <= history.times[i - 1])) {
        return ctx.registerErrorMessage(
            std::string(caller) + ": timestamps must be strictly increasing");
      }
    }
    return true;
  }  // end of validateScalarHistory

  [[nodiscard]] static bool validateDiagonalStrainHistory(
      mfem_mgis::Context &ctx,
      const DiagonalStrainHistory &history,
      std::string_view caller) noexcept {
    if (history.times.empty()) {
      return ctx.registerErrorMessage(std::string(caller) +
                                      ": empty strain history");
    }
    for (std::size_t c = 0; c != 3u; ++c) {
      if (history.strains[c].size() != history.times.size()) {
        return ctx.registerErrorMessage(std::string(caller) +
                                        ": mismatched column lengths");
      }
    }
    for (std::size_t i = 0; i != history.times.size(); ++i) {
      if (!std::isfinite(history.times[i])) {
        return ctx.registerErrorMessage(std::string(caller) +
                                        ": non-finite timestamp in history");
      }
      if ((i > 0) && (history.times[i] <= history.times[i - 1])) {
        return ctx.registerErrorMessage(
            std::string(caller) + ": timestamps must be strictly increasing");
      }
      for (std::size_t c = 0; c != 3u; ++c) {
        if (!std::isfinite(history.strains[c][i])) {
          return ctx.registerErrorMessage(std::string(caller) +
                                          ": non-finite strain entry");
        }
      }
    }
    return true;
  }  // end of validateDiagonalStrainHistory

  std::optional<ScalarTimeHistory> ScalarTimeHistory::read(
      mfem_mgis::Context &ctx, std::string_view filename) noexcept {
    return readFromFile<ScalarTimeHistory>(ctx, filename);
  }  // end of ScalarTimeHistory::read

  std::optional<ScalarTimeHistory> ScalarTimeHistory::read(
      mfem_mgis::Context &ctx,
      std::istream &in,
      std::string_view source_name) noexcept {
    auto history = ScalarTimeHistory{};
    const auto ok = parseTabularStream<1u>(
        ctx, in, source_name,
        [&history](const mfem_mgis::real t,
                   const std::array<mfem_mgis::real, 1u> &cols) noexcept {
          history.times.push_back(t);
          history.values.push_back(cols[0]);
        });
    if (!ok) {
      return {};
    }
    return history;
  }  // end of ScalarTimeHistory::read

  std::optional<mfem_mgis::real> ScalarTimeHistory::evaluate(
      mfem_mgis::Context &ctx, const mfem_mgis::real t) const noexcept {
    if (!validateScalarHistory(ctx, *this, "ScalarTimeHistory::evaluate")) {
      return {};
    }
    return tfel::math::computeLinearInterpolation<false>(this->times,
                                                         this->values, t);
  }  // end of ScalarTimeHistory::evaluate

  std::optional<std::function<mfem_mgis::real(mfem_mgis::real)>>
  ScalarTimeHistory::buildScalarEvolution(
      mfem_mgis::Context &ctx,
      const std::optional<mfem_mgis::real> strict_lower_bound) const noexcept {
    if (!validateScalarHistory(ctx, *this,
                               "ScalarTimeHistory::buildScalarEvolution")) {
      return {};
    }
    if (strict_lower_bound.has_value()) {
      if (!std::isfinite(*strict_lower_bound)) {
        return ctx.registerErrorMessage(
            "ScalarTimeHistory::buildScalarEvolution: "
            "strict_lower_bound must be finite");
      }
      for (std::size_t k = 0; k != this->values.size(); ++k) {
        if (!(this->values[k] > *strict_lower_bound)) {
          return ctx.registerErrorMessage(
              "ScalarTimeHistory::buildScalarEvolution: value " +
              std::to_string(this->values[k]) +
              " must be strictly greater than " +
              std::to_string(*strict_lower_bound) +
              " at t = " + std::to_string(this->times[k]));
        }
      }
    }

    auto history_copy = *this;
    return std::function<mfem_mgis::real(mfem_mgis::real)>(
        [history_copy = std::move(history_copy)](
            const mfem_mgis::real t) -> mfem_mgis::real {
          return tfel::math::computeLinearInterpolation<false>(
              history_copy.times, history_copy.values, t);
        });
  }  // end of ScalarTimeHistory::buildScalarEvolution

  std::optional<std::function<mfem_mgis::real(mfem_mgis::real)>>
  ScalarTimeHistory::buildAxialDeformationGradientFromStrainRate(
      mfem_mgis::Context &ctx,
      const StrainRateInterpolation interp,
      const StrainMeasure measure) const noexcept {
    if (!validateScalarHistory(
            ctx, *this,
            "ScalarTimeHistory::buildAxialDeformationGradientFromStrainRate")) {
      return {};
    }

    auto times_copy = this->times;
    auto rates_copy = this->values;
    auto cumulative =
        std::vector<mfem_mgis::real>(times_copy.size(), mfem_mgis::real{0});
    for (std::size_t k = 0; k + 1 != times_copy.size(); ++k) {
      const auto dt = times_copy[k + 1] - times_copy[k];
      if (interp == StrainRateInterpolation::CONSTANT) {
        cumulative[k + 1] = cumulative[k] + rates_copy[k] * dt;
      } else {
        cumulative[k + 1] =
            cumulative[k] +
            mfem_mgis::real{0.5} * (rates_copy[k] + rates_copy[k + 1]) * dt;
      }
    }

    auto base_integral = [times_copy, rates_copy, cumulative,
                          interp](const mfem_mgis::real t) -> mfem_mgis::real {
      if (t <= times_copy.front()) {
        return rates_copy.front() * (t - times_copy.front());
      }
      if (t >= times_copy.back()) {
        return cumulative.back() +
               rates_copy.back() * (t - times_copy.back());
      }
      const auto it = std::upper_bound(times_copy.begin(), times_copy.end(), t);
      const auto k = static_cast<std::size_t>(it - times_copy.begin()) - 1;
      const auto dt = t - times_copy[k];
      if (interp == StrainRateInterpolation::CONSTANT) {
        return cumulative[k] + rates_copy[k] * dt;
      }
      const auto rt = tfel::math::computeLinearInterpolation<false>(
          times_copy, rates_copy, t);
      return cumulative[k] +
             mfem_mgis::real{0.5} * (rates_copy[k] + rt) * dt;
    };

    const auto offset = base_integral(mfem_mgis::real{0});

    return std::function<mfem_mgis::real(mfem_mgis::real)>(
        [base_integral = std::move(base_integral), offset,
         measure](const mfem_mgis::real t) -> mfem_mgis::real {
          const auto integral = base_integral(t) - offset;
          if (measure == StrainMeasure::LOGARITHMIC) {
            return std::exp(integral);
          }
          return mfem_mgis::real{1} + integral;
        });
  }  // end of ScalarTimeHistory::buildAxialDeformationGradientFromStrainRate

  std::optional<DiagonalStrainHistory> DiagonalStrainHistory::read(
      mfem_mgis::Context &ctx, std::string_view filename) noexcept {
    return readFromFile<DiagonalStrainHistory>(ctx, filename);
  }  // end of DiagonalStrainHistory::read

  std::optional<DiagonalStrainHistory> DiagonalStrainHistory::read(
      mfem_mgis::Context &ctx,
      std::istream &in,
      std::string_view source_name) noexcept {
    auto history = DiagonalStrainHistory{};
    const auto ok = parseTabularStream<3u>(
        ctx, in, source_name,
        [&history](const mfem_mgis::real t,
                   const std::array<mfem_mgis::real, 3u> &cols) noexcept {
          history.times.push_back(t);
          for (std::size_t c = 0; c != 3u; ++c) {
            history.strains[c].push_back(cols[c]);
          }
        });
    if (!ok) {
      return {};
    }
    return history;
  }  // end of DiagonalStrainHistory::read

  std::optional<std::array<mfem_mgis::real, 3u>>
  DiagonalStrainHistory::evaluate(mfem_mgis::Context &ctx,
                                  const mfem_mgis::real t) const noexcept {
    if (!validateDiagonalStrainHistory(ctx, *this,
                                       "DiagonalStrainHistory::evaluate")) {
      return {};
    }
    return std::array<mfem_mgis::real, 3u>{
        tfel::math::computeLinearInterpolation<false>(
            this->times, this->strains[0], t),
        tfel::math::computeLinearInterpolation<false>(
            this->times, this->strains[1], t),
        tfel::math::computeLinearInterpolation<false>(
            this->times, this->strains[2], t)};
  }  // end of DiagonalStrainHistory::evaluate

  std::optional<
      std::function<std::array<mfem_mgis::real, 3u>(mfem_mgis::real)>>
  DiagonalStrainHistory::buildDiagonalDeformationGradientEvolution(
      mfem_mgis::Context &ctx, const StrainMeasure measure) const noexcept {
    if (!validateDiagonalStrainHistory(
            ctx, *this,
            "DiagonalStrainHistory::"
            "buildDiagonalDeformationGradientEvolution")) {
      return {};
    }
    for (std::size_t c = 0; c != 3u; ++c) {
      for (std::size_t k = 0; k != this->times.size(); ++k) {
        const auto f_ii =
            (measure == StrainMeasure::LOGARITHMIC)
                ? std::exp(this->strains[c][k])
                : (mfem_mgis::real{1} + this->strains[c][k]);
        if (!std::isfinite(f_ii) || !(f_ii > mfem_mgis::real{0})) {
          return ctx.registerErrorMessage(
              "DiagonalStrainHistory::"
              "buildDiagonalDeformationGradientEvolution: "
              "imposed strain yields non-positive or non-finite diagonal "
              "deformation gradient F[" +
              std::to_string(c) + "] = " + std::to_string(f_ii) +
              " at t = " + std::to_string(this->times[k]));
        }
      }
    }

    auto history_copy = *this;
    return std::function<std::array<mfem_mgis::real, 3u>(mfem_mgis::real)>(
        [history_copy = std::move(history_copy),
         measure](const mfem_mgis::real t) -> std::array<mfem_mgis::real, 3u> {
          const auto exx = tfel::math::computeLinearInterpolation<false>(
              history_copy.times, history_copy.strains[0], t);
          const auto eyy = tfel::math::computeLinearInterpolation<false>(
              history_copy.times, history_copy.strains[1], t);
          const auto ezz = tfel::math::computeLinearInterpolation<false>(
              history_copy.times, history_copy.strains[2], t);
          if (measure == StrainMeasure::LOGARITHMIC) {
            return {std::exp(exx), std::exp(eyy), std::exp(ezz)};
          }
          return {mfem_mgis::real{1} + exx, mfem_mgis::real{1} + eyy,
                  mfem_mgis::real{1} + ezz};
        });
  }  // end of DiagonalStrainHistory::buildDiagonalDeformationGradientEvolution

  std::optional<std::vector<mfem_mgis::real>> mergeTemporalSequences(
      mfem_mgis::Context &ctx,
      const std::vector<mfem_mgis::real> &base_times,
      const std::vector<mfem_mgis::real> &knot_times,
      const mfem_mgis::real tolerance) noexcept {
    if (base_times.size() < 2u) {
      return ctx.registerErrorMessage(
          "mergeTemporalSequences: base_times must contain at least 2 times");
    }
    for (std::size_t i = 0; i != base_times.size(); ++i) {
      if (!std::isfinite(base_times[i])) {
        return ctx.registerErrorMessage(
            "mergeTemporalSequences: base_times contains non-finite value");
      }
      if ((i > 0) && (base_times[i] <= base_times[i - 1])) {
        return ctx.registerErrorMessage(
            "mergeTemporalSequences: base_times must be strictly increasing");
      }
    }
    if (!std::isfinite(tolerance) || (tolerance < mfem_mgis::real{0})) {
      return ctx.registerErrorMessage(
          "mergeTemporalSequences: tolerance must be non-negative");
    }

    const auto t_start = base_times.front();
    const auto t_end = base_times.back();

    auto merged = base_times;
    for (const auto tk : knot_times) {
      if (!std::isfinite(tk)) {
        return ctx.registerErrorMessage(
            "mergeTemporalSequences: knot_times contains non-finite value");
      }
      if ((tk > t_start) && (tk < t_end)) {
        merged.push_back(tk);
      }
    }
    std::sort(merged.begin(), merged.end());

    auto deduplicated = std::vector<mfem_mgis::real>{};
    deduplicated.reserve(merged.size());
    for (const auto t : merged) {
      if (deduplicated.empty()) {
        deduplicated.push_back(t);
        continue;
      }
      const auto scale =
          std::max(mfem_mgis::real{1}, std::abs(deduplicated.back()));
      if ((t - deduplicated.back()) > tolerance * scale) {
        deduplicated.push_back(t);
      } else if (t == t_end) {
        // always keep the exact end time of the base sequence
        deduplicated.back() = t_end;
      }
    }
    return deduplicated;
  }  // end of mergeTemporalSequences

  std::optional<std::vector<mfem_mgis::real>> buildTemporalSequencesFromKnots(
      mfem_mgis::Context &ctx,
      const std::vector<mfem_mgis::real> &knot_times) noexcept {
    if (knot_times.empty()) {
      return ctx.registerErrorMessage(
          "buildTemporalSequencesFromKnots: knot_times cannot be empty");
    }
    if (!std::isfinite(knot_times.front()) ||
        (knot_times.front() < mfem_mgis::real{0})) {
      return ctx.registerErrorMessage(
          "buildTemporalSequencesFromKnots: first knot time must be >= 0");
    }
    for (std::size_t i = 1; i != knot_times.size(); ++i) {
      if (!std::isfinite(knot_times[i]) ||
          (knot_times[i] <= knot_times[i - 1])) {
        return ctx.registerErrorMessage(
            "buildTemporalSequencesFromKnots: knot_times must be strictly "
            "increasing");
      }
    }
    auto times = std::vector<mfem_mgis::real>{};
    times.reserve(knot_times.size() + 1u);
    if (knot_times.front() > mfem_mgis::real{0}) {
      times.push_back(mfem_mgis::real{0});
    }
    times.insert(times.end(), knot_times.begin(), knot_times.end());
    if (times.size() < 2u) {
      return ctx.registerErrorMessage(
          "buildTemporalSequencesFromKnots: resulting sequence must contain "
          "at least 2 timestamps");
    }
    return times;
  }  // end of buildTemporalSequencesFromKnots

  std::optional<std::vector<mfem_mgis::real>>
  buildTemporalSequencesFromKnotLists(
      mfem_mgis::Context &ctx,
      const std::vector<std::vector<mfem_mgis::real>> &knot_lists,
      const mfem_mgis::real tolerance) noexcept {
    if (knot_lists.empty()) {
      return ctx.registerErrorMessage(
          "buildTemporalSequencesFromKnotLists: knot_lists cannot be empty");
    }
    if (!std::isfinite(tolerance) || (tolerance < mfem_mgis::real{0})) {
      return ctx.registerErrorMessage(
          "buildTemporalSequencesFromKnotLists: tolerance must be "
          "non-negative");
    }

    auto combined = std::vector<mfem_mgis::real>{};
    auto t_end = mfem_mgis::real{0};
    auto has_t_end = false;

    for (const auto &knots : knot_lists) {
      if (knots.empty()) {
        return ctx.registerErrorMessage(
            "buildTemporalSequencesFromKnotLists: knot list cannot be empty");
      }
      if (!std::isfinite(knots.front()) ||
          (knots.front() < mfem_mgis::real{0})) {
        return ctx.registerErrorMessage(
            "buildTemporalSequencesFromKnotLists: first knot time must be "
            ">= 0");
      }
      for (std::size_t i = 1; i != knots.size(); ++i) {
        if (!std::isfinite(knots[i]) || (knots[i] <= knots[i - 1])) {
          return ctx.registerErrorMessage(
              "buildTemporalSequencesFromKnotLists: knot times must be "
              "strictly increasing");
        }
      }
      combined.insert(combined.end(), knots.begin(), knots.end());
      if (!has_t_end || (knots.back() > t_end)) {
        t_end = knots.back();
        has_t_end = true;
      }
    }

    std::sort(combined.begin(), combined.end());
    if (combined.front() > mfem_mgis::real{0}) {
      combined.insert(combined.begin(), mfem_mgis::real{0});
    }

    auto deduplicated = std::vector<mfem_mgis::real>{};
    deduplicated.reserve(combined.size());
    for (const auto t : combined) {
      if (deduplicated.empty()) {
        deduplicated.push_back(t);
        continue;
      }
      const auto scale =
          std::max(mfem_mgis::real{1}, std::abs(deduplicated.back()));
      if ((t - deduplicated.back()) > tolerance * scale) {
        deduplicated.push_back(t);
      } else if (t == t_end) {
        // always keep the exact maximum end time across all knot lists
        deduplicated.back() = t_end;
      }
    }
    if (deduplicated.size() < 2u) {
      return ctx.registerErrorMessage(
          "buildTemporalSequencesFromKnotLists: resulting sequence must "
          "contain at least 2 timestamps");
    }
    return deduplicated;
  }  // end of buildTemporalSequencesFromKnotLists

}  // end of namespace mm_opera_hpc
