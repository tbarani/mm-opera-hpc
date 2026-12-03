/*!
 * \file   MM_OPERA_HPC/LoadingHistory.hxx
 * \brief  Time-history loading parsers and TFEL-based interpolators
 * \date   02/12/2026
 */

#ifndef LIB_MM_OPERA_HPC_LOADINGHISTORY_HXX
#define LIB_MM_OPERA_HPC_LOADINGHISTORY_HXX

#include <array>
#include <iosfwd>
#include <vector>
#include <optional>
#include <functional>
#include <string_view>
#include "MGIS/Context.hxx"
#include "MM_OPERA_HPC/Config.hxx"

namespace mm_opera_hpc {

  //! \brief interpolation scheme between consecutive strain-rate knots
  enum struct StrainRateInterpolation { LINEAR, CONSTANT };

  //! \brief finite-strain axial measure associated with an axial strain rate
  enum struct StrainMeasure { ENGINEERING, LOGARITHMIC };

  /*!
   * \brief scalar quantity tabulated against strictly increasing times
   */
  struct MM_OPERA_HPC_EXPORT ScalarTimeHistory {
    /*!
     * \brief read a 2-column `(time, value)` text file (`#` comments allowed)
     * \param[in, out] ctx: execution context
     * \param[in] filename: path to the input text file
     * \return parsed scalar history on success, invalid optional otherwise
     */
    [[nodiscard]] static std::optional<ScalarTimeHistory> read(
        mfem_mgis::Context &ctx, std::string_view filename) noexcept;
    /*!
     * \brief read a 2-column `(time, value)` stream (`#` comments allowed)
     * \param[in, out] ctx: execution context
     * \param[in, out] in: input stream
     * \param[in] source_name: label used in error messages
     * \return parsed scalar history on success, invalid optional otherwise
     */
    [[nodiscard]] static std::optional<ScalarTimeHistory> read(
        mfem_mgis::Context &ctx,
        std::istream &in,
        std::string_view source_name = "<stream>") noexcept;
    /*!
     * \brief evaluate the tabulated scalar at time `t` by piecewise-linear
     * interpolation (clamped outside `[times.front(), times.back()]`)
     * \param[in, out] ctx: execution context
     * \param[in] t: evaluation time
     * \return interpolated value on success, invalid optional otherwise
     */
    [[nodiscard]] std::optional<mfem_mgis::real> evaluate(
        mfem_mgis::Context &ctx, const mfem_mgis::real t) const noexcept;
    /*!
     * \brief build a stateless scalar evolution `v(t)` by piecewise-linear
     * interpolation (clamped outside `[times.front(), times.back()]`)
     * \param[in, out] ctx: execution context
     * \param[in] strict_lower_bound: optional strict lower bound `lb`; if set,
     * every tabulated value must satisfy `value > lb`
     * \return evolution callback on success, invalid optional otherwise
     */
    [[nodiscard]] std::optional<std::function<mfem_mgis::real(mfem_mgis::real)>>
    buildScalarEvolution(
        mfem_mgis::Context &ctx,
        const std::optional<mfem_mgis::real> strict_lower_bound =
            std::nullopt) const noexcept;
    /*!
     * \brief build a stateless axial deformation gradient evolution `Fzz(t)`
     * by analytical cumulative integration of the tabulated strain rate
     * \param[in, out] ctx: execution context
     * \param[in] interp: rate interpolation mode (`LINEAR` or `CONSTANT`)
     * \param[in] measure: strain measure (`ENGINEERING`: `1 + I(t)`,
     * `LOGARITHMIC`: `exp(I(t))`)
     * \return evolution callback on success, invalid optional otherwise
     */
    [[nodiscard]] std::optional<std::function<mfem_mgis::real(mfem_mgis::real)>>
    buildAxialDeformationGradientFromStrainRate(
        mfem_mgis::Context &ctx,
        const StrainRateInterpolation interp = StrainRateInterpolation::LINEAR,
        const StrainMeasure measure = StrainMeasure::ENGINEERING) const noexcept;
    //! \brief timestamps sorted in strictly ascending order
    std::vector<mfem_mgis::real> times;
    //! \brief values associated with each timestamp
    std::vector<mfem_mgis::real> values;
  };  // end of struct ScalarTimeHistory

  /*!
   * \brief diagonal macroscopic strain history `(exx, eyy, ezz)` tabulated
   * against strictly increasing times
   */
  struct MM_OPERA_HPC_EXPORT DiagonalStrainHistory {
    /*!
     * \brief read a 4-column `(time, exx, eyy, ezz)` text file (`#` comments
     * allowed)
     * \param[in, out] ctx: execution context
     * \param[in] filename: path to the input text file
     * \return parsed diagonal strain history on success, invalid optional
     * otherwise
     */
    [[nodiscard]] static std::optional<DiagonalStrainHistory> read(
        mfem_mgis::Context &ctx, std::string_view filename) noexcept;
    /*!
     * \brief read a 4-column `(time, exx, eyy, ezz)` stream (`#` comments
     * allowed)
     * \param[in, out] ctx: execution context
     * \param[in, out] in: input stream
     * \param[in] source_name: label used in error messages
     * \return parsed diagonal strain history on success, invalid optional
     * otherwise
     */
    [[nodiscard]] static std::optional<DiagonalStrainHistory> read(
        mfem_mgis::Context &ctx,
        std::istream &in,
        std::string_view source_name = "<stream>") noexcept;
    /*!
     * \brief evaluate the diagonal strain `(exx, eyy, ezz)` at time `t` by
     * piecewise-linear interpolation (clamped outside
     * `[times.front(), times.back()]`)
     * \param[in, out] ctx: execution context
     * \param[in] t: evaluation time
     * \return interpolated diagonal strain on success, invalid optional
     * otherwise
     */
    [[nodiscard]] std::optional<std::array<mfem_mgis::real, 3u>> evaluate(
        mfem_mgis::Context &ctx, const mfem_mgis::real t) const noexcept;
    /*!
     * \brief build a stateless evolution returning the diagonal components
     * `(Fxx, Fyy, Fzz)` where `Fii(t) = 1 + eii(t)` (`ENGINEERING`) or
     * `Fii(t) = exp(eii(t))` (`LOGARITHMIC`)
     * \param[in, out] ctx: execution context
     * \param[in] measure: strain measure (`ENGINEERING` or `LOGARITHMIC`)
     * \return deformation gradient callback on success, invalid optional
     * otherwise
     */
    [[nodiscard]] std::optional<
        std::function<std::array<mfem_mgis::real, 3u>(mfem_mgis::real)>>
    buildDiagonalDeformationGradientEvolution(
        mfem_mgis::Context &ctx,
        const StrainMeasure measure = StrainMeasure::ENGINEERING) const noexcept;
    //! \brief timestamps sorted in strictly ascending order
    std::vector<mfem_mgis::real> times;
    //! \brief diagonal strain components `(exx, eyy, ezz)` at each timestamp
    std::array<std::vector<mfem_mgis::real>, 3u> strains;
  };  // end of struct DiagonalStrainHistory

  /*!
   * \brief insert interior knots from `knot_times` into `base_times`, sort, and
   * deduplicate nearly-coincident timestamps
   * \param[in, out] ctx: execution context
   * \param[in] base_times: sorted base temporal sequence
   * \param[in] knot_times: candidate loading-history knot timestamps
   * \param[in] tolerance: relative deduplication tolerance
   * \return merged temporal sequence on success, invalid optional otherwise
   */
  MM_OPERA_HPC_EXPORT [[nodiscard]] std::optional<std::vector<mfem_mgis::real>>
  mergeTemporalSequences(
      mfem_mgis::Context &ctx,
      const std::vector<mfem_mgis::real> &base_times,
      const std::vector<mfem_mgis::real> &knot_times,
      const mfem_mgis::real tolerance = mfem_mgis::real{1e-12}) noexcept;

  /*!
   * \brief build a temporal sequence directly from sorted loading-history knots
   * (prepending `0` if `knot_times.front() > 0`)
   * \param[in, out] ctx: execution context
   * \param[in] knot_times: non-negative, strictly ascending knot timestamps
   * \return temporal sequence on success, invalid optional otherwise
   */
  MM_OPERA_HPC_EXPORT [[nodiscard]] std::optional<std::vector<mfem_mgis::real>>
  buildTemporalSequencesFromKnots(
      mfem_mgis::Context &ctx,
      const std::vector<mfem_mgis::real> &knot_times) noexcept;

  /*!
   * \brief build a temporal sequence from the union of multiple loading-history
   * knot lists (prepending `0` if the earliest knot is `> 0`), sorted and
   * deduplicated within relative `tolerance`. Runs up to the maximum final
   * timestamp across all provided knot lists.
   * \param[in, out] ctx: execution context
   * \param[in] knot_lists: non-empty list of non-empty, non-negative, strictly
   * ascending knot timestamp vectors
   * \param[in] tolerance: relative deduplication tolerance
   * \return temporal sequence on success, invalid optional otherwise
   */
  MM_OPERA_HPC_EXPORT [[nodiscard]] std::optional<std::vector<mfem_mgis::real>>
  buildTemporalSequencesFromKnotLists(
      mfem_mgis::Context &ctx,
      const std::vector<std::vector<mfem_mgis::real>> &knot_lists,
      const mfem_mgis::real tolerance = mfem_mgis::real{1e-12}) noexcept;

}  // end of namespace mm_opera_hpc

#endif /* LIB_MM_OPERA_HPC_LOADINGHISTORY_HXX */
