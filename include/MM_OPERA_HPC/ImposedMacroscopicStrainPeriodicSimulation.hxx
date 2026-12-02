/*!
 * \file   MM_OPERA_HPC/ImposedMacroscopicStrainPeriodicSimulation.hxx
 * \brief  Periodic simulation with imposed time-varying diagonal macroscopic
 *         deformation gradient
 * \date   02/12/2026
 */

#ifndef LIB_MM_OPERA_HPC_IMPOSEDMACROSCOPICSTRAINPERIODICSIMULATION_HXX
#define LIB_MM_OPERA_HPC_IMPOSEDMACROSCOPICSTRAINPERIODICSIMULATION_HXX

#include <array>
#include <vector>
#include <ostream>
#include <functional>
#include "MGIS/Context.hxx"
#include "MM_OPERA_HPC/Config.hxx"

namespace mfem_mgis {

  // forward declaration
  struct PeriodicNonLinearEvolutionProblem;

}  // end of namespace mfem_mgis

namespace mm_opera_hpc {

  /*!
   * \brief periodic homogenization simulation where the diagonal components
   * `(Fxx(t), Fyy(t), Fzz(t))` of the macroscopic deformation gradient are
   * prescribed as a function of time, while off-diagonal components are zero.
   *
   * Time stepping is delegated to `mfem_mgis::Simulation`.
   */
  struct MM_OPERA_HPC_EXPORT ImposedMacroscopicStrainPeriodicSimulation {
    /*!
     * \brief numerical parameters for the microscopic equilibrium problem
     */
    struct MM_OPERA_HPC_EXPORT NumericalParameters {
      const mfem_mgis::size_type microscopic_equilibrium_verbosity_level =
          mfem_mgis::size_type{1};
      const mfem_mgis::size_type
          microscopic_equilibrium_maximum_number_of_iterations{20};
      const mfem_mgis::real microscopic_equilibrium_relative_tolerance =
          mfem_mgis::real{1e-4};
      const mfem_mgis::real microscopic_equilibrium_absolute_tolerance =
          mfem_mgis::real{0};
    };  // end of struct NumericalParameters
    /*!
     * \brief constructor
     * \param[in, out] p: periodic non-linear evolution problem
     * \param[in] F: function returning diagonal `(Fxx, Fyy, Fzz)` at time `t`
     * \param[in] np: numerical parameters
     */
    ImposedMacroscopicStrainPeriodicSimulation(
        mfem_mgis::PeriodicNonLinearEvolutionProblem &p,
        const std::function<std::array<mfem_mgis::real, 3u>(mfem_mgis::real)>
            F,
        const NumericalParameters &np) noexcept;
    //! \brief deleted move constructor
    ImposedMacroscopicStrainPeriodicSimulation(
        ImposedMacroscopicStrainPeriodicSimulation &&) = delete;
    //! \brief deleted copy constructor
    ImposedMacroscopicStrainPeriodicSimulation(
        const ImposedMacroscopicStrainPeriodicSimulation &) = delete;
    //! \brief deleted move assignment
    ImposedMacroscopicStrainPeriodicSimulation &operator=(
        ImposedMacroscopicStrainPeriodicSimulation &&) = delete;
    //! \brief deleted copy assignment
    ImposedMacroscopicStrainPeriodicSimulation &operator=(
        const ImposedMacroscopicStrainPeriodicSimulation &) = delete;
    /*!
     * \brief run the simulation over the given temporal sequences
     * \param[in, out] ctx: execution context
     * \param[in, out] out: output stream for `(t, Fxx, Fyy, Fzz, Sxx, Syy,
     * Szz)`
     * \param[in] temporal_sequences: sorted ascending sequence timestamps
     * \pre the times must be sorted in strictly ascending order
     * \return true on success, false otherwise
     */
    [[nodiscard]] bool run(
        mfem_mgis::Context &ctx,
        std::ostream &out,
        const std::vector<mfem_mgis::real> &temporal_sequences) noexcept;
    //! \brief destructor
    ~ImposedMacroscopicStrainPeriodicSimulation() noexcept = default;

   private:
    //! \brief underlying periodic problem
    mfem_mgis::PeriodicNonLinearEvolutionProblem &problem;
    //! \brief prescribed diagonal deformation gradient `(Fxx, Fyy, Fzz)` vs time
    std::function<std::array<mfem_mgis::real, 3u>(mfem_mgis::real)>
        imposed_diagonal_deformation_gradient;
    //! \brief numerical parameters
    const NumericalParameters numerical_parameters;
    //! \brief true once the macroscopic stress output callback is registered
    bool post_processing_registered = false;
    //! \brief active context during `run()`
    mfem_mgis::OptionalReference<mfem_mgis::Context> active_context;
    //! \brief active output stream during `run()`
    mfem_mgis::OptionalReference<std::ostream> active_output;
  };  // end of struct ImposedMacroscopicStrainPeriodicSimulation

}  // end of namespace mm_opera_hpc

#endif /* LIB_MM_OPERA_HPC_IMPOSEDMACROSCOPICSTRAINPERIODICSIMULATION_HXX */
