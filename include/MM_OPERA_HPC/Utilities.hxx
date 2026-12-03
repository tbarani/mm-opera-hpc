/*!
 * \file   Utilities.hxx
 * \brief
 * \author Thomas Helfer
 * \date   21/09/2025
 */

#ifndef LIB_MM_OPERA_HPC_UTILITIES_HXX
#define LIB_MM_OPERA_HPC_UTILITIES_HXX

#include <array>
#include <functional>
#include <string_view>
#include "MGIS/Context.hxx"
#include "MM_OPERA_HPC/Config.hxx"

namespace mfem_mgis {

  struct AbstractNonLinearEvolutionProblem;
  struct PeriodicNonLinearEvolutionProblem;

}  // end of namespace mfem_mgis

namespace mm_opera_hpc {

  MM_OPERA_HPC_EXPORT void printMeshInformation(
      mgis::Context &, mfem_mgis::PeriodicNonLinearEvolutionProblem &);

  MM_OPERA_HPC_EXPORT void printMemoryFootprint(std::string_view) noexcept;

  /*!
   * \brief compute the diagonal components of the macroscopic Cauchy stress
   * \param[in, out] ctx: execution context
   * \param[in] problem: periodic non-linear evolution problem
   * \param[in] F: diagonal components of the macroscopic deformation gradient
   */
  MM_OPERA_HPC_EXPORT [[nodiscard]] std::array<mfem_mgis::real, 3u>
  computeMacroscopicCauchyStress(
      mfem_mgis::attributes::MayAbort,
      mfem_mgis::Context &ctx,
      mfem_mgis::PeriodicNonLinearEvolutionProblem &problem,
      const std::array<mfem_mgis::real, 3u> &F);

  /*!
   * \brief attach a uniform time-varying scalar external state variable
   * evolution to every behaviour integrator of every assigned material in
   * `problem` using `mfem_mgis::UniformScalarQPEvaluator` (for both beginning
   * and end of time step).
   * \param[in, out] ctx: execution context
   * \param[in, out] problem: non-linear evolution problem
   * \param[in] name: name of the external state variable (e.g. `"Temperature"`)
   * \param[in] evolution: stateless scalar evolution callback `v(t)`
   * \return true on success, false otherwise
   */
  MM_OPERA_HPC_EXPORT [[nodiscard]] bool
  setUniformExternalStateVariableEvolution(
      mfem_mgis::Context &ctx,
      mfem_mgis::AbstractNonLinearEvolutionProblem &problem,
      std::string_view name,
      std::function<mfem_mgis::real(mfem_mgis::real)> evolution) noexcept;

}  // end of namespace mm_opera_hpc

#endif /* LIB_MM_OPERA_HPC_UTILITIES_HXX */
