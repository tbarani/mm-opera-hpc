/*!
 * \file   src/ImposedMacroscopicStrainPeriodicSimulation.cxx
 * \brief  Implementation of ImposedMacroscopicStrainPeriodicSimulation
 * \date   02/12/2026
 */

#include <span>
#include <cmath>
#include <tuple>
#include <algorithm>
#include "MFEMMGIS/Profiler.hxx"
#include "MFEMMGIS/Simulation.hxx"
#include "MFEMMGIS/PeriodicNonLinearEvolutionProblem.hxx"
#include "MM_OPERA_HPC/Utilities.hxx"
#include "MM_OPERA_HPC/ImposedMacroscopicStrainPeriodicSimulation.hxx"

namespace mm_opera_hpc {

  ImposedMacroscopicStrainPeriodicSimulation::
      ImposedMacroscopicStrainPeriodicSimulation(
          mfem_mgis::PeriodicNonLinearEvolutionProblem &p,
          const std::function<
              std::array<mfem_mgis::real, 3u>(mfem_mgis::real)> F,
          const NumericalParameters &np) noexcept
      : problem(p),
        imposed_diagonal_deformation_gradient(F),
        numerical_parameters(np) {}  // end of ImposedMacroscopicStrainPeriodicSimulation

  bool ImposedMacroscopicStrainPeriodicSimulation::run(
      mfem_mgis::Context &ctx,
      std::ostream &out,
      const std::vector<mfem_mgis::real> &temporal_sequences) noexcept {
    using namespace mfem_mgis::Profiler::Utils;
    CatchTimeSection(ctx, "ImposedMacroscopicStrainPeriodicSimulation::run");

    if (!this->imposed_diagonal_deformation_gradient) {
      Message("error: empty imposed deformation gradient function.");
      return ctx.registerErrorMessage(
          "ImposedMacroscopicStrainPeriodicSimulation::run: "
          "empty imposed deformation gradient function");
    }
    if (temporal_sequences.size() < 2u) {
      Message("error: temporal_sequences must contain at least two timestamps.");
      return ctx.registerErrorMessage(
          "ImposedMacroscopicStrainPeriodicSimulation::run: "
          "temporal_sequences must contain at least two timestamps");
    }
    for (std::size_t i = 0; i != temporal_sequences.size(); ++i) {
      if (!std::isfinite(temporal_sequences[i]) ||
          ((i > 0) && (temporal_sequences[i] <= temporal_sequences[i - 1]))) {
        Message(
            "error: temporal_sequences must be finite and strictly "
            "increasing.");
        return ctx.registerErrorMessage(
            "ImposedMacroscopicStrainPeriodicSimulation::run: "
            "temporal_sequences must be finite and strictly increasing");
      }
    }

    for (const auto t : temporal_sequences) {
      const auto F = this->imposed_diagonal_deformation_gradient(t);
      for (std::size_t c = 0; c != 3u; ++c) {
        if (!std::isfinite(F[c]) || (F[c] <= mfem_mgis::real{0})) {
          Message(
              "error: imposed strain yields invalid diagonal deformation "
              "gradient.");
          return ctx.registerErrorMessage(
              "ImposedMacroscopicStrainPeriodicSimulation::run: "
              "imposed strain yields non-positive or non-finite diagonal "
              "deformation gradient");
        }
      }
    }

    this->problem.setMacroscopicGradientsEvolution([this](const double t) {
      const auto F = this->imposed_diagonal_deformation_gradient(t);
      auto ret = std::vector<mfem_mgis::real>(9, mfem_mgis::real{});
      std::copy(F.begin(), F.end(), ret.begin());
      return ret;
    });

    const auto &np = this->numerical_parameters;
    if (!std::isfinite(np.microscopic_equilibrium_relative_tolerance) ||
        (np.microscopic_equilibrium_relative_tolerance < mfem_mgis::real{0}) ||
        !std::isfinite(np.microscopic_equilibrium_absolute_tolerance) ||
        (np.microscopic_equilibrium_absolute_tolerance < mfem_mgis::real{0})) {
      Message(
          "error: microscopic equilibrium tolerances must be finite and "
          "non-negative.");
      return ctx.registerErrorMessage(
          "ImposedMacroscopicStrainPeriodicSimulation::run: "
          "microscopic equilibrium tolerances must be finite and non-negative");
    }
    if (!this->problem.setSolverParameters(
            ctx,
            {{"VerbosityLevel", np.microscopic_equilibrium_verbosity_level},
             {"MaximumNumberOfIterations",
              np.microscopic_equilibrium_maximum_number_of_iterations},
             {"RelativeTolerance",
              np.microscopic_equilibrium_relative_tolerance},
             {"AbsoluteTolerance",
              np.microscopic_equilibrium_absolute_tolerance}})) {
      Message("error: setSolverParameters failed.");
      return false;
    }

    if (!this->post_processing_registered) {
      if (!this->problem.addPostProcessing(
              ctx, [this](const mfem_mgis::real bts,
                          const mfem_mgis::real dt) {
                if ((dt <= mfem_mgis::real{0}) ||
                    mfem_mgis::isInvalid(this->active_context)) {
                  return;
                }
                const auto ets = bts + dt;
                const auto F = this->imposed_diagonal_deformation_gradient(ets);
                const auto S = computeMacroscopicCauchyStress(
                    mfem_mgis::may_abort, *(this->active_context),
                    this->problem, F);
                if (mfem_mgis::isMPIMainProcessForDefaultCommunicator() &&
                    mfem_mgis::isValid(this->active_output)) {
                  *(this->active_output)
                      << ets << " "                                 //
                      << F[0] << " " << F[1] << " " << F[2] << " "  //
                      << S[0] << " " << S[1] << " " << S[2] << std::endl;
                }
                Message("Solution at time", ets, ":", F[0], F[1], F[2], S[0],
                        S[1], S[2]);
              })) {
        Message("error: addPostProcessing failed.");
        return false;
      }
      this->post_processing_registered = true;
    }

    struct ContextGuard {
      mfem_mgis::OptionalReference<mfem_mgis::Context> &ctx_slot;
      mfem_mgis::OptionalReference<std::ostream> &out_slot;
      ContextGuard(mfem_mgis::OptionalReference<mfem_mgis::Context> &c_slot,
                   mfem_mgis::OptionalReference<std::ostream> &o_slot,
                   mfem_mgis::Context &c,
                   std::ostream &o) noexcept
          : ctx_slot(c_slot), out_slot(o_slot) {
        this->ctx_slot = mfem_mgis::OptionalReference<mfem_mgis::Context>{&c};
        this->out_slot = mfem_mgis::OptionalReference<std::ostream>{&o};
      }
      ContextGuard(const ContextGuard &) = delete;
      ContextGuard &operator=(const ContextGuard &) = delete;
      ~ContextGuard() noexcept {
        this->ctx_slot = mfem_mgis::OptionalReference<mfem_mgis::Context>{};
        this->out_slot = mfem_mgis::OptionalReference<std::ostream>{};
      }
    };  // end of struct ContextGuard

    const auto times =
        mfem_mgis::construct<mfem_mgis::Simulation::TimesDescription>(
            ctx, std::span<const mfem_mgis::real>(temporal_sequences.data(),
                                                  temporal_sequences.size()));
    if (mfem_mgis::isInvalid(times)) {
      Message("error: invalid temporal sequences description.");
      return false;
    }

    auto simulation = mfem_mgis::construct<mfem_mgis::Simulation>(
        ctx, this->problem, *times);
    if (mfem_mgis::isInvalid(simulation)) {
      Message("error: failed to construct simulation.");
      return false;
    }

    ContextGuard guard(this->active_context, this->active_output, ctx, out);
    const auto [status, output] = simulation->run(ctx);
    std::ignore = output;
    if (status.shallStop()) {
      Message("error: imposed macroscopic strain simulation failed.");
      return ctx.registerErrorMessage(
          "ImposedMacroscopicStrainPeriodicSimulation::run: "
          "simulation failed");
    }
    return true;
  }  // end of run

}  // end of namespace mm_opera_hpc
