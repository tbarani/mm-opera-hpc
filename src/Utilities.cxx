/*!
 * \file   Utilities.cxx
 * \brief
 * \author Thomas Helfer
 * \date   21/09/2025
 */

#include <cassert>
#include <utility>
#include <sys/resource.h>
#include "MFEMMGIS/Profiler.hxx"
#include "MFEMMGIS/AbstractBehaviourIntegrator.hxx"
#include "MFEMMGIS/AbstractNonLinearEvolutionProblem.hxx"
#include "MFEMMGIS/QPEvaluator/QPEvaluators.hxx"
#include "MFEMMGIS/NonLinearEvolutionProblemImplementation.hxx"
#include "MFEMMGIS/PeriodicNonLinearEvolutionProblem.hxx"
#include "MM_OPERA_HPC/Utilities.hxx"

namespace mm_opera_hpc {

  void printMeshInformation(
      mgis::Context &ctx,
      mfem_mgis::PeriodicNonLinearEvolutionProblem &problem) {
    CatchTimeSection(ctx, "common::print_mesh_information");

    using mfem_mgis::Profiler::Utils::Message;
    using mfem_mgis::Profiler::Utils::sum;

    auto &fespace = problem.getImplementation<true>().getFiniteElementSpace();
    // getMesh
    auto mesh = fespace.GetMesh();

    // get the number of vertices
    int64_t numbers_of_vertices_local = mesh->GetNV();
    int64_t numbers_of_vertices = sum(numbers_of_vertices_local);

    // get the number of elements
    int64_t numbers_of_elements_local = mesh->GetNE();
    int64_t numbers_of_elements = sum(numbers_of_elements_local);

    // get the element size
    const mfem_mgis::real h = mesh->GetElementSize(0);

    // get n dofs
    int64_t unknowns_local = fespace.GetTrueVSize();
    int64_t unknowns = sum(unknowns_local);

    Message("Info problem: number of vertices -> ", numbers_of_vertices);
    Message("Info problem: number of elements -> ", numbers_of_elements);
    Message("Info problem: element size -> ", h);
    Message("Info problem: number of finite element unknowns: ", unknowns);
  }

  // display information
  static long get_memory_checkpoint() {
    rusage obj;
    int who = 0;
    [[maybe_unused]] auto test = getrusage(who, &obj);
    assert((test = -1) && "error: getrusage has failed");
    long res;
    MPI_Reduce(&(obj.ru_maxrss), &(res), 1, MPI_LONG, MPI_SUM, 0,
               MPI_COMM_WORLD);
    return res;
  };

  void printMemoryFootprint(std::string_view msg) noexcept {
    long mem = get_memory_checkpoint();
    double m = double(mem) * 1e-6;  // conversion kb to Gb
    mfem_mgis::Profiler::Utils::Message(msg, " memory footprint: ", m, " GB");
  }

  std::array<mfem_mgis::real, 3u> computeMacroscopicCauchyStress(
      mfem_mgis::attributes::MayAbort,
      mfem_mgis::Context &ctx,
      mfem_mgis::PeriodicNonLinearEvolutionProblem &problem,
      const std::array<mfem_mgis::real, 3u> &F) {
    auto or_die = ctx.getFatalFailureHandler();
    // integrals of the diagonal components of the First Piola-Kirchhoff stress
    auto pk1_integral = std::array<mfem_mgis::real, 3u>{};
    auto volume = mfem_mgis::real{};
    // get pk1 integral and volume on all materials
    const auto [pk1_integrals, volumes] =
        mfem_mgis::computeMeanThermodynamicForcesValues<true>(
            ctx, problem.template getImplementation<true>()) |
        or_die;
    for (const auto &m : problem.getAssignedMaterialsIdentifiers()) {
      volume += volumes[m];
      pk1_integral[0] += pk1_integrals[m][0];
      pk1_integral[1] += pk1_integrals[m][1];
      pk1_integral[2] += pk1_integrals[m][2];
    }
    assert(volume > 0.0);
    MPI_Allreduce(MPI_IN_PLACE, &volume, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, pk1_integral.data(), 3, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    const auto pk1 = std::array<mfem_mgis::real, 3u>{pk1_integral[0] / volume,
                                                     pk1_integral[1] / volume,
                                                     pk1_integral[2] / volume};
    const auto det = F[0] * F[1] * F[2];
    return {pk1[0] * F[0] / det, pk1[1] * F[1] / det, pk1[2] * F[2] / det};
  }  // end of computeMacroscopicCauchyStress

  bool setUniformExternalStateVariableEvolution(
      mfem_mgis::Context &ctx,
      mfem_mgis::AbstractNonLinearEvolutionProblem &problem,
      std::string_view name,
      std::function<mfem_mgis::real(mfem_mgis::real)> evolution) noexcept {
    if (!evolution) {
      return ctx.registerErrorMessage(
          "setUniformExternalStateVariableEvolution: empty evolution function");
    }
    const auto mat_ids = problem.getAssignedMaterialsIdentifiers();
    if (mat_ids.empty()) {
      return ctx.registerErrorMessage(
          "setUniformExternalStateVariableEvolution: no assigned materials in "
          "problem");
    }
    for (const auto mat_id : mat_ids) {
      const auto onbi = problem.getNumberOfBehaviourIntegrators(ctx, mat_id);
      if (mfem_mgis::isInvalid(onbi)) {
        return false;
      }
      for (mfem_mgis::size_type b = 0; b != *onbi; ++b) {
        auto obi = problem.getBehaviourIntegrator(ctx, mat_id, b);
        if (mfem_mgis::isInvalid(obi)) {
          return false;
        }
        const auto &qspace = obi->getPartialQuadratureSpace();
        auto eval_bts = mfem_mgis::make_shared<mfem_mgis::UniformScalarQPEvaluator>(
            ctx, qspace, evolution, mfem_mgis::bts);
        if (mfem_mgis::isInvalid(eval_bts)) {
          return false;
        }
        auto eval_ets = mfem_mgis::make_shared<mfem_mgis::UniformScalarQPEvaluator>(
            ctx, qspace, evolution, mfem_mgis::ets);
        if (mfem_mgis::isInvalid(eval_ets)) {
          return false;
        }
        if (!obi->setExternalStateVariable(ctx, name, std::move(eval_bts),
                                           mfem_mgis::bts)) {
          return false;
        }
        if (!obi->setExternalStateVariable(ctx, name, std::move(eval_ets),
                                           mfem_mgis::ets)) {
          return false;
        }
      }
    }
    return true;
  }  // end of setUniformExternalStateVariableEvolution

}  // end of namespace mm_opera_hpc
