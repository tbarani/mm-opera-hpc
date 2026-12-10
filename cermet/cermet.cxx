#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string_view>

#include "mfem/fem/datacollection.hpp"
#include "mfem/mesh/mesh.hpp"
#include "mfem/general/socketstream.hpp"
#include "MFEMMGIS/Material.hxx"
#include "MFEMMGIS/NonLinearEvolutionProblemImplementation.hxx"
#include "MFEMMGIS/ParaviewExportIntegrationPointResultsAtNodes.hxx"
#include "MFEMMGIS/PeriodicNonLinearEvolutionProblem.hxx"
#include "MFEMMGIS/Profiler.hxx"
#include "MFEMMGIS/MechanicalPostProcessings.hxx"
#include "MFEMMGIS/LinearSolverFactory.hxx"
#include "MFEMMGIS/L2Projection.hxx"
#include "MM_OPERA_HPC/Utilities.hxx"
#include "MM_OPERA_HPC/GrainOrientations.hxx"
#include "MM_OPERA_HPC/LoadingHistory.hxx"
#include "MM_OPERA_HPC/UniaxialMacroscopicStressPeriodicSimulation.hxx"
#include "MM_OPERA_HPC/ImposedMacroscopicStrainPeriodicSimulation.hxx"

/*
Problem:

This simulation consists of applying a tensile load on a cermet RVE. The cermet
is a polycrystal where each grain has a material ID (from 2 to Nmat) and a
different orientation. A metallic interface is present between the different
polycrystals (material ID 1)

Definition:

- [Crystal] Behavior law: Mono_UO2_Cosh_Jaco3
-- Parameters:
--- Young Modulus = 222.e9
--- Poisson ratio = 0.27
--- Shear Modulus = 54.e9
- [Interface] Behavior law: Norton
-- Parameters (@see law/NortonCr.mfront):
--- Young Modulus = 276e+09
--- Poisson ratio = 0.3
--- A             = 2.5e+11
--- n1            = 4.75
--- Q             = 306.27e+03
--- D0            = 1.55e-5
--- b             = 2.5e-10
- FEM Parameters
-- Element: H1
-- Order: 1
- T_final: 200s
- Number of timesteps: 500

*/

struct TestParameters {
  const char* output_file = "cermet.res";
  const char* mesh_file = "mesh/5grains.msh";
  //  const char *behaviourGrain = "MonoCristal_UO2";
  const char* behaviourGrain = "Mono_UO2_Cosh_Jaco3";
  const char* behaviourMetal = "NortonCr";
  const char* libraryGrain = "src/libBehaviour.so";
  const char* libraryMetal = "src/libBehaviour.so";
  const char* vector_file = "vectors_5grains.txt";
  int order = 1;
  int refinement = 0;
  int parallel_mesh = 0;
  int number_of_partitions = 0;
  int post_processing = 1;  // default value : activated
  //! \brief boolean stating if the von Mises stress of the Cauchy stress is
  //! exported to VTK
  bool export_von_Mises_stress = false;
  //! \brief boolean stating if first eigen stress of the Cauchy stress is
  //! exported to VTK
  bool export_first_eigen_stress = false;
  //! \brief boolean stating if the equivalent viscoplastic strain of the
  //! metallic interface (material ID 1) is exported to VTK
  bool export_equivalent_viscoplastic_strain = false;
  //! \brief number of time steps between two exports of the optional
  //! Paraview fields (equivalent viscoplastic strain, von Mises stress and
  //! first eigen stress)
  int export_frequency = 1;
  int verbosity_level = 0;  // default value : lower level
  int nsteps = 500;
  double duration = 200.;
  //! \brief optional end time of the simulation; when set to a strictly
  //! positive value, the temporal sequence is truncated to end at this time,
  //! which makes it possible to stop the simulation before the end of a
  //! loading history read from a file (negative values disable this option)
  double end_time = -1.;
  double strain_rate = 5e-4;
  const char* strain_rate_file = "";
  const char* strain_rate_interpolation = "linear";
  const char* strain_measure = "engineering";
  const char* macroscopic_strain_file = "";
  double temperature = 1600.;
  const char* temperature_file = "";
  bool use_loading_file_times = false;
  bool use_anderson_acceleration = true;
  int anderson_acceleration_order = 2;
  double anderson_acceleration_damping = 1.;
  double newton_relative_tolerance = 1e-4;
  double newton_absolute_tolerance = -1.;
};

static void parseCommandLineOptions(mfem::OptionsParser& args,
                                    TestParameters& p) {
  args.AddOption(&p.output_file, "", "--macroscopic-stress-output-file",
                 "main output file containing the evolution of the diagonal "
                 "components of the deformation gradient and the  diagonal "
                 "components of the Cauchy stress.");
  args.AddOption(&p.mesh_file, "-m", "--mesh", "Mesh file to use.");
  args.AddOption(&p.order, "-o", "--order",
                 "Finite element order (polynomial degree).");
  args.AddOption(&p.refinement, "-r", "--refinement",
                 "refinement level of the mesh");
  args.AddOption(&p.post_processing, "-p", "--postprocessing",
                 "run post processing step");
  args.AddOption(&p.export_von_Mises_stress, "",
                 "--enable-export-von-Mises-stress", "",
                 "--disable-export-von-Mises-stress",
                 "export the von Mises stress", false);
  args.AddOption(&p.export_first_eigen_stress, "",
                 "--enable-export-first_eigen_stress", "",
                 "--disable-export-first_eigen_stress",
                 "export first eigen stress", false);
  args.AddOption(&p.export_equivalent_viscoplastic_strain, "",
                 "--enable-export-equivalent-viscoplastic-strain", "",
                 "--disable-export-equivalent-viscoplastic-strain",
                 "export the equivalent viscoplastic strain of the metallic "
                 "interface (material ID 1)",
                 false);
  args.AddOption(&p.export_frequency, "", "--export-frequency",
                 "number of time steps between two exports of the optional "
                 "Paraview fields (equivalent viscoplastic strain, von Mises "
                 "stress and first eigen stress)");
  args.AddOption(&p.verbosity_level, "-v", "--verbosity-level",
                 "choose the verbosity level");
  args.AddOption(&p.duration, "-d", "--duration", "choose the duration");
  args.AddOption(&p.nsteps, "-n", "--nstep", "choose the number of steps");
  args.AddOption(&p.end_time, "", "--end-time",
                 "end time of the simulation: the temporal sequence is "
                 "truncated to end at this time, which makes it possible to "
                 "stop the simulation before the end of a loading history "
                 "read from a file (negative values disable this option)");
  args.AddOption(&p.strain_rate, "", "--strain-rate",
                 "constant axial strain rate when no loading file is set");
  args.AddOption(&p.strain_rate_file, "", "--strain-rate-file",
                 "file containing time-varying axial strain rate (t rate)");
  args.AddOption(&p.strain_rate_interpolation, "",
                 "--strain-rate-interpolation",
                 "interpolation between strain-rate knots (linear or constant)");
  args.AddOption(&p.strain_measure, "", "--strain-measure",
                 "strain measure for --strain-rate-file or "
                 "--macroscopic-strain-file (engineering or logarithmic)");
  args.AddOption(&p.macroscopic_strain_file, "", "--macroscopic-strain-file",
                 "file containing time-varying diagonal macroscopic strain "
                 "(t exx eyy ezz)");
  args.AddOption(&p.temperature, "", "--temperature",
                 "constant temperature in Kelvin when --temperature-file is "
                 "not set");
  args.AddOption(&p.temperature_file, "", "--temperature-file",
                 "file containing time-varying temperature in Kelvin (t T)");
  args.AddOption(&p.use_loading_file_times, "",
                 "--enable-loading-file-times", "",
                 "--disable-loading-file-times",
                 "use timestamps from loading file directly instead of "
                 "--duration/--nstep",
                 false);
  args.AddOption(&p.vector_file, "-f", "--file", "Vector file to use");
  args.AddOption(&p.libraryGrain, "-l", "--library", "Material library.");
  args.AddOption(&p.behaviourGrain, "-b", "--behaviour",
                 "Mechanical behaviour.");
  args.AddOption(&p.libraryMetal, "-lb", "--library-boundary",
                 "Chrome layer library.");
  args.AddOption(&p.behaviourMetal, "-bb", "--behaviour-boundary",
                 "Chrome layer Mechanical behaviour.");
  args.AddOption(&p.parallel_mesh, "-pm", "--pmesh", "Serial or parallel mesh");
  args.AddOption(&p.number_of_partitions, "-np", "--nparts",
                 "Number of partitions for partition-only mode");
  args.AddOption(&p.use_anderson_acceleration, "",
                 "--enable-anderson-acceleration", "",
                 "--disable-anderson-acceleration",
                 "use Anderson acceleration for the macroscopic fixed-point "
                 "algorithm",
                 false);
  args.AddOption(&p.anderson_acceleration_order, "", "--anderson-order",
                 "history depth (order) of Anderson acceleration");
  args.AddOption(&p.anderson_acceleration_damping, "", "--anderson-damping",
                 "damping parameter in (0, 1] for Anderson acceleration");
  args.AddOption(&p.newton_relative_tolerance, "", "--newton-rtol",
                 "relative residual tolerance for the microscopic Newton "
                 "solver");
  args.AddOption(&p.newton_absolute_tolerance, "", "--newton-atol",
                 "absolute residual tolerance for the microscopic Newton "
                 "solver (< 0: auto-scaled from elastic modulus and mesh "
                 "size)");
  args.Parse();
  if (!args.Good()) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator())
      args.PrintUsage(std::cout);
    mfem_mgis::finalize();
    exit(args.Help() ? EXIT_SUCCESS : EXIT_FAILURE);
  }
  if (p.mesh_file == nullptr) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator())
      std::cout << "ERROR: Mesh file missing" << std::endl;
    args.PrintUsage(std::cout);
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if (p.export_frequency < 1) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --export-frequency must be strictly positive"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if (p.anderson_acceleration_order < 0) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --anderson-order must be non-negative" << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if ((p.anderson_acceleration_damping <= 0) ||
      (p.anderson_acceleration_damping > 1)) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --anderson-damping must be in (0, 1]" << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if (!std::isfinite(p.newton_relative_tolerance) ||
      (p.newton_relative_tolerance < 0)) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --newton-rtol must be finite and non-negative"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if (!std::isfinite(p.newton_absolute_tolerance)) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --newton-atol must be finite" << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if ((p.newton_relative_tolerance == 0) &&
      (p.newton_absolute_tolerance == 0)) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --newton-rtol and --newton-atol cannot both be zero"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  const bool has_strain_rate_file =
      (p.strain_rate_file != nullptr) && (p.strain_rate_file[0] != '\0');
  const bool has_strain_file = (p.macroscopic_strain_file != nullptr) &&
                               (p.macroscopic_strain_file[0] != '\0');
  const bool has_temperature_file =
      (p.temperature_file != nullptr) && (p.temperature_file[0] != '\0');
  if (!has_temperature_file &&
      (!std::isfinite(p.temperature) || (p.temperature <= 0))) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --temperature must be finite and strictly positive"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if (has_strain_rate_file && has_strain_file) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --strain-rate-file and "
                   "--macroscopic-strain-file cannot be used together"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  const std::string_view interp_view(
      p.strain_rate_interpolation != nullptr ? p.strain_rate_interpolation : "");
  if ((interp_view != "linear") && (interp_view != "constant")) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --strain-rate-interpolation must be 'linear' or "
                   "'constant'"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  const std::string_view measure_view(
      p.strain_measure != nullptr ? p.strain_measure : "");
  if ((measure_view != "engineering") && (measure_view != "logarithmic")) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --strain-measure must be 'engineering' or "
                   "'logarithmic'"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if (p.use_loading_file_times && (!has_strain_rate_file) &&
      (!has_strain_file) && (!has_temperature_file)) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --enable-loading-file-times requires "
                   "--strain-rate-file, --macroscopic-strain-file, or "
                   "--temperature-file"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if ((!p.use_loading_file_times) && ((p.duration <= 0) || (p.nsteps <= 0))) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --duration and --nstep must be strictly positive"
                << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if ((p.end_time == 0) || std::isnan(p.end_time) ||
      ((p.end_time > 0) && (!std::isfinite(p.end_time)))) {
    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      std::cout << "ERROR: --end-time must be a strictly positive finite "
                << "value (negative values disable the option)" << std::endl;
    }
    mfem_mgis::abort(EXIT_FAILURE);
  }
  if (mfem_mgis::isMPIMainProcessForDefaultCommunicator())
    args.PrintOptions(std::cout);
}

static void setup_material_properties(
    mfem_mgis::attributes::MayAbort,
    mfem_mgis::Context& ctx,
    mfem_mgis::PeriodicNonLinearEvolutionProblem& problem,
    TestParameters& p,
    mm_opera_hpc::MacroscopicElasticMaterialProperties& mp,
    const std::function<mfem_mgis::real(mfem_mgis::real)>&
        temperature_evolution) {
  auto or_die = ctx.getFatalFailureHandler();
  // cubic symmetry elasticity
  const double young1 = 222.e9;
  const double young2 = young1;
  const double young3 = young1;
  const double poisson12 = 0.27;
  const double poisson23 = poisson12;
  const double poisson13 = poisson12;
  const double shear12 = 54.e9;
  const double shear23 = shear12;
  const double shear13 = shear12;

  mp.update(young1, poisson12, shear12);  // used by the fixed-point algorithm

  // ceramic
  auto set_temperature = [&ctx, &or_die, &p](auto& m) {
    setExternalStateVariable(ctx, m.s0, "Temperature", p.temperature) | or_die;
    setExternalStateVariable(ctx, m.s1, "Temperature", p.temperature) | or_die;
  };

  auto set_properties_mono =
      [&ctx, &or_die](auto& m, const double yo1, const double yo2,
                      const double yo3, const double po12, const double po23,
                      const double po13, const double sm12, const double sm23,
                      const double sm13) {
        setMaterialProperty(ctx, m.s0, "YoungModulus1", yo1) | or_die;
        setMaterialProperty(ctx, m.s0, "YoungModulus2", yo2) | or_die;
        setMaterialProperty(ctx, m.s0, "YoungModulus3", yo3) | or_die;
        setMaterialProperty(ctx, m.s0, "PoissonRatio12", po12) | or_die;
        setMaterialProperty(ctx, m.s0, "PoissonRatio23", po23) | or_die;
        setMaterialProperty(ctx, m.s0, "PoissonRatio13", po13) | or_die;
        setMaterialProperty(ctx, m.s0, "ShearModulus12", sm12) | or_die;
        setMaterialProperty(ctx, m.s0, "ShearModulus23", sm23) | or_die;
        setMaterialProperty(ctx, m.s0, "ShearModulus13", sm13) | or_die;

        setMaterialProperty(ctx, m.s1, "YoungModulus1", yo1) | or_die;
        setMaterialProperty(ctx, m.s1, "YoungModulus2", yo2) | or_die;
        setMaterialProperty(ctx, m.s1, "YoungModulus3", yo3) | or_die;
        setMaterialProperty(ctx, m.s1, "PoissonRatio12", po12) | or_die;
        setMaterialProperty(ctx, m.s1, "PoissonRatio23", po23) | or_die;
        setMaterialProperty(ctx, m.s1, "PoissonRatio13", po13) | or_die;
        setMaterialProperty(ctx, m.s1, "ShearModulus12", sm12) | or_die;
        setMaterialProperty(ctx, m.s1, "ShearModulus23", sm23) | or_die;
        setMaterialProperty(ctx, m.s1, "ShearModulus13", sm13) | or_die;
      };

  const int nMat =
      getMaterialsAttributes(problem.getFiniteElementDiscretization()).Max();

  const auto vectors = mm_opera_hpc::readVectorsFromFile(p.vector_file);
  if (vectors.size() != 2 * (nMat - 1)) {
    std::cout << vectors.size() << "!=" << 2 * (nMat - 1) << std::endl;
    throw std::invalid_argument(
        "setup_properties : incorrect number of vectors in vector file.");
  }

  // TEST metal
  {
    problem.addBehaviourIntegrator(ctx, "Mechanics", 1, p.libraryMetal,
                                   p.behaviourMetal) |
        or_die;
    auto& metal = problem.getMaterial(ctx, 1, 0) | or_die;
    if (!temperature_evolution) {
      set_temperature(metal);
    }
  }

  for (int grainID = 2; grainID <= nMat; grainID++) {
    problem.addBehaviourIntegrator(ctx, "Mechanics", grainID, p.libraryGrain,
                                   p.behaviourGrain) |
        or_die;
    auto& grain = problem.getMaterial(ctx, grainID, 0) | or_die;
    set_properties_mono(grain, young1, young2, young3, poisson12, poisson23,
                        poisson13, shear12, shear23, shear13);
    if (!temperature_evolution) {
      set_temperature(grain);
    }

    std::array<mfem_mgis::MaterialAxis3D, 2u> r;
    if (grain.b.symmetry == mgis::behaviour::Behaviour::ORTHOTROPIC) {
      r[0] = vectors.at(2 * (grainID - 2));
      r[1] = vectors.at(2 * (grainID - 2) + 1);
      grain.setRotationMatrix(mfem_mgis::RotationMatrix3D{r});
    }
  }

  if (temperature_evolution) {
    mm_opera_hpc::setUniformExternalStateVariableEvolution(
        ctx, problem, "Temperature", temperature_evolution) |
        or_die;
  }
}

static void addOptionalPostProcessings(
    mfem_mgis::attributes::MayAbort,
    mfem_mgis::Context& ctx,
    mfem_mgis::PeriodicNonLinearEvolutionProblem& p,
    const TestParameters& params,
    mfem::ParaViewDataCollection*& exporter,
    mfem::ParaViewDataCollection*& evs_exporter) {
  auto or_die = ctx.getFatalFailureHandler();
  // setup paraview
  exporter = new mfem::ParaViewDataCollection("CermetParaviewOutput");
  exporter->SetDataFormat(mfem::VTKFormat::BINARY);
  exporter->SetMesh(&(p.getFiniteElementDiscretization().getMesh<true>()));

  if (params.export_von_Mises_stress || params.export_first_eigen_stress ||
      params.export_equivalent_viscoplastic_strain) {
    p.getImplementation<true>().addPostProcessing(ctx, [&ctx, &p, &params,
                                                        &exporter,
                                                        &evs_exporter, or_die](
                                                           mfem_mgis::real t,
                                                           mfem_mgis::real dt) {
      static int count = 0;
      const int cycle = count++;
      // the optional fields are exported every --export-frequency time steps
      if ((cycle % params.export_frequency) != 0) {
        return;
      }
      exporter->SetCycle(cycle);
      // the stresses are computed at the end of the time step
      exporter->SetTime(t + dt);
      const int nMat =
          getMaterialsAttributes(p.getFiniteElementDiscretization()).Max();
      // fes = FirstEigenStress
      // vmes = VonMisesEquivalentStress
      std::vector<mfem_mgis::ImmutablePartialQuadratureFunctionView> fesView{};
      std::vector<mfem_mgis::ImmutablePartialQuadratureFunctionView> vmesView{};
      // the functions must outlive the views used by the projections
      std::vector<mfem_mgis::PartialQuadratureFunction> fes_pqfs;
      std::vector<mfem_mgis::PartialQuadratureFunction> vmes_pqfs;
      fes_pqfs.reserve(nMat);
      vmes_pqfs.reserve(nMat);
      auto ets = mfem_mgis::Material::END_OF_TIME_STEP;
      // For each material: the metallic interface and the grains
      for (int i = 1; i <= nMat; i++) {
        auto& m = p.getMaterial(ctx, i, 0) | or_die;
        if (params.export_first_eigen_stress) {
          auto& fes_pqf =
              fes_pqfs.emplace_back(m.getPartialQuadratureSpace(), 1);
          mfem_mgis::computeFirstEigenStress(ctx, fes_pqf, m, ets);
          fesView.push_back(fes_pqf);
        }
        if (params.export_von_Mises_stress) {
          auto& vmes_pqf =
              vmes_pqfs.emplace_back(m.getPartialQuadratureSpace(), 1);
          bool success =
              mfem_mgis::computeVonMisesEquivalentStress(ctx, vmes_pqf, m, ets);
          if (!success) {
            std::cout << "ERROR: computeVonMisesEquivalentStress returns"
                      << " false in addOptionalPostProcessings" << std::endl;
          }
          vmesView.push_back(vmes_pqf);
        }
      }

      // Used by computeL2Projection
      auto& lsf = mfem_mgis::LinearSolverFactory<true>::getFactory();
      auto& fespace =
          p.getFiniteElementDiscretization().getFiniteElementSpace<true>();
      auto linear_solver = lsf.generate(
          ctx, "HyprePCG", fespace,
          mfem_mgis::Parameters{
              {"Preconditioner",
               mfem_mgis::Parameters{{"Name", "HypreDiagScale"}}}});

      // project solutions
      std::optional<mfem_mgis::L2ProjectionResult<true>> fes_projection;
      std::optional<mfem_mgis::L2ProjectionResult<true>> vmes_projection;
      if (params.export_first_eigen_stress) {
        fes_projection =
            mfem_mgis::computeL2Projection<true>(ctx, linear_solver, fesView);
        exporter->RegisterField("FirstEigenStress",
                                fes_projection->result.get());
      }
      if (params.export_von_Mises_stress) {
        vmes_projection =
            mfem_mgis::computeL2Projection<true>(ctx, linear_solver, vmesView);
        exporter->RegisterField("vonMisesStress",
                                vmes_projection->result.get());
      }

      if (params.export_equivalent_viscoplastic_strain) {
        // The EquivalentViscoplasticStrain internal state variable is defined
        // in the metallic interface only (material ID 1). Its L2 projection is
        // thus carried out on the submesh covered by the interface.
        auto& metal = p.getMaterial(ctx, 1, 0) | or_die;
        const auto evs = mfem_mgis::getInternalStateVariable(
            ctx, metal, "EquivalentViscoplasticStrain", ets);
        if (!evs) {
          std::cout << "ERROR: no internal state variable named "
                    << "'EquivalentViscoplasticStrain' in material 1"
                    << std::endl;
        } else {
          std::vector<mfem_mgis::ImmutablePartialQuadratureFunctionView>
              evsView{};
          evsView.push_back(*evs);
          auto evs_projection = mfem_mgis::computeL2Projection<true>(
              ctx, linear_solver, evsView);
          if (!evs_projection) {
            std::cout << "ERROR: failed to project "
                      << "'EquivalentViscoplasticStrain' to nodes"
                      << std::endl;
          } else {
            if (evs_exporter == nullptr) {
              evs_exporter = new mfem::ParaViewDataCollection(
                  "CermetEquivalentViscoplasticStrainOutput");
              evs_exporter->SetDataFormat(mfem::VTKFormat::BINARY);
              if (evs_projection->submesh) {
                evs_exporter->SetMesh(evs_projection->submesh.get());
              } else {
                evs_exporter->SetMesh(
                    &(p.getFiniteElementDiscretization().getMesh<true>()));
              }
            }
            evs_exporter->SetCycle(cycle);
            evs_exporter->SetTime(t + dt);
            evs_exporter->RegisterField("EquivalentViscoplasticStrain",
                                        evs_projection->result.get());
            evs_exporter->Save();
          }
        }
      }

      // save paraview files
      if (params.export_von_Mises_stress || params.export_first_eigen_stress) {
        exporter->Save();
      }
    }) | or_die;
  }
}

void partition_mesh(const std::string& mesh_file,
                    const std::string& output_prefix,
                    const int nparts) {
  std::cout << "[Mesh] Reading " << mesh_file << std::endl;

  mfem::Mesh mesh(mesh_file.c_str(), 1, 1);

  std::cout << "[Mesh] Number of elements: " << mesh.GetNE() << std::endl;

  std::cout << "[Mesh] Partitioning into " << nparts << " parts" << std::endl;

  const int partitioning_method = 1;

  mfem::MeshPartitioner partitioner(mesh, nparts, nullptr, partitioning_method);

  mfem::MeshPart mesh_part;

  for (int i = 0; i < nparts; ++i) {
    partitioner.ExtractPart(i, mesh_part);

    const auto filename = mfem::MakeParFilename(output_prefix, i);

    std::ofstream output(filename);

    MFEM_VERIFY(output.good(), "Cannot open " << filename);

    output.precision(17);
    mesh_part.Print(output);

    output.close();

    MFEM_VERIFY(!output.fail(), "Cannot write " << filename);

    std::cout << "[Mesh] Written partition " << i + 1 << "/" << nparts << ": "
              << filename << std::endl;
  }

  std::cout << "[Mesh] Partitioning completed" << std::endl;
}

int main(int argc, char** argv) {
  using namespace mfem_mgis::Profiler::Utils;  // Use Message
                                               // options treatment
  mfem_mgis::initialize(argc, argv);
  auto ctx = mfem_mgis::Context{};
  auto or_die = ctx.getFatalFailureHandler();
  ctx.enableProfiling(true);

  // get parameters
  TestParameters p;
  mfem::OptionsParser args(argc, argv);
  parseCommandLineOptions(args, p);
  int nprocs = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

  MFEM_VERIFY(p.parallel_mesh >= 0 && p.parallel_mesh <= 3,
              "Invalid mesh mode");

  std::string mesh_filename = p.mesh_file;

  // Standalone partitioning
  if (p.parallel_mesh == 3) {
    MFEM_VERIFY(p.number_of_partitions > 0,
                "Specify the number of partitions with -np");

    const int nparts = p.number_of_partitions;

    const std::string prefix =
        mesh_filename + "." + std::to_string(nparts) + ".mesh.";

    if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
      partition_mesh(mesh_filename, prefix, nparts);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    mfem_mgis::finalize();

    return EXIT_SUCCESS;
  }

  // Generate and/or load partitioned meshes
  if (p.parallel_mesh == 1 || p.parallel_mesh == 2) {
    const std::string prefix =
        mesh_filename + "." + std::to_string(nprocs) + ".mesh.";

    if (p.parallel_mesh == 2) {
      if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
        partition_mesh(mesh_filename, prefix, nprocs);
      }

      MPI_Barrier(MPI_COMM_WORLD);
    }

    mesh_filename = prefix;
  }
  // definition of the nonlinear problem
  auto fed =
      mfem_mgis::construct<mfem_mgis::FiniteElementDiscretization>(
          ctx,
          mfem_mgis::Parameters{
              {"MeshFileName", mesh_filename},
              {"FiniteElementFamily", "H1"},
              {"FiniteElementOrder", p.order},
              {"UnknownsSize", 3},
              {"NumberOfUniformRefinements",
               p.refinement},  // faster for testing
              {"MeshReadMode", p.parallel_mesh ? "Restart" : "FromScratch"},
              {"Parallel", true}}) |
      or_die;
  auto problem =
      mfem_mgis::construct<mfem_mgis::PeriodicNonLinearEvolutionProblem>(ctx,
                                                                         fed) |
      or_die;

  // get problem information
  mm_opera_hpc::printMeshInformation(ctx, problem);
  mm_opera_hpc::printMemoryFootprint("[Building problem]");

  // choix du solver linéaire +
  int verbosity = p.verbosity_level;
  int post_processing = p.post_processing;
  double Tol = 1e-12;
  int defaultMaxNumOfIt = 2000;
  auto solverParameters = mfem_mgis::Parameters{};
  solverParameters.insert(mfem_mgis::may_throw,
                          mfem_mgis::Parameters{{"VerbosityLevel", verbosity}});
  solverParameters.insert(
      mfem_mgis::may_throw,
      mfem_mgis::Parameters{{"MaximumNumberOfIterations", defaultMaxNumOfIt}});
  solverParameters.insert(mfem_mgis::may_throw,
                          mfem_mgis::Parameters{{"Tolerance", Tol}});

  //
  auto preconditionner =
      //    mfem_mgis::Parameters{{"Name", "HypreDiagScale"}};
      mfem_mgis::Parameters{
          {"Name", "HypreBoomerAMG"},
          {"Options", mfem_mgis::Parameters{{"VerbosityLevel", verbosity}}}};
  solverParameters.insert(
      mfem_mgis::may_throw,
      mfem_mgis::Parameters{{"Preconditioner", preconditionner}});
  problem.setLinearSolver(ctx, "HyprePCG", solverParameters) | or_die;
  // problem.setLinearSolver("HypreGMRES", solverParameters);
  // problem.setLinearSolver("MUMPSSolver", {});

  //
  const bool has_temperature_file =
      (p.temperature_file != nullptr) && (p.temperature_file[0] != '\0');
  std::optional<mm_opera_hpc::ScalarTimeHistory> temperature_history;
  std::function<mfem_mgis::real(mfem_mgis::real)> temperature_evolution;
  if (has_temperature_file) {
    temperature_history =
        mm_opera_hpc::ScalarTimeHistory::read(ctx, p.temperature_file) | or_die;
    temperature_evolution =
        temperature_history->buildScalarEvolution(ctx, mfem_mgis::real{0}) |
        or_die;
  }

  mm_opera_hpc::MacroscopicElasticMaterialProperties mp;
  setup_material_properties(mfem_mgis::may_abort, ctx, problem, p, mp,
                            temperature_evolution);

  double local_volume = 0.;
  {
    auto& fespace = problem.getImplementation<true>().getFiniteElementSpace();
    auto* mesh = fespace.GetMesh();
    for (int e = 0; e < mesh->GetNE(); ++e) {
      local_volume += mesh->GetElementVolume(e);
    }
  }
  double total_volume = 0.;
  MPI_Allreduce(&local_volume, &total_volume, 1, MPI_DOUBLE, MPI_SUM,
                MPI_COMM_WORLD);
  const double char_force = mp.Eeff * std::pow(total_volume, 2.0 / 3.0);
  const double effective_newton_atol = (p.newton_absolute_tolerance >= 0.)
                                           ? p.newton_absolute_tolerance
                                           : (1e-11 * char_force);
  Message("Microscopic Newton tolerances: rtol =", p.newton_relative_tolerance,
          ", atol =", effective_newton_atol);

  mfem::ParaViewDataCollection* paraview_exporter = nullptr;
  mfem::ParaViewDataCollection* evs_exporter = nullptr;
  if (post_processing) {
    mfem_mgis::Profiler::Utils::Message("Define post processings");
    problem.addPostProcessing(ctx, "ParaviewExportResults",
                              {{"OutputFileName", "Displacement"}}) |
        or_die;
    problem.addPostProcessing(ctx, "MeanThermodynamicForces",
                              {{"OutputFileName", "avgStress"}}) |
        or_die;
    /* BUG
       problem.addPostProcessing(
       "ParaviewExportIntegrationPointResultsAtNodes",
       {{"OutputFileName", "IntegrationPointOutput"}});
     */
    addOptionalPostProcessings(mfem_mgis::may_abort, ctx, problem, p,
                               paraview_exporter, evs_exporter);
  }
  //
  const auto build_uniform_times = [&p] {
    auto times = std::vector<mfem_mgis::real>{};
    const double dt = p.duration / p.nsteps;
    times.reserve(static_cast<std::size_t>(p.nsteps) + 1u);
    for (int i = 0; i != p.nsteps + 1; ++i) {
      times.push_back(i * dt);
    }
    return times;
  };
  //
  std::ofstream out;
  if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
    out.open(p.output_file);
    if (!out) {
      std::cerr << "can't open output file '" << p.output_file << "'\n";
      mfem_mgis::abort(EXIT_FAILURE);
    }
    out.precision(14);
  }
  //
  const bool has_strain_rate_file =
      (p.strain_rate_file != nullptr) && (p.strain_rate_file[0] != '\0');
  const bool has_strain_file = (p.macroscopic_strain_file != nullptr) &&
                               (p.macroscopic_strain_file[0] != '\0');
  const auto measure = (std::string_view(p.strain_measure) == "logarithmic")
                           ? mm_opera_hpc::StrainMeasure::LOGARITHMIC
                           : mm_opera_hpc::StrainMeasure::ENGINEERING;

  const auto build_temporal_sequences =
      [&](const std::vector<mfem_mgis::real>* mech_knots) {
        // truncate the temporal sequence so that it ends at --end-time when
        // this option is set, which makes it possible to stop the simulation
        // before the end of a loading history read from a file
        const auto truncate = [&p](std::vector<mfem_mgis::real> times) {
          if ((p.end_time <= 0) || times.empty()) {
            return times;
          }
          if (p.end_time > times.back()) {
            if (mfem_mgis::isMPIMainProcessForDefaultCommunicator()) {
              std::cout << "ERROR: --end-time (" << p.end_time
                        << ") exceeds the last time of the temporal sequence ("
                        << times.back() << "); use --duration or extend the "
                        << "loading history" << std::endl;
            }
            mfem_mgis::abort(EXIT_FAILURE);
          }
          while (times.back() > p.end_time) {
            times.pop_back();
          }
          if (times.back() < p.end_time) {
            times.push_back(p.end_time);
          }
          return times;
        };
        if (p.use_loading_file_times) {
          auto knot_lists = std::vector<std::vector<mfem_mgis::real>>{};
          if (mech_knots != nullptr) {
            knot_lists.push_back(*mech_knots);
          }
          if (temperature_history.has_value()) {
            knot_lists.push_back(temperature_history->times);
          }
          return truncate(mm_opera_hpc::buildTemporalSequencesFromKnotLists(
                              ctx, knot_lists) |
                          or_die);
        }
        auto times = build_uniform_times();
        if (mech_knots != nullptr) {
          times =
              mm_opera_hpc::mergeTemporalSequences(ctx, times, *mech_knots) |
              or_die;
        }
        if (temperature_history.has_value()) {
          times = mm_opera_hpc::mergeTemporalSequences(
                      ctx, times, temperature_history->times) |
                  or_die;
        }
        return truncate(times);
      };

  bool success = false;
  if (has_strain_file) {
    const auto strain_history =
        mm_opera_hpc::DiagonalStrainHistory::read(ctx,
                                                  p.macroscopic_strain_file) |
        or_die;
    const auto F =
        strain_history.buildDiagonalDeformationGradientEvolution(ctx, measure) |
        or_die;
    const auto temporal_sequences =
        build_temporal_sequences(&strain_history.times);
    const auto np = mm_opera_hpc::ImposedMacroscopicStrainPeriodicSimulation::
        NumericalParameters{
            .microscopic_equilibrium_relative_tolerance =
                p.newton_relative_tolerance,
            .microscopic_equilibrium_absolute_tolerance =
                effective_newton_atol};
    mm_opera_hpc::ImposedMacroscopicStrainPeriodicSimulation s(problem, F, np);
    success = s.run(ctx, out, temporal_sequences);
  } else {
    std::function<mfem_mgis::real(mfem_mgis::real)> Fzz;
    std::vector<mfem_mgis::real> temporal_sequences;
    if (has_strain_rate_file) {
      const auto rate_history =
          mm_opera_hpc::ScalarTimeHistory::read(ctx, p.strain_rate_file) |
          or_die;
      const auto interp =
          (std::string_view(p.strain_rate_interpolation) == "constant")
              ? mm_opera_hpc::StrainRateInterpolation::CONSTANT
              : mm_opera_hpc::StrainRateInterpolation::LINEAR;
      Fzz = rate_history.buildAxialDeformationGradientFromStrainRate(
                ctx, interp, measure) |
            or_die;
      temporal_sequences = build_temporal_sequences(&rate_history.times);
    } else {
      Fzz = [&p](const mfem_mgis::real ets) {
        return 1 + p.strain_rate * ets;
      };
      temporal_sequences = build_temporal_sequences(nullptr);
    }
    const auto np = mm_opera_hpc::UniaxialMacroscopicStressPeriodicSimulation::
        NumericalParameters{
            .microscopic_equilibrium_relative_tolerance =
                p.newton_relative_tolerance,
            .microscopic_equilibrium_absolute_tolerance =
                effective_newton_atol,
            .macroscopic_elastic_material_properties = mp,
            .use_anderson_acceleration = p.use_anderson_acceleration,
            .anderson_acceleration_order =
                static_cast<std::size_t>(p.anderson_acceleration_order),
            .anderson_acceleration_damping = p.anderson_acceleration_damping};
    mm_opera_hpc::UniaxialMacroscopicStressPeriodicSimulation s(
        problem, Fzz, np, post_processing);
    success = s.run(ctx, out, temporal_sequences);
  }

  if (paraview_exporter != nullptr) {
    delete paraview_exporter;
  }
  if (evs_exporter != nullptr) {
    delete evs_exporter;
  }
  //
  mm_opera_hpc::printMemoryFootprint("[End]");
  mfem_mgis::Profiler::OutputManager::printTimeTable(ctx);
  return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
