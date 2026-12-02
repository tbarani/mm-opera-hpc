add_library(MMOPERAHPC
        Utilities.cxx
        GrainOrientations.cxx
        LoadingHistory.cxx
        MacroscopicElasticMaterialProperties.cxx
        UniaxialMacroscopicStressPeriodicSimulation.cxx
        ImposedMacroscopicStrainPeriodicSimulation.cxx)

target_include_directories(MMOPERAHPC
   PUBLIC
   ${PROJECT_SOURCE_DIR}/include
   ${TFEL_INCLUDE_PATH})

target_link_libraries(MMOPERAHPC
 PUBLIC mfem-mgis::MFEMMGIS ${TFELException})
