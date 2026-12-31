ADD_COMPILE_DEFINITIONS(MESH_DIR="${MESH_DIR}")

# Lets tests require Gmsh with ".with_polydeal_gmsh=true" in the name of
# their output file
SET(DEAL_II_WITH_POLYDEAL_GMSH ${POLYDEAL_WITH_GMSH})

# deal.II registers both variants in a single pass for DebugRelease.
SET(TEST_LIBRARIES_DEBUG polydeal${POLYDEAL_SUFFIX_DEBUG})
SET(TEST_LIBRARIES_RELEASE polydeal${POLYDEAL_SUFFIX_RELEASE})
DEAL_II_PICKUP_TESTS()
