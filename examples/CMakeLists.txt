SET(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib")

FILE(GLOB APP_SOURCES ./*.cc)

# This example reads meshes with Gmsh
IF(NOT POLYDEAL_WITH_GMSH)
  LIST(FILTER APP_SOURCES EXCLUDE REGEX "poisson_voronoi_meshes.cc$")
ENDIF()

FOREACH(_source IN LISTS APP_SOURCES)
  GET_FILENAME_COMPONENT(_name ${_source} NAME_WE)

  # Require MUMPS for monodomain examples
  IF(_name STREQUAL "monodomain_DG3D" OR _name STREQUAL "monodomain_DG2D")
    IF(NOT DEAL_II_WITH_MUMPS OR NOT DEAL_II_WITH_HDF5)
      MESSAGE(WARNING "\n"
        "*** The example '${_name}' requires MUMPS and HDF5 support. ***\n\n"
        "Please recompile deal.II with MUMPS and HDF5 enabled for this example to work correctly.\n"
        "To enable MUMPS in deal.II, use -DDEAL_II_WITH_MUMPS=ON when configuring deal.II.\n"
        "To enable HDF5 in deal.II, use -DDEAL_II_WITH_HDF5=ON when configuring deal.II."
      )
    ELSE()
      MESSAGE(STATUS "MUMPS and HDF5 support detected for ${_name}")
    ENDIF()
  ENDIF()

  FOREACH(_build_type IN LISTS POLYDEAL_BUILD_TYPES)
    SET(_suffix "${POLYDEAL_SUFFIX_${_build_type}}")
    SET(_target "${_name}${_suffix}")
    MESSAGE(STATUS "Configuring executable ${_target} (${_source})")

    ADD_EXECUTABLE(${_target} ${_source})
    TARGET_LINK_LIBRARIES(${_target} polydeal${_suffix})
    TARGET_COMPILE_DEFINITIONS(${_target} PRIVATE MESH_DIR="${MESH_DIR}")
    DEAL_II_SETUP_TARGET(${_target} ${_build_type})
    INSTALL(TARGETS ${_target})
  ENDFOREACH()
ENDFOREACH()
