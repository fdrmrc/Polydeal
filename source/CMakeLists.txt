SET(_files agglomeration_handler.cc multigrid_amg.cc mapping_box.cc)
IF(POLYDEAL_WITH_GMSH)
  LIST(APPEND _files gmsh_polytopal_io.cc)
ENDIF()

FOREACH(_build_type IN LISTS POLYDEAL_BUILD_TYPES)
  SET(_lib "polydeal${POLYDEAL_SUFFIX_${_build_type}}")
  MESSAGE(STATUS "Configuring library ${_lib}")
  ADD_LIBRARY(${_lib} SHARED ${_files})

  # The library, examples and tests must agree on debug checks in headers.
  IF(_build_type STREQUAL "DEBUG")
    TARGET_COMPILE_DEFINITIONS(${_lib} PUBLIC AGGLO_DEBUG)
  ENDIF()

  IF(POLYDEAL_WITH_GMSH)
    TARGET_COMPILE_DEFINITIONS(${_lib} PUBLIC POLYDEAL_WITH_GMSH)
    TARGET_INCLUDE_DIRECTORIES(${_lib} BEFORE PUBLIC ${CMAKE_BINARY_DIR}/gmsh)
    TARGET_LINK_LIBRARIES(${_lib} ${GMSH_LIBRARY})
    # Lets the installed library find Gmsh
    SET_TARGET_PROPERTIES(${_lib} PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
  ENDIF()

  # Most of the library is in headers, so whatever includes them must be
  # instrumented, too. Atomic updates keep the counters valid with threads.
  IF(POLYDEAL_COVERAGE)
    TARGET_COMPILE_OPTIONS(${_lib} PUBLIC --coverage -fprofile-update=atomic)
    TARGET_LINK_OPTIONS(${_lib} PUBLIC --coverage)
  ENDIF()

  DEAL_II_SETUP_TARGET(${_lib} ${_build_type})
  INSTALL(TARGETS ${_lib})
ENDFOREACH()
