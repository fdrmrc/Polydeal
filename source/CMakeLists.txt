# src/CMakeLists.txt
SET(_d2_build_types "Release;Debug")
SET(Release_postfix "")
SET(Debug_postfix ".g")

set(_files agglomeration_handler.cc multigrid_amg.cc mapping_box.cc fe_agglodgp.cc)
IF(POLYDEAL_WITH_GMSH)
  LIST(APPEND _files gmsh_polytopal_io.cc)
ENDIF()

FOREACH(_build_type ${_d2_build_types})
  # Postfix to use everywhere
  SET(_p "${${_build_type}_postfix}")
  # Only build this type, if deal.II was compiled with it.
  IF(CMAKE_BUILD_TYPE MATCHES "${_build_type}" AND
      DEAL_II_BUILD_TYPE MATCHES "${_build_type}")
      MESSAGE("-- Found ${_build_type} version of deal.II.")

      # Setup library
      SET(_lib "polydeal${_p}")
      MESSAGE("-- Configuring library ${_lib}")

      ADD_LIBRARY(${_lib} SHARED ${_files})
      IF(POLYDEAL_WITH_GMSH)
        TARGET_COMPILE_DEFINITIONS(${_lib} PUBLIC POLYDEAL_WITH_GMSH)
        TARGET_INCLUDE_DIRECTORIES(${_lib} BEFORE PUBLIC ${CMAKE_BINARY_DIR}/gmsh)
        TARGET_LINK_LIBRARIES(${_lib} ${GMSH_LIBRARY})
        # Lets the installed library find Gmsh
        SET_TARGET_PROPERTIES(${_lib} PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
      ENDIF()

      DEAL_II_SETUP_TARGET(${_lib} ${_BUILD_TYPE})
      INSTALL(TARGETS ${_lib})
    endif()
endforeach()
