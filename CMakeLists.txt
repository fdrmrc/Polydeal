cmake_minimum_required(VERSION 3.13.4)

FIND_PACKAGE(deal.II QUIET
  HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR}
)

IF(NOT ${deal.II_FOUND})
  MESSAGE(FATAL_ERROR "\n"
    "*** Could not locate deal.II. ***\n\n"
    "You may want to either pass a flag -DDEAL_II_DIR=/path/to/deal.II to cmake\n"
    "or set an environment variable \"DEAL_II_DIR\" that contains this path."
  )
ENDIF()

# Check the found version and ensure it meets our requirements
MESSAGE(STATUS "Found deal.II version: ${deal.II_VERSION}")
MESSAGE(STATUS "deal.II installation path: ${deal.II_DIR}")
IF(${deal.II_VERSION} VERSION_LESS "9.7.0")
  MESSAGE(FATAL_ERROR "\n"
    "*** deal.II version ${deal.II_VERSION} found, but version 9.7.0 or newer is required. ***\n\n"
    "Please update your deal.II installation to version 9.7.0 or newer."
  )
ELSE()
  MESSAGE(STATUS "deal.II version ${deal.II_VERSION} meets the minimum requirement (>= 9.7.0)")
ENDIF()

# Check before deal.II resets an unsupported build type to its default.
IF(CMAKE_BUILD_TYPE STREQUAL "DebugRelease" AND NOT DEAL_II_BUILD_TYPE STREQUAL "DebugRelease")
  MESSAGE(FATAL_ERROR
    "CMAKE_BUILD_TYPE=DebugRelease requires both Debug and Release libraries. "
    "This deal.II installation provides only ${DEAL_II_BUILD_TYPE}. "
    "Use -DCMAKE_BUILD_TYPE=${DEAL_II_BUILD_TYPE} or point DEAL_II_DIR to a DebugRelease build."
  )
ENDIF()

DEAL_II_INITIALIZE_CACHED_VARIABLES()
PROJECT(polydeal)

IF(DEAL_II_BUILD_TYPE STREQUAL "DebugRelease")
  SET_PROPERTY(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release DebugRelease)
  SET_PROPERTY(CACHE CMAKE_BUILD_TYPE PROPERTY HELPSTRING "Choose Debug, Release, or DebugRelease")
ENDIF()

# DEAL_II_SETUP_TARGET needs an explicit DEBUG or RELEASE for each target.
IF(CMAKE_BUILD_TYPE STREQUAL "DebugRelease")
  SET(POLYDEAL_BUILD_TYPES DEBUG RELEASE)
ELSE()
  STRING(TOUPPER "${CMAKE_BUILD_TYPE}" POLYDEAL_BUILD_TYPES)
ENDIF()
SET(POLYDEAL_SUFFIX_DEBUG ".g")
SET(POLYDEAL_SUFFIX_RELEASE "")

# Trilinos, METIS, and p4est are required
IF(NOT DEAL_II_WITH_TRILINOS OR NOT DEAL_II_WITH_METIS OR NOT DEAL_II_WITH_P4EST)
  IF(NOT DEAL_II_WITH_TRILINOS)
    MESSAGE(STATUS "  - Trilinos: NOT found (required)")
  ENDIF()
  IF(NOT DEAL_II_WITH_METIS)
    MESSAGE(STATUS "  - METIS: NOT found (required)")
  ENDIF()
  IF(NOT DEAL_II_WITH_P4EST)
    MESSAGE(STATUS "  - p4est: NOT found (required)")
  ENDIF()
  MESSAGE(FATAL_ERROR "\n"
    "*** deal.II is missing required dependencies (see above). ***\n\n"
    "Polydeal requires deal.II to be compiled with Trilinos, METIS, and p4est.\n"
    "Please recompile deal.II with -DDEAL_II_WITH_TRILINOS=ON -DDEAL_II_WITH_METIS=ON -DDEAL_II_WITH_P4EST=ON."
  )
ELSE()
  MESSAGE(STATUS "Trilinos, METIS, and p4est support detected.")
ENDIF()

# The Epetra packages of Trilinos are required, including EpetraExt. deal.II 9.7
# always has Epetra, but does not define DEAL_II_TRILINOS_WITH_EPETRA.
IF(NOT DEAL_II_TRILINOS_WITH_EPETRAEXT OR
   (DEFINED DEAL_II_TRILINOS_WITH_EPETRA AND NOT DEAL_II_TRILINOS_WITH_EPETRA))
  MESSAGE(FATAL_ERROR "\n"
    "*** deal.II is missing required Epetra packages of Trilinos. ***\n\n"
    "Please recompile deal.II with a Trilinos that contains Amesos, AztecOO,\n"
    "Epetra, EpetraExt, Ifpack, ML, and Teuchos (version 16 or older)."
  )
ENDIF()

# PETSc is optional. It must use real numbers, not complex ones.
IF(DEAL_II_WITH_PETSC AND NOT DEAL_II_PETSC_WITH_COMPLEX)
  MESSAGE(STATUS "PETSc support detected.")
  IF(DEAL_II_PETSC_WITH_HYPRE)
    MESSAGE(STATUS "hypre support detected in PETSc: BoomerAMG enabled.")
  ELSE()
    MESSAGE(STATUS "hypre support not detected in PETSc: BoomerAMG disabled.")
  ENDIF()
ELSE()
  MESSAGE(STATUS "PETSc support (with real numbers) not detected.")
ENDIF()

IF(DEAL_II_WITH_VTK)
  MESSAGE(STATUS "VTK support detected in deal.II: native polytopal export enabled.")
ELSE()
  MESSAGE(STATUS "VTK support not detected in deal.II: native polytopal export disabled.")
ENDIF()

# Gmsh is optional: version 5 and newer have polytopal meshes that polyDEAL can
# read. Only the folder GMSH_DIR is searched if it is given.
OPTION(POLYDEAL_WITH_GMSH "Read polytopal meshes with the API of Gmsh 5" OFF)
IF(POLYDEAL_WITH_GMSH)
  SET(GMSH_DIR "" CACHE PATH "Folder of Gmsh 5, with include/gmsh.h and lib/libgmsh.so")
  IF(NOT GMSH_DIR)
    SET(GMSH_DIR $ENV{GMSH_DIR})
  ENDIF()
  SET(_gmsh_searched "the default folders")
  IF(GMSH_DIR)
    # Forget what was found in another folder before
    UNSET(GMSH_INCLUDE_DIR CACHE)
    UNSET(GMSH_LIBRARY CACHE)
    SET(_gmsh_search_path PATHS ${GMSH_DIR} NO_DEFAULT_PATH)
    SET(_gmsh_searched ${GMSH_DIR})
  ENDIF()
  FIND_PATH(GMSH_INCLUDE_DIR gmsh.h ${_gmsh_search_path} PATH_SUFFIXES include)
  FIND_LIBRARY(GMSH_LIBRARY gmsh ${_gmsh_search_path} PATH_SUFFIXES lib lib64)
  IF(GMSH_INCLUDE_DIR AND GMSH_LIBRARY)
    FILE(STRINGS ${GMSH_INCLUDE_DIR}/gmsh.h _gmsh_version
      REGEX "#define GMSH_API_VERSION ")
    STRING(REGEX REPLACE ".*\"(.*)\".*" "\\1" _gmsh_version "${_gmsh_version}")
  ENDIF()
  IF("${_gmsh_version}" VERSION_LESS "5.0")
    MESSAGE(FATAL_ERROR "\n"
      "*** POLYDEAL_WITH_GMSH needs the library and headers of Gmsh 5 or newer. ***\n\n"
      "Searched in: ${_gmsh_searched}\n"
      "Found: header folder ${GMSH_INCLUDE_DIR}, library ${GMSH_LIBRARY}, version ${_gmsh_version}.\n"
      "Pass -DGMSH_DIR=/path/to/gmsh to cmake, where this folder contains\n"
      "include/gmsh.h and lib/libgmsh.so, for example the unpacked Gmsh SDK."
    )
  ENDIF()
  MESSAGE(STATUS "Found Gmsh ${_gmsh_version}: ${GMSH_LIBRARY}")

  # Copy the header to a folder of its own: the folder where it was found may
  # also have headers of another version of deal.II.
  CONFIGURE_FILE(${GMSH_INCLUDE_DIR}/gmsh.h ${CMAKE_BINARY_DIR}/gmsh/gmsh.h COPYONLY)

  # deal.II may be linked to Gmsh, too. Programs that load two versions of it
  # crash. The names of the files behind the links contain the version.
  IF(DEAL_II_GMSH_WITH_API)
    IF(NOT DEAL_II_TARGET_CONFIG_INCLUDED)
      INCLUDE(${DEAL_II_TARGET_CONFIG})
      SET(DEAL_II_TARGET_CONFIG_INCLUDED TRUE)
    ENDIF()
    GET_TARGET_PROPERTY(_dealii_gmsh dealii::interface_gmsh INTERFACE_LINK_LIBRARIES)
    GET_FILENAME_COMPONENT(_dealii_gmsh "${_dealii_gmsh}" REALPATH)
    GET_FILENAME_COMPONENT(_dealii_gmsh_name "${_dealii_gmsh}" NAME)
    GET_FILENAME_COMPONENT(_polydeal_gmsh "${GMSH_LIBRARY}" REALPATH)
    GET_FILENAME_COMPONENT(_polydeal_gmsh_name "${_polydeal_gmsh}" NAME)
    IF(NOT "${_dealii_gmsh_name}" STREQUAL "${_polydeal_gmsh_name}")
      MESSAGE(FATAL_ERROR "\n"
        "*** deal.II is linked to another version of Gmsh. ***\n\n"
        "deal.II uses ${_dealii_gmsh},\n"
        "polyDEAL would use ${_polydeal_gmsh}.\n"
        "Use a deal.II that is linked to the same version, or not linked to Gmsh."
      )
    ENDIF()
  ENDIF()
ENDIF()

OPTION(POLYDEAL_COVERAGE "Instrument the library and its tests to measure code coverage" OFF)
IF(POLYDEAL_COVERAGE)
  IF(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    MESSAGE(FATAL_ERROR "POLYDEAL_COVERAGE requires GCC or Clang.")
  ENDIF()
  MESSAGE(STATUS "Code coverage instrumentation enabled.")
ENDIF()

# Define mesh directory path
SET(MESH_DIR "${CMAKE_SOURCE_DIR}/meshes")
MESSAGE(STATUS "Mesh directory: ${MESH_DIR}")

# Enable testing and descent into tests/ subdirectory:
ENABLE_TESTING()
INCLUDE_DIRECTORIES(${CMAKE_SOURCE_DIR}/include)

ADD_SUBDIRECTORY(source)
ADD_SUBDIRECTORY(examples)
ADD_SUBDIRECTORY(test/polydeal)
