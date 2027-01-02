// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) XXXX - YYYY by the polyDEAL authors
//
// This file is part of the polyDEAL library.
//
// Detailed license information governing the source code
// can be found in LICENSE.md at the top level directory.
//
// -----------------------------------------------------------------------------


#ifndef linear_algebra_h
#define linear_algebra_h

#include <deal.II/lac/generic_linear_algebra.h>

/**
 * The parallel linear algebra classes of the examples: LA::MPI::SparseMatrix,
 * LA::MPI::Vector, LA::MPI::PreconditionAMG and so on are those of Trilinos.
 *
 * To use PETSc instead, add this line to the program before it includes this
 * file, similar to step-40 of deal.II:
 * @code
 * #define FORCE_USE_OF_PETSC
 * @endcode
 * Where the two backends need different code, use the macro USE_PETSC_LA. It is
 * only defined if LA is PETSc.
 */
namespace LA
{
#ifndef FORCE_USE_OF_PETSC
  using namespace dealii::LinearAlgebraTrilinos;
#elif defined(DEAL_II_WITH_PETSC) && !defined(DEAL_II_PETSC_WITH_COMPLEX)
  using namespace dealii::LinearAlgebraPETSc;
#  define USE_PETSC_LA
#else
#  error FORCE_USE_OF_PETSC requires DEAL_II_WITH_PETSC (with real numbers)
#endif
} // namespace LA

#endif
