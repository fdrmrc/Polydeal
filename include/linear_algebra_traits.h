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


#ifndef linear_algebra_traits_h
#define linear_algebra_traits_h


#include <deal.II/base/config.h>

#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/petsc_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <type_traits>


namespace dealii::PolyUtils
{
  /**
   * The parallel matrix type that belongs to the vector type @p VectorType, or
   * void if @p VectorType is not a parallel vector of one of the supported
   * linear algebra backends.
   *
   * To support a new backend in the functions of PolyUtils, add its
   * specializations of this class and of is_parallel_matrix below. There are
   * two exceptions: write_to_matrix_market_format() has a separate version for
   * each backend, and fill_interpolation_matrix() supports no backend but
   * Trilinos.
   */
  template <typename VectorType>
  struct ParallelMatrix
  {
    using type = void;
  };

  /**
   * True if @p MatrixType is the parallel matrix of a supported backend. Set up
   * these matrices with
   * @code
   * matrix.reinit(locally_owned_rows,
   *               locally_owned_columns,
   *               dynamic_sparsity_pattern,
   *               communicator);
   * @endcode
   */
  template <typename MatrixType>
  inline constexpr bool is_parallel_matrix = false;

  template <>
  struct ParallelMatrix<TrilinosWrappers::MPI::Vector>
  {
    using type = TrilinosWrappers::SparseMatrix;
  };

  template <>
  inline constexpr bool is_parallel_matrix<TrilinosWrappers::SparseMatrix> =
    true;

#ifdef DEAL_II_WITH_PETSC
  template <>
  struct ParallelMatrix<PETScWrappers::MPI::Vector>
  {
    using type = PETScWrappers::MPI::SparseMatrix;
  };

  template <>
  inline constexpr bool is_parallel_matrix<PETScWrappers::MPI::SparseMatrix> =
    true;
#endif

  /**
   * True if @p VectorType is the parallel vector of a supported backend.
   */
  template <typename VectorType>
  inline constexpr bool is_parallel_vector =
    !std::is_void_v<typename ParallelMatrix<VectorType>::type>;
} // namespace dealii::PolyUtils


#endif
