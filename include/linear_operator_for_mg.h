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

#ifndef linear_operator_for_mg_h
#define linear_operator_for_mg_h

#include <deal.II/base/config.h>

#include <deal.II/base/enable_observer_pointer.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/types.h>

#include <deal.II/lac/linear_operator.h>

#include <type_traits>

DEAL_II_NAMESPACE_OPEN

/**
 * A deal.II LinearOperator that can be used as level matrix type in multigrid
 * smoothers, e.g. as the @p MatrixType of PreconditionChebyshev.
 *
 * A plain LinearOperator cannot be used there, since PreconditionChebyshev
 * stores the matrix in an ObserverPointer (which requires the pointee to be
 * derived from EnableObserverPointer) and queries its size through m() and
 * n(). This class adds exactly these features and nothing else. Everything
 * else (vmult(), composition, transpose_operator(), PackagedOperation, ...)
 * is the standard deal.II LinearOperator functionality.
 *
 * Objects of this type are typically created through linear_operator_mg(),
 * which also sets the sizes. The result of LinearOperator expressions can be
 * assigned directly, in which case m() and n() return zero unless the sizes
 * are set by hand through @p n_rows and @p n_cols.
 */
template <typename Range  = Vector<double>,
          typename Domain = Range,
          typename Payload =
            internal::LinearOperatorImplementation::EmptyPayload>
class LinearOperatorMG : public LinearOperator<Range, Domain, Payload>,
                         public EnableObserverPointer
{
public:
  LinearOperatorMG() = default;

  /**
   * Create a LinearOperatorMG from a standard LinearOperator, optionally
   * with its number of rows and columns.
   */
  LinearOperatorMG(const LinearOperator<Range, Domain, Payload> &op,
                   const types::global_dof_index                 n_rows = 0,
                   const types::global_dof_index                 n_cols = 0)
    : LinearOperator<Range, Domain, Payload>(op)
    , n_rows(n_rows)
    , n_cols(n_cols)
  {}

  /**
   * Return the number of rows of this operator.
   */
  types::global_dof_index
  m() const
  {
    return n_rows;
  }

  /**
   * Return the number of columns of this operator.
   */
  types::global_dof_index
  n() const
  {
    return n_cols;
  }

  /**
   * Element access is not available for a LinearOperator. This function only
   * exists because PreconditionChebyshev needs it to compute a diagonal when
   * none is given; always pass the inverse diagonal through
   * PreconditionChebyshev::AdditionalData::preconditioner instead.
   */
  typename Domain::value_type
  el(const types::global_dof_index, const types::global_dof_index) const
  {
    AssertThrow(false,
                ExcMessage("LinearOperatorMG does not provide element access. "
                           "Pass the inverse diagonal to the smoother through "
                           "AdditionalData::preconditioner."));
    return {};
  }

  types::global_dof_index n_rows = 0;

  types::global_dof_index n_cols = 0;
};



/**
 * Wrap @p matrix into a LinearOperatorMG, using the standard deal.II
 * linear_operator() and taking the sizes from <code>matrix.m()</code> and
 * <code>matrix.n()</code>.
 *
 * As for linear_operator(), the returned object stores a reference to
 * @p matrix, which must therefore outlive it.
 */
template <typename Range  = Vector<double>,
          typename Domain = Range,
          typename Matrix>
LinearOperatorMG<Range, Domain>
linear_operator_mg(const Matrix &matrix)
{
  return LinearOperatorMG<Range, Domain>(linear_operator<Range, Domain>(matrix),
                                         matrix.m(),
                                         matrix.n());
}

#ifndef DOXYGEN
// Never capture a reference to a temporary.
template <typename Range  = Vector<double>,
          typename Domain = Range,
          typename Matrix,
          typename = std::enable_if_t<!std::is_lvalue_reference_v<Matrix>>>
LinearOperatorMG<Range, Domain>
linear_operator_mg(Matrix &&) = delete;
#endif

DEAL_II_NAMESPACE_CLOSE

#endif
