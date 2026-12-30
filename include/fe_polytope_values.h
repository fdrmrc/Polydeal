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


#ifndef fe_polytope_values_h
#define fe_polytope_values_h

#include <deal.II/base/config.h>

#include <deal.II/base/array_view.h>
#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/observer_pointer.h>
#include <deal.II/base/point.h>
#include <deal.II/base/scalar_polynomials_base.h>
#include <deal.II/base/std_cxx20/iota_view.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/types.h>

#include <deal.II/fe/fe.h>
#include <deal.II/fe/fe_poly.h>
#include <deal.II/fe/fe_update_flags.h>
#include <deal.II/fe/fe_values_base.h>

#include <deal.II/lac/read_vector.h>

#include <boost/container/small_vector.hpp>

#include <vector>


DEAL_II_NAMESPACE_OPEN

/**
 * Values and derivatives of the shape functions of a polytope at given points.
 *
 * In discontinuous Galerkin methods on polytopic meshes, the shape functions
 * of a polytope can be defined on its bounding box. If the box has the lower
 * corner $\mathbf a$ and the side lengths $h_d$, they are
 * @f[
 *   \varphi_i(\mathbf x) = \hat\varphi_i(\hat{\mathbf x}),
 *   \qquad
 *   \hat x_d = \frac{x_d - a_d}{h_d},
 * @f]
 * where $\hat\varphi_i$ are the shape functions of a FiniteElement on the unit
 * cell. The chain rule gives their derivatives:
 * @f[
 *   \frac{\partial\varphi_i}{\partial x_d} =
 *   \frac{1}{h_d} \frac{\partial\hat\varphi_i}{\partial\hat x_d},
 *   \qquad
 *   \frac{\partial^2\varphi_i}{\partial x_d \partial x_e} =
 *   \frac{1}{h_d h_e}
 *   \frac{\partial^2\hat\varphi_i}{\partial\hat x_d \partial\hat x_e}.
 * @f]
 * This class evaluates these formulas. It is used like FEValues, and its
 * functions have the same names and the same meaning:
 * @code
 *   FEPolytopeValues<dim> fe_values(fe, update_gradients | update_JxW_values);
 *
 *   // For each polytope:
 *   fe_values.reinit(bounding_box, points, weights);
 *   for (const unsigned int q : fe_values.quadrature_point_indices())
 *     for (const unsigned int i : fe_values.dof_indices())
 *       for (const unsigned int j : fe_values.dof_indices())
 *         cell_matrix(i, j) += fe_values.shape_grad(i, q) *
 *                              fe_values.shape_grad(j, q) * fe_values.JxW(q);
 * @endcode
 *
 * The differences from FEValues come from the fact that each polytope has its
 * own quadrature:
 * - reinit() takes the quadrature points, weights and normal vectors in real
 *   space, and no cell. There is no Mapping. The same class works for the
 *   interior of a polytope and for its faces.
 * - The number of quadrature points can change with every call of reinit(), so
 *   n_quadrature_points() is a function.
 * - The memory is reused. reinit() itself allocates only if there are more
 *   quadrature points than in all the previous calls.
 *
 * All the scalar elements derived from FE_Poly are supported, for example
 * FE_DGQ, FE_DGP and FE_SimplexDGP. The only exception is FE_Hermite, since it
 * rescales its shape functions on each cell. Vector-valued elements, such as
 * FESystem, are not supported.
 *
 * As for FEValues, each thread needs its own object.
 */
template <int dim>
class FEPolytopeValues
{
public:
  /**
   * Number of shape functions of each polytope.
   */
  const unsigned int dofs_per_cell;

  /**
   * Constructor. The @p flags select what reinit() computes. They are a
   * combination of update_values, update_gradients, update_hessians,
   * update_quadrature_points, update_JxW_values and update_normal_vectors.
   *
   * This object stores a pointer to @p fe, which must live at least as long.
   */
  FEPolytopeValues(const FiniteElement<dim> &fe, const UpdateFlags flags);

  /**
   * Evaluate the shape functions of the polytope with the bounding box @p box.
   * All the arguments are in real space.
   *
   * @param[in] box The bounding box. Its side lengths must not be zero.
   * @param[in] points The points at which to evaluate the shape functions.
   * @param[in] weights The values to be returned by JxW(). They already
   *   include the volume or surface element.
   * @param[in] normals The vectors to be returned by normal_vector(). They are
   *   only needed for update_normal_vectors.
   */
  void
  reinit(const BoundingBox<dim>            &box,
         const std::vector<Point<dim>>     &points,
         const std::vector<double>         &weights,
         const std::vector<Tensor<1, dim>> &normals = {});

  /**
   * Value of the <tt>i</tt>th shape function at the <tt>q</tt>th quadrature
   * point.
   */
  const double &
  shape_value(const unsigned int i, const unsigned int q) const;

  /**
   * Gradient of the <tt>i</tt>th shape function at the <tt>q</tt>th quadrature
   * point, with respect to the real coordinates.
   */
  const Tensor<1, dim> &
  shape_grad(const unsigned int i, const unsigned int q) const;

  /**
   * Second derivatives of the <tt>i</tt>th shape function at the <tt>q</tt>th
   * quadrature point, with respect to the real coordinates.
   */
  const Tensor<2, dim> &
  shape_hessian(const unsigned int i, const unsigned int q) const;

  /**
   * Values of a finite element function at the quadrature points. As in the
   * function of FEValues with the same arguments, @p indices are the global
   * indices of the degrees of freedom of the polytope, and @p values must have
   * the right size.
   */
  template <typename Number>
  void
  get_function_values(const ReadVector<Number> &fe_function,
                      const ArrayView<const types::global_dof_index> &indices,
                      std::vector<Number> &values) const;

  /**
   * Same as above, but for the gradients.
   */
  template <typename Number>
  void
  get_function_gradients(
    const ReadVector<Number>                       &fe_function,
    const ArrayView<const types::global_dof_index> &indices,
    std::vector<Tensor<1, dim, Number>>            &gradients) const;

  /**
   * Weight of the <tt>q</tt>th quadrature point, as given to reinit().
   */
  double
  JxW(const unsigned int q) const;

  /**
   * All the values returned by JxW().
   */
  const std::vector<double> &
  get_JxW_values() const;

  /**
   * Location of the <tt>q</tt>th quadrature point in real space.
   */
  const Point<dim> &
  quadrature_point(const unsigned int q) const;

  /**
   * All the quadrature points in real space.
   */
  const std::vector<Point<dim>> &
  get_quadrature_points() const;

  /**
   * Normal vector at the <tt>q</tt>th quadrature point, as given to reinit().
   */
  const Tensor<1, dim> &
  normal_vector(const unsigned int q) const;

  /**
   * All the vectors returned by normal_vector().
   */
  const std::vector<Tensor<1, dim>> &
  get_normal_vectors() const;

  /**
   * Side length of the bounding box in the given @p direction. The Jacobian of
   * the transformation from the unit cell is the diagonal matrix with these
   * entries.
   */
  double
  side_length(const unsigned int direction) const;

  /**
   * Number of quadrature points given to the last call of reinit().
   */
  unsigned int
  n_quadrature_points() const;

  /**
   * Range of the indices of the quadrature points.
   */
  std_cxx20::ranges::iota_view<unsigned int, unsigned int>
  quadrature_point_indices() const;

  /**
   * Range of the indices of the shape functions.
   */
  std_cxx20::ranges::iota_view<unsigned int, unsigned int>
  dof_indices() const;

  /**
   * The finite element given to the constructor.
   */
  const FiniteElement<dim> &
  get_fe() const;

private:
  const ObserverPointer<const FE_Poly<dim>> fe;

  const UpdateFlags update_flags;

  unsigned int n_points;

  Tensor<1, dim> side_lengths;

  std::vector<Point<dim>>     quadrature_points;
  std::vector<double>         JxW_values;
  std::vector<Tensor<1, dim>> normal_vectors;

  /**
   * Shape functions in real space. The entry of the shape function i at the
   * quadrature point q has the index q * dofs_per_cell + i.
   */
  std::vector<double>         shape_values;
  std::vector<Tensor<1, dim>> shape_gradients;
  std::vector<Tensor<2, dim>> shape_hessians;

  /**
   * Shape functions on the unit cell at one point. The vectors that the update
   * flags do not ask for are empty.
   */
  std::vector<double>         unit_values;
  std::vector<Tensor<1, dim>> unit_gradients;
  std::vector<Tensor<2, dim>> unit_hessians;
};



// ------------------------------ template functions ------------------------

template <int dim>
FEPolytopeValues<dim>::FEPolytopeValues(const FiniteElement<dim> &fe,
                                        const UpdateFlags         flags)
  : dofs_per_cell(fe.n_dofs_per_cell())
  , fe(dynamic_cast<const FE_Poly<dim> *>(&fe))
  , update_flags(flags)
  , n_points(0)
{
  // The polynomials are the shape functions only if the element does not
  // rescale them on each cell.
  AssertThrow(this->fe != nullptr &&
                !(this->fe->requires_update_flags(update_values) &
                  update_rescale),
              ExcMessage("FEPolytopeValues does not support the element " +
                         fe.get_name() +
                         ". It needs a scalar element that is derived from "
                         "FE_Poly and does not rescale its shape functions on "
                         "each cell, such as FE_DGQ, FE_DGP or "
                         "FE_SimplexDGP."));

  const UpdateFlags supported_flags =
    update_values | update_gradients | update_hessians |
    update_quadrature_points | update_JxW_values | update_normal_vectors;
  Assert((flags | supported_flags) == supported_flags,
         ExcMessage("FEPolytopeValues only supports update_values, "
                    "update_gradients, update_hessians, "
                    "update_quadrature_points, update_JxW_values and "
                    "update_normal_vectors. Use side_length() in place of "
                    "the Jacobians."));

  if (flags & update_values)
    unit_values.resize(dofs_per_cell);
  if (flags & update_gradients)
    unit_gradients.resize(dofs_per_cell);
  if (flags & update_hessians)
    unit_hessians.resize(dofs_per_cell);
}



template <int dim>
void
FEPolytopeValues<dim>::reinit(const BoundingBox<dim>            &box,
                              const std::vector<Point<dim>>     &points,
                              const std::vector<double>         &weights,
                              const std::vector<Tensor<1, dim>> &normals)
{
  n_points = points.size();

  Tensor<1, dim> inverse_side_lengths;
  for (unsigned int d = 0; d < dim; ++d)
    {
      side_lengths[d] = box.side_length(d);
      Assert(side_lengths[d] > 0.,
             ExcMessage("The bounding box has a side of length zero."));
      inverse_side_lengths[d] = 1. / side_lengths[d];
    }

  if (update_flags & update_quadrature_points)
    quadrature_points = points;
  if (update_flags & update_JxW_values)
    {
      AssertDimension(weights.size(), n_points);
      JxW_values = weights;
    }
  if (update_flags & update_normal_vectors)
    {
      AssertDimension(normals.size(), n_points);
      normal_vectors = normals;
    }

  // Some polynomials cannot be evaluated if there is nothing to compute.
  if (unit_values.empty() && unit_gradients.empty() && unit_hessians.empty())
    return;

  // Do not use Table here. It frees its memory if there are no points, and it
  // initializes new entries in tasks: while a thread waits for them, it could
  // start another polytope with this object.
  shape_values.resize(n_points * unit_values.size());
  shape_gradients.resize(n_points * unit_gradients.size());
  shape_hessians.resize(n_points * unit_hessians.size());

  const ScalarPolynomialsBase<dim> &poly_space = fe->get_poly_space();
  std::vector<Tensor<3, dim>>       no_third_derivatives;
  std::vector<Tensor<4, dim>>       no_fourth_derivatives;
  for (unsigned int q = 0; q < n_points; ++q)
    {
      poly_space.evaluate(box.real_to_unit(points[q]),
                          unit_values,
                          unit_gradients,
                          unit_hessians,
                          no_third_derivatives,
                          no_fourth_derivatives);

      for (unsigned int i = 0; i < unit_values.size(); ++i)
        shape_values[q * dofs_per_cell + i] = unit_values[i];

      for (unsigned int i = 0; i < unit_gradients.size(); ++i)
        for (unsigned int d = 0; d < dim; ++d)
          shape_gradients[q * dofs_per_cell + i][d] =
            unit_gradients[i][d] * inverse_side_lengths[d];

      for (unsigned int i = 0; i < unit_hessians.size(); ++i)
        for (unsigned int d = 0; d < dim; ++d)
          for (unsigned int e = 0; e < dim; ++e)
            shape_hessians[q * dofs_per_cell + i][d][e] =
              unit_hessians[i][d][e] * inverse_side_lengths[e] *
              inverse_side_lengths[d];
    }
}



template <int dim>
template <typename Number>
void
FEPolytopeValues<dim>::get_function_values(
  const ReadVector<Number>                       &fe_function,
  const ArrayView<const types::global_dof_index> &indices,
  std::vector<Number>                            &values) const
{
  AssertDimension(indices.size(), dofs_per_cell);
  AssertDimension(values.size(), n_points);

  boost::container::small_vector<Number, 200> dof_values(dofs_per_cell);
  auto view = make_array_view(dof_values.begin(), dof_values.end());
  fe_function.extract_subvector_to(indices, view);

  for (const unsigned int q : quadrature_point_indices())
    {
      values[q] = Number();
      for (const unsigned int i : dof_indices())
        values[q] += dof_values[i] * shape_value(i, q);
    }
}



template <int dim>
template <typename Number>
void
FEPolytopeValues<dim>::get_function_gradients(
  const ReadVector<Number>                       &fe_function,
  const ArrayView<const types::global_dof_index> &indices,
  std::vector<Tensor<1, dim, Number>>            &gradients) const
{
  AssertDimension(indices.size(), dofs_per_cell);
  AssertDimension(gradients.size(), n_points);

  boost::container::small_vector<Number, 200> dof_values(dofs_per_cell);
  auto view = make_array_view(dof_values.begin(), dof_values.end());
  fe_function.extract_subvector_to(indices, view);

  for (const unsigned int q : quadrature_point_indices())
    {
      gradients[q] = Tensor<1, dim, Number>();
      for (const unsigned int i : dof_indices())
        gradients[q] += dof_values[i] * shape_grad(i, q);
    }
}



// ------------------------------ inline functions -------------------------

template <int dim>
inline const double &
FEPolytopeValues<dim>::shape_value(const unsigned int i,
                                   const unsigned int q) const
{
  Assert(update_flags & update_values,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_values"));
  AssertIndexRange(i, dofs_per_cell);
  AssertIndexRange(q, n_points);
  return shape_values[q * dofs_per_cell + i];
}



template <int dim>
inline const Tensor<1, dim> &
FEPolytopeValues<dim>::shape_grad(const unsigned int i,
                                  const unsigned int q) const
{
  Assert(update_flags & update_gradients,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_gradients"));
  AssertIndexRange(i, dofs_per_cell);
  AssertIndexRange(q, n_points);
  return shape_gradients[q * dofs_per_cell + i];
}



template <int dim>
inline const Tensor<2, dim> &
FEPolytopeValues<dim>::shape_hessian(const unsigned int i,
                                     const unsigned int q) const
{
  Assert(update_flags & update_hessians,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_hessians"));
  AssertIndexRange(i, dofs_per_cell);
  AssertIndexRange(q, n_points);
  return shape_hessians[q * dofs_per_cell + i];
}



template <int dim>
inline double
FEPolytopeValues<dim>::JxW(const unsigned int q) const
{
  AssertIndexRange(q, get_JxW_values().size());
  return JxW_values[q];
}



template <int dim>
inline const std::vector<double> &
FEPolytopeValues<dim>::get_JxW_values() const
{
  Assert(update_flags & update_JxW_values,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_JxW_values"));
  return JxW_values;
}



template <int dim>
inline const Point<dim> &
FEPolytopeValues<dim>::quadrature_point(const unsigned int q) const
{
  AssertIndexRange(q, get_quadrature_points().size());
  return quadrature_points[q];
}



template <int dim>
inline const std::vector<Point<dim>> &
FEPolytopeValues<dim>::get_quadrature_points() const
{
  Assert(update_flags & update_quadrature_points,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_quadrature_points"));
  return quadrature_points;
}



template <int dim>
inline const Tensor<1, dim> &
FEPolytopeValues<dim>::normal_vector(const unsigned int q) const
{
  AssertIndexRange(q, get_normal_vectors().size());
  return normal_vectors[q];
}



template <int dim>
inline const std::vector<Tensor<1, dim>> &
FEPolytopeValues<dim>::get_normal_vectors() const
{
  Assert(update_flags & update_normal_vectors,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_normal_vectors"));
  return normal_vectors;
}



template <int dim>
inline double
FEPolytopeValues<dim>::side_length(const unsigned int direction) const
{
  return side_lengths[direction];
}



template <int dim>
inline unsigned int
FEPolytopeValues<dim>::n_quadrature_points() const
{
  return n_points;
}



template <int dim>
inline std_cxx20::ranges::iota_view<unsigned int, unsigned int>
FEPolytopeValues<dim>::quadrature_point_indices() const
{
  return std_cxx20::ranges::iota_view<unsigned int, unsigned int>(0U, n_points);
}



template <int dim>
inline std_cxx20::ranges::iota_view<unsigned int, unsigned int>
FEPolytopeValues<dim>::dof_indices() const
{
  return std_cxx20::ranges::iota_view<unsigned int, unsigned int>(
    0U, dofs_per_cell);
}



template <int dim>
inline const FiniteElement<dim> &
FEPolytopeValues<dim>::get_fe() const
{
  return *fe;
}

DEAL_II_NAMESPACE_CLOSE

#endif
