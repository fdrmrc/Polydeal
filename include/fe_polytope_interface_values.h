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


#ifndef fe_polytope_interface_values_h
#define fe_polytope_interface_values_h

#include <deal.II/base/config.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/base/std_cxx20/iota_view.h>
#include <deal.II/base/tensor.h>
#include <deal.II/base/types.h>

#include <deal.II/fe/fe.h>
#include <deal.II/fe/fe_update_flags.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>

#include <deal.II/lac/read_vector.h>

#include <fe_polytope_values.h>

#include <type_traits>
#include <vector>


DEAL_II_NAMESPACE_OPEN

/**
 * Shape functions on the faces of a polytope, seen from both sides, and their
 * jumps and averages. This is FEInterfaceValues for polytopes: its functions
 * have the same names and the same meaning.
 *
 * A face of a polytope consists of all the faces of the background cells that
 * it shares with one neighbor, or of all those at the boundary. The shape
 * functions of both polytopes are evaluated at the same points, each with the
 * bounding box of its polytope.
 *
 * The quadrature points are those of all these background faces, in the order
 * of <code>polytope->background_faces(f)</code>. Their number is different for
 * each face, so n_quadrature_points() is a function. The background faces at
 * the boundary can have different boundary ids: the point @p q is on the one
 * with the index <code>q / get_quadrature().size()</code>.
 *
 * The shape functions of the two polytopes are numbered together: first those
 * of the polytope given to reinit(), and then those of its neighbor. Each of
 * them is zero on the other side. If $v_0$ is the value of a function on the
 * side of the given polytope, and $v_1$ the one on the side of its neighbor,
 * the jump and the average are
 * @f[
 *   [v] = v_0 - v_1,
 *   \qquad
 *   \{v\} = \frac{v_0 + v_1}{2}.
 * @f]
 * At the boundary, both are $v_0$. The same loop can thus assemble the matrix
 * of the interior penalty method for all the faces:
 * @code
 *   FEPolytopeInterfaceValues<dim> fe_iv(mapping,
 *                                        fe,
 *                                        face_quadrature,
 *                                        update_values | update_gradients |
 *                                          update_JxW_values |
 *                                          update_normal_vectors);
 *
 *   for (const auto &polytope : ah.polytope_iterators())
 *     for (unsigned int f = 0; f < polytope->n_faces(); ++f)
 *       {
 *         // Visit each interface only once.
 *         if (!polytope->at_boundary(f) &&
 *             polytope->neighbor(f)->id() < polytope->id())
 *           continue;
 *
 *         fe_iv.reinit(polytope, f);
 *         FullMatrix<double> face_matrix(fe_iv.n_current_interface_dofs());
 *         for (const unsigned int q : fe_iv.quadrature_point_indices())
 *           for (const unsigned int i : fe_iv.dof_indices())
 *             for (const unsigned int j : fe_iv.dof_indices())
 *               face_matrix(i, j) +=
 *                 (-fe_iv.jump_in_shape_values(i, q) *
 *                    fe_iv.average_of_shape_gradients(j, q) *
 *                    fe_iv.normal_vector(q) -
 *                  fe_iv.average_of_shape_gradients(i, q) *
 *                    fe_iv.normal_vector(q) *
 *                    fe_iv.jump_in_shape_values(j, q) +
 *                  penalty * fe_iv.jump_in_shape_values(i, q) *
 *                    fe_iv.jump_in_shape_values(j, q)) *
 *                 fe_iv.JxW(q);
 *         constraints.distribute_local_to_global(
 *           face_matrix, fe_iv.get_interface_dof_indices(), system_matrix);
 *       }
 * @endcode
 *
 * The neighbor can be a ghosted polytope. This class only needs its bounding
 * box and its degrees of freedom, which are known since
 * AgglomerationHandler::distribute_agglomerated_dofs().
 */
template <int dim>
class FEPolytopeInterfaceValues
{
public:
  /**
   * Constructor. The arguments are those of FEInterfaceValues. The @p mapping
   * and the @p face_quadrature refer to the faces of the background cells. See
   * FEPolytopeValues for the supported elements. The @p flags can also contain
   * update_normal_vectors.
   */
  FEPolytopeInterfaceValues(const Mapping<dim>        &mapping,
                            const FiniteElement<dim>  &fe,
                            const Quadrature<dim - 1> &face_quadrature,
                            const UpdateFlags          flags);

  /**
   * Evaluate the shape functions on the face with index @p f of @p polytope,
   * which must be locally owned. If this face is not at the boundary, the shape
   * functions of <code>polytope->neighbor(f)</code> are evaluated as well.
   */
  void
  reinit(const AgglomerationIterator<dim, dim> &polytope, const unsigned int f);

  /**
   * Whether the face is at the boundary, and there is no neighbor.
   */
  bool
  at_boundary() const;

  /**
   * The shape functions of only one side: those of the polytope given to
   * reinit() if @p cell_index is zero, and those of its neighbor if it is one.
   * The normal vectors of both objects are the outward ones.
   */
  const FEPolytopeValues<dim> &
  get_fe_face_values(const unsigned int cell_index) const;

  /**
   * Number of degrees of freedom of the interface: those of one polytope at the
   * boundary, and those of two polytopes otherwise.
   */
  unsigned int
  n_current_interface_dofs() const;

  /**
   * Global indices of the degrees of freedom of the interface.
   */
  std::vector<types::global_dof_index>
  get_interface_dof_indices() const;

  /**
   * Value of the shape function with index @p i at the quadrature point @p q on
   * the side of the given polytope (@p here_or_there is true) or on that of its
   * neighbor (false).
   */
  double
  shape_value(const bool         here_or_there,
              const unsigned int i,
              const unsigned int q) const;

  /**
   * Jump of a shape function: its value on this side minus the one on the side
   * of the neighbor. At the boundary, it is the value itself.
   */
  double
  jump_in_shape_values(const unsigned int i, const unsigned int q) const;

  /**
   * Same as above, but for the gradient.
   */
  const Tensor<1, dim> &
  jump_in_shape_gradients(const unsigned int i, const unsigned int q) const;

  /**
   * Same as above, but for the second derivatives.
   */
  const Tensor<2, dim> &
  jump_in_shape_hessians(const unsigned int i, const unsigned int q) const;

  /**
   * Average of the values of a shape function on both sides. At the boundary,
   * it is the value itself.
   */
  double
  average_of_shape_values(const unsigned int i, const unsigned int q) const;

  /**
   * Same as above, but for the gradient.
   */
  const Tensor<1, dim> &
  average_of_shape_gradients(const unsigned int i, const unsigned int q) const;

  /**
   * Same as above, but for the second derivatives.
   */
  const Tensor<2, dim> &
  average_of_shape_hessians(const unsigned int i, const unsigned int q) const;

  /**
   * Jump of a finite element function at the quadrature points. The vector
   * @p values must have n_quadrature_points() entries. In parallel,
   * @p fe_function must have the entries of get_interface_dof_indices().
   */
  template <typename Number>
  void
  get_jump_in_function_values(const ReadVector<Number> &fe_function,
                              std::vector<Number>      &values) const;

  /**
   * Same as above, but for the gradients.
   */
  template <typename Number>
  void
  get_jump_in_function_gradients(
    const ReadVector<Number>            &fe_function,
    std::vector<Tensor<1, dim, Number>> &gradients) const;

  /**
   * Average of a finite element function at the quadrature points.
   */
  template <typename Number>
  void
  get_average_of_function_values(const ReadVector<Number> &fe_function,
                                 std::vector<Number>      &values) const;

  /**
   * Same as above, but for the gradients.
   */
  template <typename Number>
  void
  get_average_of_function_gradients(
    const ReadVector<Number>            &fe_function,
    std::vector<Tensor<1, dim, Number>> &gradients) const;

  /**
   * Weight of the <tt>q</tt>th quadrature point, with the surface element.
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
   * Normal vector at the <tt>q</tt>th quadrature point. It points out of the
   * polytope given to reinit().
   */
  const Tensor<1, dim> &
  normal_vector(const unsigned int q) const;

  /**
   * All the vectors returned by normal_vector().
   */
  const std::vector<Tensor<1, dim>> &
  get_normal_vectors() const;

  /**
   * Number of quadrature points of the present face.
   */
  unsigned int
  n_quadrature_points() const;

  /**
   * Range of the indices of the quadrature points.
   */
  std_cxx20::ranges::iota_view<unsigned int, unsigned int>
  quadrature_point_indices() const;

  /**
   * Range of the indices of the degrees of freedom of the interface.
   */
  std_cxx20::ranges::iota_view<unsigned int, unsigned int>
  dof_indices() const;

  /**
   * The mapping given to the constructor.
   */
  const Mapping<dim> &
  get_mapping() const;

  /**
   * The finite element given to the constructor.
   */
  const FiniteElement<dim> &
  get_fe() const;

  /**
   * The face quadrature given to the constructor.
   */
  const Quadrature<dim - 1> &
  get_quadrature() const;

  /**
   * The update flags given to the constructor.
   */
  UpdateFlags
  get_update_flags() const;

private:
  /**
   * Quadrature points, weights and normal vectors on the background faces.
   */
  FEFaceValues<dim> background_values;

  /**
   * Shape functions of the polytope given to reinit() and of its neighbor.
   */
  FEPolytopeValues<dim> fe_face_values;
  FEPolytopeValues<dim> fe_face_values_neighbor;

  /**
   * Number of degrees of freedom of both sides, or of one at the boundary.
   */
  unsigned int n_interface_dofs;

  /**
   * Jumps and averages of the shape functions. The entry of the shape function
   * i at the quadrature point q has the index q * n_interface_dofs + i. They
   * are stored because the assembly reads each of them many times.
   */
  std::vector<double>         value_jumps;
  std::vector<double>         value_averages;
  std::vector<Tensor<1, dim>> gradient_jumps;
  std::vector<Tensor<1, dim>> gradient_averages;
  std::vector<Tensor<2, dim>> hessian_jumps;
  std::vector<Tensor<2, dim>> hessian_averages;

  /**
   * Multiply one of the tables above with the degrees of freedom of
   * @p fe_function.
   */
  template <typename Number, typename ShapeType, typename ResultType>
  void
  evaluate_function(const ReadVector<Number>     &fe_function,
                    const std::vector<ShapeType> &shape_functions,
                    std::vector<ResultType>      &result) const;
};



// ------------------------------ template functions ------------------------

template <int dim>
FEPolytopeInterfaceValues<dim>::FEPolytopeInterfaceValues(
  const Mapping<dim>        &mapping,
  const FiniteElement<dim>  &fe,
  const Quadrature<dim - 1> &face_quadrature,
  const UpdateFlags          flags)
  : background_values(mapping,
                      fe,
                      face_quadrature,
                      update_quadrature_points | update_JxW_values |
                        update_normal_vectors)
  , fe_face_values(fe, flags)
  , fe_face_values_neighbor(fe, flags)
  , n_interface_dofs(0)
{}



template <int dim>
void
FEPolytopeInterfaceValues<dim>::reinit(
  const AgglomerationIterator<dim, dim> &polytope,
  const unsigned int                     f)
{
  std::vector<Point<dim>>     points;
  std::vector<double>         weights;
  std::vector<Tensor<1, dim>> normals;
  for (const auto &[cell, face_no] : polytope->background_faces(f))
    {
      background_values.reinit(cell, face_no);
      const auto &face_points  = background_values.get_quadrature_points();
      const auto &face_weights = background_values.get_JxW_values();
      const auto &face_normals = background_values.get_normal_vectors();
      points.insert(points.end(), face_points.begin(), face_points.end());
      weights.insert(weights.end(), face_weights.begin(), face_weights.end());
      normals.insert(normals.end(), face_normals.begin(), face_normals.end());
    }

  fe_face_values.reinit_at_points(polytope, points, weights, normals);
  if (!polytope->at_boundary(f))
    {
      for (Tensor<1, dim> &normal : normals)
        normal *= -1.;
      fe_face_values_neighbor.reinit_at_points(polytope->neighbor(f),
                                               points,
                                               weights,
                                               normals);
    }

  const unsigned int n_sides       = polytope->at_boundary(f) ? 1 : 2;
  const unsigned int dofs_per_cell = fe_face_values.dofs_per_cell;
  n_interface_dofs                 = n_sides * dofs_per_cell;

  const UpdateFlags  flags     = get_update_flags();
  const unsigned int n_entries = n_quadrature_points() * n_interface_dofs;
  if (flags & update_values)
    {
      value_jumps.resize(n_entries);
      value_averages.resize(n_entries);
    }
  if (flags & update_gradients)
    {
      gradient_jumps.resize(n_entries);
      gradient_averages.resize(n_entries);
    }
  if (flags & update_hessians)
    {
      hessian_jumps.resize(n_entries);
      hessian_averages.resize(n_entries);
    }

  for (unsigned int side = 0; side < n_sides; ++side)
    {
      const FEPolytopeValues<dim> &fe_side = get_fe_face_values(side);
      const double                 sign    = (side == 0 ? 1. : -1.);
      const double                 factor  = 1. / n_sides;
      for (const unsigned int q : quadrature_point_indices())
        for (unsigned int i = 0; i < dofs_per_cell; ++i)
          {
            const unsigned int index =
              q * n_interface_dofs + side * dofs_per_cell + i;
            if (flags & update_values)
              {
                value_jumps[index]    = sign * fe_side.shape_value(i, q);
                value_averages[index] = factor * fe_side.shape_value(i, q);
              }
            if (flags & update_gradients)
              {
                gradient_jumps[index]    = sign * fe_side.shape_grad(i, q);
                gradient_averages[index] = factor * fe_side.shape_grad(i, q);
              }
            if (flags & update_hessians)
              {
                hessian_jumps[index]    = sign * fe_side.shape_hessian(i, q);
                hessian_averages[index] = factor * fe_side.shape_hessian(i, q);
              }
          }
    }
}



template <int dim>
std::vector<types::global_dof_index>
FEPolytopeInterfaceValues<dim>::get_interface_dof_indices() const
{
  std::vector<types::global_dof_index> indices =
    fe_face_values.local_dof_indices;
  if (!at_boundary())
    indices.insert(indices.end(),
                   fe_face_values_neighbor.local_dof_indices.begin(),
                   fe_face_values_neighbor.local_dof_indices.end());
  return indices;
}



template <int dim>
template <typename Number, typename ShapeType, typename ResultType>
void
FEPolytopeInterfaceValues<dim>::evaluate_function(
  const ReadVector<Number>     &fe_function,
  const std::vector<ShapeType> &shape_functions,
  std::vector<ResultType>      &result) const
{
  AssertDimension(result.size(), n_quadrature_points());
  Assert(shape_functions.size() == result.size() * n_interface_dofs,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           std::is_same_v<ShapeType, double> ? "update_values" :
                                               "update_gradients"));

  std::vector<Number> dof_values(n_interface_dofs);
  fe_function.extract_subvector_to(get_interface_dof_indices(), dof_values);

  for (const unsigned int q : quadrature_point_indices())
    {
      result[q] = ResultType();
      for (const unsigned int i : dof_indices())
        result[q] += dof_values[i] * shape_functions[q * n_interface_dofs + i];
    }
}



template <int dim>
template <typename Number>
void
FEPolytopeInterfaceValues<dim>::get_jump_in_function_values(
  const ReadVector<Number> &fe_function,
  std::vector<Number>      &values) const
{
  evaluate_function(fe_function, value_jumps, values);
}



template <int dim>
template <typename Number>
void
FEPolytopeInterfaceValues<dim>::get_jump_in_function_gradients(
  const ReadVector<Number>            &fe_function,
  std::vector<Tensor<1, dim, Number>> &gradients) const
{
  evaluate_function(fe_function, gradient_jumps, gradients);
}



template <int dim>
template <typename Number>
void
FEPolytopeInterfaceValues<dim>::get_average_of_function_values(
  const ReadVector<Number> &fe_function,
  std::vector<Number>      &values) const
{
  evaluate_function(fe_function, value_averages, values);
}



template <int dim>
template <typename Number>
void
FEPolytopeInterfaceValues<dim>::get_average_of_function_gradients(
  const ReadVector<Number>            &fe_function,
  std::vector<Tensor<1, dim, Number>> &gradients) const
{
  evaluate_function(fe_function, gradient_averages, gradients);
}



// ------------------------------ inline functions -------------------------

template <int dim>
inline bool
FEPolytopeInterfaceValues<dim>::at_boundary() const
{
  return n_current_interface_dofs() == fe_face_values.dofs_per_cell;
}



template <int dim>
inline const FEPolytopeValues<dim> &
FEPolytopeInterfaceValues<dim>::get_fe_face_values(
  const unsigned int cell_index) const
{
  AssertIndexRange(cell_index, 2);
  Assert(cell_index == 0 || !at_boundary(),
         ExcMessage("At the boundary, there is no neighbor."));
  return cell_index == 0 ? fe_face_values : fe_face_values_neighbor;
}



template <int dim>
inline unsigned int
FEPolytopeInterfaceValues<dim>::n_current_interface_dofs() const
{
  Assert(n_interface_dofs > 0, typename FEValuesBase<dim>::ExcNotReinited());
  return n_interface_dofs;
}



template <int dim>
inline double
FEPolytopeInterfaceValues<dim>::shape_value(const bool         here_or_there,
                                            const unsigned int i,
                                            const unsigned int q) const
{
  AssertIndexRange(i, n_interface_dofs);
  const unsigned int dofs_per_cell = fe_face_values.dofs_per_cell;
  if (here_or_there != (i < dofs_per_cell))
    return 0.;
  return here_or_there ?
           fe_face_values.shape_value(i, q) :
           fe_face_values_neighbor.shape_value(i - dofs_per_cell, q);
}



template <int dim>
inline double
FEPolytopeInterfaceValues<dim>::jump_in_shape_values(const unsigned int i,
                                                     const unsigned int q) const
{
  Assert(get_update_flags() & update_values,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_values"));
  AssertIndexRange(i, n_interface_dofs);
  AssertIndexRange(q, n_quadrature_points());
  return value_jumps[q * n_interface_dofs + i];
}



template <int dim>
inline const Tensor<1, dim> &
FEPolytopeInterfaceValues<dim>::jump_in_shape_gradients(
  const unsigned int i,
  const unsigned int q) const
{
  Assert(get_update_flags() & update_gradients,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_gradients"));
  AssertIndexRange(i, n_interface_dofs);
  AssertIndexRange(q, n_quadrature_points());
  return gradient_jumps[q * n_interface_dofs + i];
}



template <int dim>
inline const Tensor<2, dim> &
FEPolytopeInterfaceValues<dim>::jump_in_shape_hessians(
  const unsigned int i,
  const unsigned int q) const
{
  Assert(get_update_flags() & update_hessians,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_hessians"));
  AssertIndexRange(i, n_interface_dofs);
  AssertIndexRange(q, n_quadrature_points());
  return hessian_jumps[q * n_interface_dofs + i];
}



template <int dim>
inline double
FEPolytopeInterfaceValues<dim>::average_of_shape_values(
  const unsigned int i,
  const unsigned int q) const
{
  Assert(get_update_flags() & update_values,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_values"));
  AssertIndexRange(i, n_interface_dofs);
  AssertIndexRange(q, n_quadrature_points());
  return value_averages[q * n_interface_dofs + i];
}



template <int dim>
inline const Tensor<1, dim> &
FEPolytopeInterfaceValues<dim>::average_of_shape_gradients(
  const unsigned int i,
  const unsigned int q) const
{
  Assert(get_update_flags() & update_gradients,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_gradients"));
  AssertIndexRange(i, n_interface_dofs);
  AssertIndexRange(q, n_quadrature_points());
  return gradient_averages[q * n_interface_dofs + i];
}



template <int dim>
inline const Tensor<2, dim> &
FEPolytopeInterfaceValues<dim>::average_of_shape_hessians(
  const unsigned int i,
  const unsigned int q) const
{
  Assert(get_update_flags() & update_hessians,
         typename FEValuesBase<dim>::ExcAccessToUninitializedField(
           "update_hessians"));
  AssertIndexRange(i, n_interface_dofs);
  AssertIndexRange(q, n_quadrature_points());
  return hessian_averages[q * n_interface_dofs + i];
}



template <int dim>
inline double
FEPolytopeInterfaceValues<dim>::JxW(const unsigned int q) const
{
  return fe_face_values.JxW(q);
}



template <int dim>
inline const std::vector<double> &
FEPolytopeInterfaceValues<dim>::get_JxW_values() const
{
  return fe_face_values.get_JxW_values();
}



template <int dim>
inline const Point<dim> &
FEPolytopeInterfaceValues<dim>::quadrature_point(const unsigned int q) const
{
  return fe_face_values.quadrature_point(q);
}



template <int dim>
inline const std::vector<Point<dim>> &
FEPolytopeInterfaceValues<dim>::get_quadrature_points() const
{
  return fe_face_values.get_quadrature_points();
}



template <int dim>
inline const Tensor<1, dim> &
FEPolytopeInterfaceValues<dim>::normal_vector(const unsigned int q) const
{
  return fe_face_values.normal_vector(q);
}



template <int dim>
inline const std::vector<Tensor<1, dim>> &
FEPolytopeInterfaceValues<dim>::get_normal_vectors() const
{
  return fe_face_values.get_normal_vectors();
}



template <int dim>
inline unsigned int
FEPolytopeInterfaceValues<dim>::n_quadrature_points() const
{
  return fe_face_values.n_quadrature_points();
}



template <int dim>
inline std_cxx20::ranges::iota_view<unsigned int, unsigned int>
FEPolytopeInterfaceValues<dim>::quadrature_point_indices() const
{
  return fe_face_values.quadrature_point_indices();
}



template <int dim>
inline std_cxx20::ranges::iota_view<unsigned int, unsigned int>
FEPolytopeInterfaceValues<dim>::dof_indices() const
{
  return std_cxx20::ranges::iota_view<unsigned int, unsigned int>(
    0U, n_current_interface_dofs());
}



template <int dim>
inline const Mapping<dim> &
FEPolytopeInterfaceValues<dim>::get_mapping() const
{
  return background_values.get_mapping();
}



template <int dim>
inline const FiniteElement<dim> &
FEPolytopeInterfaceValues<dim>::get_fe() const
{
  return fe_face_values.get_fe();
}



template <int dim>
inline const Quadrature<dim - 1> &
FEPolytopeInterfaceValues<dim>::get_quadrature() const
{
  return background_values.get_quadrature();
}



template <int dim>
inline UpdateFlags
FEPolytopeInterfaceValues<dim>::get_update_flags() const
{
  return fe_face_values.get_update_flags();
}

DEAL_II_NAMESPACE_CLOSE

#endif
