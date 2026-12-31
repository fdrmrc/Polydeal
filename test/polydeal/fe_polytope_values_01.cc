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

// Check FEPolytopeValues in a single box: the shape functions and their
// derivatives must be those of the element at the corresponding points of the
// unit cell, in the same order, scaled with the side lengths of the box. Check
// also that elements which are not supported are rejected.

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_bernstein.h>
#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/fe_dgp_monomial.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_hermite.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_q_bubbles.h>
#include <deal.II/fe/fe_q_dg0.h>
#include <deal.II/fe/fe_q_hierarchical.h>
#include <deal.II/fe/fe_q_iso_q1.h>
#include <deal.II/fe/fe_rannacher_turek.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_simplex_p_bubbles.h>
#include <deal.II/fe/fe_system.h>

#include <deal.II/lac/vector.h>

#include <fe_polytope_values.h>

#include <cmath>
#include <iostream>
#include <numeric>
#include <vector>

using namespace dealii;

template <int dim>
void
test(const FiniteElement<dim> &fe)
{
  // A box whose sides have different lengths, and some points in it.
  Point<dim> lower, upper;
  for (unsigned int d = 0; d < dim; ++d)
    {
      lower[d] = 0.3 - d;
      upper[d] = lower[d] + 0.1 * (d + 2);
    }
  const BoundingBox<dim> box({lower, upper});
  const QGauss<dim>      unit_quadrature(fe.degree + 1);

  std::vector<Point<dim>>     points;
  std::vector<double>         weights;
  std::vector<Tensor<1, dim>> normals;
  for (const Point<dim> &p : unit_quadrature.get_points())
    {
      points.push_back(box.unit_to_real(p));
      weights.push_back(points.size());
      normals.push_back(Point<dim>::unit_vector(points.size() % dim));
    }

  // Values, gradients and Hessians must also be available alone.
  FEPolytopeValues<dim> fe_values(fe, update_values);
  FEPolytopeValues<dim> fe_gradients(fe, update_gradients);
  FEPolytopeValues<dim> fe_hessians(fe, update_hessians);
  FEPolytopeValues<dim> fe_data(fe,
                                update_quadrature_points | update_JxW_values |
                                  update_normal_vectors);
  for (auto *object : {&fe_values, &fe_gradients, &fe_hessians, &fe_data})
    object->reinit(box, points, weights, normals);

  AssertThrow(fe_data.n_quadrature_points() == points.size() &&
                fe_data.get_quadrature_points() == points &&
                fe_data.get_JxW_values() == weights &&
                fe_data.get_normal_vectors() == normals,
              ExcInternalError());
  for (unsigned int d = 0; d < dim; ++d)
    AssertThrow(fe_data.side_length(d) == box.side_length(d),
                ExcInternalError());

  // A finite element function. The results must use the given indices and
  // replace the old content of the vectors.
  Vector<double> coefficients(fe.n_dofs_per_cell());
  std::iota(coefficients.begin(), coefficients.end(), 1.);
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  std::iota(dof_indices.rbegin(), dof_indices.rend(), 0);
  std::vector<double>         function_values(points.size(), 1.);
  std::vector<Tensor<1, dim>> function_gradients(points.size(), normals[0]);
  fe_values.get_function_values(coefficients, dof_indices, function_values);
  fe_gradients.get_function_gradients(coefficients,
                                      dof_indices,
                                      function_gradients);

  const double tolerance = 1e-9;
  for (unsigned int q = 0; q < points.size(); ++q)
    {
      const Point<dim> unit_point = box.real_to_unit(points[q]);

      double         function_value = 0.;
      Tensor<1, dim> function_gradient;
      for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
        {
          const double   value    = fe.shape_value(i, unit_point);
          Tensor<1, dim> gradient = fe.shape_grad(i, unit_point);
          Tensor<2, dim> hessian  = fe.shape_grad_grad(i, unit_point);
          for (unsigned int d = 0; d < dim; ++d)
            {
              gradient[d] /= box.side_length(d);
              for (unsigned int e = 0; e < dim; ++e)
                hessian[d][e] /= box.side_length(d) * box.side_length(e);
            }

          AssertThrow(
            std::abs(fe_values.shape_value(i, q) - value) < tolerance &&
              (fe_gradients.shape_grad(i, q) - gradient).norm() < tolerance &&
              (fe_hessians.shape_hessian(i, q) - hessian).norm() < tolerance,
            ExcInternalError());

          function_value += coefficients[dof_indices[i]] * value;
          function_gradient += coefficients[dof_indices[i]] * gradient;
        }
      AssertThrow(std::abs(function_values[q] - function_value) < tolerance &&
                    (function_gradients[q] - function_gradient).norm() <
                      tolerance,
                  ExcInternalError());
    }

  std::cout << fe.get_name() << ": Ok" << std::endl;
}



template <int dim>
void
test_rejected(const FiniteElement<dim> &fe)
{
  try
    {
      FEPolytopeValues<dim> fe_values(fe, update_values);
      std::cout << fe.get_name() << " was not rejected!" << std::endl;
    }
  catch (const ExceptionBase &)
    {
      std::cout << fe.get_name() << ": rejected" << std::endl;
    }
}



template <int dim>
void
test()
{
  for (unsigned int degree = 1; degree <= 3; ++degree)
    {
      // The elements that AgglomerationHandler supports
      test(FE_DGQ<dim>(degree));
      test(FE_DGP<dim>(degree));
      test(FE_SimplexDGP<dim>(degree));

      // The other elements derived from FE_Poly, except for those of wedges and
      // pyramids: deal.II does not implement their second derivatives
      test(FE_DGQArbitraryNodes<dim>(QGauss<1>(degree + 1)));
      test(FE_DGQLegendre<dim>(degree));
      test(FE_DGQHermite<dim>(degree));
      test(FE_DGPMonomial<dim>(degree));
      test(FE_Q<dim>(degree));
      test(FE_Q_DG0<dim>(degree));
      test(FE_Q_Hierarchical<dim>(degree));
      test(FE_Q_iso_Q1<dim>(degree));
      test(FE_Bernstein<dim>(degree));
      test(FE_SimplexP<dim>(degree));
    }

  // These are slow, or they exist only for some degrees or dimensions
  test(FE_Q_Bubbles<dim>(1));
  test(FE_SimplexP_Bubbles<dim>(2));
  if constexpr (dim == 2)
    test(FE_RannacherTurek<dim>());

  test_rejected(FESystem<dim>(FE_DGQ<dim>(1), dim));
  test_rejected(FE_Hermite<dim>(3));
}



int
main()
{
  test<2>();
  test<3>();
}
