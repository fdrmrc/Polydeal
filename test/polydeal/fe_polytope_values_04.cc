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

// Check that the wrong use of FEPolytopeValues and FEPolytopeInterfaceValues is
// detected in debug mode.

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>

#include <functional>
#include <iostream>
#include <string>
#include <vector>

using namespace dealii;

void
test(const std::string &description, const std::function<void()> &function)
{
  std::cout << description << std::endl;
  try
    {
      function();
      std::cout << "    not detected" << std::endl;
    }
  catch (const ExceptionBase &exception)
    {
      exception.print_info(std::cout);
    }
}



int
main()
{
  deal_II_exceptions::disable_abort_on_exception();

  constexpr int                  dim = 2;
  const FE_DGP<dim>              fe(1), other_fe(2);
  const BoundingBox<dim>         box({{0., 0.}, {1., 2.}});
  const BoundingBox<dim>         flat_box({{0., 0.}, {1., 0.}});
  const QGauss<dim>              quadrature(2);
  const std::vector<Point<dim>> &points  = quadrature.get_points();
  const std::vector<double>     &weights = quadrature.get_weights();

  FEPolytopeValues<dim> fe_values(fe, update_values | update_JxW_values);
  FEPolytopeValues<dim> fe_face_values(fe, update_normal_vectors);

  test("Update flag that is not supported",
       [&]() { FEPolytopeValues<dim> values(fe, update_inverse_jacobians); });
  test("Loop over the points before reinit()",
       [&]() { fe_values.quadrature_point_indices(); });
  test("Box with a side of length zero",
       [&]() { fe_values.reinit(flat_box, points, weights); });
  test("Wrong number of weights",
       [&]() { fe_values.reinit(box, points, {1., 1.}); });
  test("No normal vectors",
       [&]() { fe_face_values.reinit(box, points, weights); });
  test("Values that were not requested", [&]() {
    fe_values.reinit(box, points, weights);
    fe_values.shape_grad(0, 0);
  });

  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria);
  const MappingQ1<dim>        mapping;
  const GridTools::Cache<dim> cached_tria(tria, mapping);
  AgglomerationHandler<dim>   ah(cached_tria);
  ah.define_agglomerate({tria.begin_active()});
  ah.distribute_agglomerated_dofs(fe);
  const auto polytope = ah.begin();

  test("Normal vectors in the interior", [&]() {
    FEPolytopeValues<dim> values(mapping,
                                 fe,
                                 quadrature,
                                 update_normal_vectors);
  });
  test("Another element than that of the polytope", [&]() {
    FEPolytopeValues<dim> other_fe_values(mapping,
                                          other_fe,
                                          quadrature,
                                          update_values);
    other_fe_values.reinit(polytope);
  });
  test("No mapping and no quadrature", [&]() { fe_values.reinit(polytope); });
  test("Finite element function without a polytope", [&]() {
    // The last call of reinit() counts.
    FEPolytopeValues<dim> values(mapping, fe, quadrature, update_values);
    values.reinit(polytope);
    values.reinit(box, points, weights);
    std::vector<double> function_values(points.size());
    values.get_function_values(Vector<double>(ah.n_dofs()), function_values);
  });

  FEPolytopeInterfaceValues<dim> fe_iv(mapping,
                                       fe,
                                       QGauss<dim - 1>(2),
                                       update_values);
  test("Interface before reinit()", [&]() { fe_iv.at_boundary(); });
  test("Face that does not exist",
       [&]() { fe_iv.reinit(polytope, polytope->n_faces()); });
  fe_iv.reinit(polytope, 0);
  test("Neighbor at the boundary", [&]() { fe_iv.get_fe_face_values(1); });
  test("Averages that were not requested",
       [&]() { fe_iv.average_of_shape_gradients(0, 0); });
  test("Jumps of a function that were not requested", [&]() {
    std::vector<Tensor<1, dim>> gradients(fe_iv.n_quadrature_points());
    fe_iv.get_jump_in_function_gradients(Vector<double>(ah.n_dofs()),
                                         gradients);
  });
}
