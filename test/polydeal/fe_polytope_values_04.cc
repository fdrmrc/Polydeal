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

// Check that wrong arguments of FEPolytopeValues, and of the functions of
// AgglomerationHandler that use it, are detected in debug mode.

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <agglomeration_handler.h>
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
  FEPolytopeValues<dim> other_fe_values(other_fe, update_values);

  test("Update flag that is not supported",
       [&]() { FEPolytopeValues<dim> values(fe, update_inverse_jacobians); });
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
  ah.initialize_fe_values(quadrature, update_values);
  test("Another element than that of the handler", [&]() {
    ah.reinit_values(*ah.polytope_iterators().begin(), other_fe_values);
  });
}
