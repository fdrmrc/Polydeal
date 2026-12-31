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

// The mapping and the quadratures of FEPolytopeValues and
// FEPolytopeInterfaceValues are those of the background cells. With a mapping
// of high degree, they give the area and the perimeter of a disk, here as a
// single polytope.

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>

#include <iostream>
#include <vector>

using namespace dealii;

int
main()
{
  constexpr int      dim = 2;
  Triangulation<dim> tria;
  GridGenerator::hyper_ball(tria);
  tria.refine_global(2);
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  std::vector<typename Triangulation<dim>::active_cell_iterator> cells;
  for (const auto &cell : tria.active_cell_iterators())
    cells.push_back(cell);
  ah.define_agglomerate(cells);
  const FE_DGQ<dim> fe(1);
  ah.distribute_agglomerated_dofs(fe);

  const MappingQ<dim>            mapping(6);
  const UpdateFlags              flags = update_values | update_JxW_values;
  FEPolytopeValues<dim>          fe_values(mapping, fe, QGauss<dim>(7), flags);
  FEPolytopeInterfaceValues<dim> fe_iv(mapping, fe, QGauss<dim - 1>(7), flags);

  // The sum of all the shape functions is one.
  const auto polytope = ah.begin();
  double     area = 0., perimeter = 0.;
  fe_values.reinit(polytope);
  for (const unsigned int q : fe_values.quadrature_point_indices())
    for (const unsigned int i : fe_values.dof_indices())
      area += fe_values.shape_value(i, q) * fe_values.JxW(q);
  for (unsigned int f = 0; f < polytope->n_faces(); ++f)
    {
      fe_iv.reinit(polytope, f);
      for (const unsigned int q : fe_iv.quadrature_point_indices())
        for (const unsigned int i : fe_iv.dof_indices())
          perimeter += fe_iv.jump_in_shape_values(i, q) * fe_iv.JxW(q);
    }

  std::cout << "Area: " << area << std::endl
            << "Perimeter: " << perimeter << std::endl;
}
