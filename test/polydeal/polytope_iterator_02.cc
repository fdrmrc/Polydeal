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

// Check the state of the iterators returned by AgglomerationHandler::begin()
// and AgglomerationHandler::end(), for any number of polytopes.

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <agglomeration_handler.h>

#include <iostream>
#include <utility>

using namespace dealii;

template <int dim>
void
test()
{
  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria);
  tria.refine_global(1);

  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  for (const auto &cell : tria.active_cell_iterators())
    {
      ah.define_agglomerate({cell});
      AssertThrow(ah.begin().state() == IteratorState::valid,
                  ExcInternalError());
      AssertThrow(ah.end().state() == IteratorState::past_the_end,
                  ExcInternalError());
      AssertThrow(std::as_const(ah).end().state() ==
                    IteratorState::past_the_end,
                  ExcInternalError());
    }

  std::cout << dim << "D: Ok" << std::endl;
}



int
main()
{
  test<2>();
  test<3>();
}
