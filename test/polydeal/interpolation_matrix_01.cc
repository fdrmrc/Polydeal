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

// PolyUtils::fill_interpolation_matrix() with a SparseMatrix. One must be able
// to use the matrix after the function has returned. The product with a vector
// must be the same as PolyUtils::interpolate_to_fine_grid(), which also has a
// version with a matrix.

#include <deal.II/base/exceptions.h>

#include <deal.II/fe/fe_dgq.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
#include <poly_utils.h>

#include <iostream>
#include <vector>

using namespace dealii;

template <int dim>
void
test()
{
  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria);
  tria.refine_global(6 - dim);

  // Make two polytopes out of the children of each cell: the first child, and
  // all the others.
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  for (const auto &cell : tria.cell_iterators_on_level(5 - dim))
    {
      std::vector<typename Triangulation<dim>::active_cell_iterator> cells;
      for (unsigned int c = 1; c < cell->n_children(); ++c)
        cells.push_back(cell->child(c));
      ah.define_agglomerate({cell->child(0)});
      ah.define_agglomerate(cells);
    }
  ah.distribute_agglomerated_dofs(FE_DGQ<dim>(2));

  SparsityPattern      sparsity_pattern;
  SparseMatrix<double> interpolation_matrix;
  PolyUtils::fill_interpolation_matrix(ah,
                                       sparsity_pattern,
                                       interpolation_matrix);

  Vector<double> solution(ah.n_dofs());
  for (unsigned int i = 0; i < solution.size(); ++i)
    solution(i) = i + 1.;
  Vector<double> fine_solution(interpolation_matrix.m());
  interpolation_matrix.vmult(fine_solution, solution);

  for (const bool on_the_fly : {true, false})
    {
      Vector<double> difference;
      PolyUtils::interpolate_to_fine_grid(ah, difference, solution, on_the_fly);
      difference -= fine_solution;
      AssertThrow(difference.linfty_norm() <
                    1e-12 * fine_solution.linfty_norm(),
                  ExcMessage("The interpolated functions are different."));
    }
  std::cout << dim << "D: Ok" << std::endl;
}



int
main()
{
  test<2>();
  test<3>();
}
