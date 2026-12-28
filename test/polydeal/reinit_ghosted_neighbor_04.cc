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

// Check that AgglomerationHandler::reinit_interface() can be called several
// times on the interfaces with ghosted polytopes: assembling the same matrix
// twice, with the same AgglomerationHandler, must give the same result.

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/fe/fe_dgq.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/trilinos_sparse_matrix.h>

#include <agglomeration_handler.h>
#include <poly_utils.h>

#include <iostream>
#include <vector>

using namespace dealii;

template <int dim>
void
test()
{
  parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(tria);
  tria.refine_global(3);

  // Each process agglomerates all its cells.
  std::vector<typename Triangulation<dim>::active_cell_iterator> cells;
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      cells.push_back(cell);

  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  ah.define_agglomerate_with_check(cells);

  const FE_DGQ<dim> fe(1);
  ah.distribute_agglomerated_dofs(fe);
  ah.initialize_fe_values(QGauss<dim>(fe.degree + 1),
                          update_values | update_gradients | update_JxW_values |
                            update_quadrature_points,
                          QGauss<dim - 1>(fe.degree + 1));

  TrilinosWrappers::SparseMatrix first_matrix, second_matrix;
  PolyUtils::assemble_dg_matrix(first_matrix, fe, ah);
  PolyUtils::assemble_dg_matrix(second_matrix, fe, ah);

  second_matrix.add(-1., first_matrix);
  AssertThrow(second_matrix.frobenius_norm() <
                1e-12 * first_matrix.frobenius_norm(),
              ExcMessage("The second assembly gives a different matrix."));

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << dim << "D: Ok" << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  test<2>();
  test<3>();
}
