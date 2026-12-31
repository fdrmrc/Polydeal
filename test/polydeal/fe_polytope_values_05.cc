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

// Assemble the matrix of the interior penalty method with assemble_dg_matrix()
// and with assemble_dg_matrix_with_polytope_values(). The two matrices must be
// the same, also if some of the polytopes are ghosted.

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_simplex_p.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/trilinos_sparse_matrix.h>

#include <agglomeration_handler.h>
#include <poly_utils.h>

#include <iostream>

using namespace dealii;

template <int dim>
void
test(Triangulation<dim>        &tria,
     const FiniteElement<dim>  &fe,
     const Quadrature<dim>     &quadrature,
     const Quadrature<dim - 1> &face_quadrature)
{
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  PolyUtils::partition_locally_owned_regions(ah,
                                             5,
                                             tria,
                                             SparsityTools::Partitioner::metis);
  ah.distribute_agglomerated_dofs(fe);
  ah.initialize_fe_values(quadrature,
                          update_gradients | update_JxW_values |
                            update_quadrature_points,
                          face_quadrature);

  TrilinosWrappers::SparseMatrix matrix, expected_matrix;
  PolyUtils::assemble_dg_matrix_with_polytope_values(
    matrix, fe, ah, quadrature, face_quadrature);
  PolyUtils::assemble_dg_matrix(expected_matrix, fe, ah);

  expected_matrix.add(-1., matrix);
  AssertThrow(expected_matrix.frobenius_norm() <
                1e-12 * matrix.frobenius_norm(),
              ExcMessage("The matrices are different."));

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << fe.get_name() << ": Ok" << std::endl;
}



template <int dim>
void
test()
{
  const unsigned int n_cells = (dim == 2 ? 8 : 4);
  for (const bool simplices : {false, true})
    {
      Triangulation<dim> serial_tria;
      if (simplices)
        GridGenerator::subdivided_hyper_cube_with_simplices(serial_tria,
                                                            n_cells);
      else
        GridGenerator::subdivided_hyper_cube(serial_tria, n_cells);
      GridTools::partition_triangulation(
        Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD), serial_tria);
      parallel::fullydistributed::Triangulation<dim> tria(MPI_COMM_WORLD);
      tria.create_triangulation(
        TriangulationDescription::Utilities::
          create_description_from_triangulation(serial_tria, MPI_COMM_WORLD));

      for (unsigned int degree = 1; degree <= (dim == 2 ? 3 : 2); ++degree)
        if (simplices)
          test(tria,
               FE_SimplexDGP<dim>(degree),
               QGaussSimplex<dim>(degree + 1),
               QGaussSimplex<dim - 1>(degree + 1));
        else
          {
            const QGauss<dim>     quadrature(degree + 1);
            const QGauss<dim - 1> face_quadrature(degree + 1);
            test(tria, FE_DGQ<dim>(degree), quadrature, face_quadrature);
            test(tria, FE_DGP<dim>(degree), quadrature, face_quadrature);
          }
    }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  test<2>();
  test<3>();
}
