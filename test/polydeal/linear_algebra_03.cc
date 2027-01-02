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

// PolyUtils::assemble_dg_matrix_on_standard_mesh() with Trilinos and with
// PETSc. A process also computes entries for the rows of other processes. The
// norms must not depend on the backend.

#include <deal.II/base/mpi.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/petsc_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <agglomeration_handler.h>
#include <poly_utils.h>

#include <iostream>
#include <string>

using namespace dealii;

template <int dim, typename MatrixType, typename VectorType>
void
test(const std::string &backend)
{
  Triangulation<dim> serial_tria;
  GridGenerator::subdivided_hyper_cube_with_simplices(serial_tria, 4);
  GridTools::partition_triangulation(
    Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD), serial_tria);
  parallel::fullydistributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(
      serial_tria, MPI_COMM_WORLD));

  const MappingFE<dim>     mapping(FE_SimplexP<dim>(1));
  const FE_SimplexDGP<dim> fe(1);
  DoFHandler<dim>          dof_handler(tria);
  dof_handler.distribute_dofs(fe);

  MatrixType system_matrix;
  VectorType system_rhs;
  PolyUtils::assemble_dg_matrix_on_standard_mesh(
    system_matrix, system_rhs, mapping, fe, dof_handler);

  const double matrix_norm = system_matrix.frobenius_norm();
  const double rhs_norm    = system_rhs.l2_norm();
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << dim << "D, " << backend << ": norm of the matrix "
              << matrix_norm << ", norm of the right hand side " << rhs_norm
              << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  test<2, TrilinosWrappers::SparseMatrix, TrilinosWrappers::MPI::Vector>(
    "Trilinos");
  test<2, PETScWrappers::MPI::SparseMatrix, PETScWrappers::MPI::Vector>(
    "PETSc");
  test<3, TrilinosWrappers::SparseMatrix, TrilinosWrappers::MPI::Vector>(
    "Trilinos");
  test<3, PETScWrappers::MPI::SparseMatrix, PETScWrappers::MPI::Vector>(
    "PETSc");
}
