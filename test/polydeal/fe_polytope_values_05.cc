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

// Assemble the matrix of the interior penalty method on polytopes that belong
// to several processes. Each process also assembles it alone, on the serial
// mesh. Both matrices must have the same entries, also those that couple two
// polytopes of different processes.

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_simplex_p.h>

#include <deal.II/grid/cell_id.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/trilinos_sparse_matrix.h>

#include <agglomeration_handler.h>
#include <poly_utils.h>

#include <cmath>
#include <iostream>
#include <map>
#include <vector>

using namespace dealii;

// A polytope consists of the cells with the same material id.
template <int dim>
void
define_agglomerates(AgglomerationHandler<dim> &ah)
{
  std::map<types::material_id,
           std::vector<typename Triangulation<dim>::active_cell_iterator>>
    polytopes;
  for (const auto &cell : ah.get_triangulation().active_cell_iterators())
    if (cell->is_locally_owned())
      polytopes[cell->material_id()].push_back(cell);
  for (const auto &[id, cells] : polytopes)
    ah.define_agglomerate(cells);
}



template <int dim>
void
test(const Triangulation<dim>  &tria,
     const Triangulation<dim>  &serial_tria,
     const FiniteElement<dim>  &fe,
     const Quadrature<dim>     &quadrature,
     const Quadrature<dim - 1> &face_quadrature)
{
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  define_agglomerates(ah);
  ah.distribute_agglomerated_dofs(fe);
  TrilinosWrappers::SparseMatrix matrix;
  PolyUtils::assemble_dg_matrix(matrix, ah, quadrature, face_quadrature);

  const GridTools::Cache<dim> cached_serial_tria(serial_tria);
  AgglomerationHandler<dim>   serial_ah(cached_serial_tria);
  define_agglomerates(serial_ah);
  serial_ah.distribute_agglomerated_dofs(fe);
  TrilinosWrappers::SparseMatrix serial_matrix;
  PolyUtils::assemble_dg_matrix(serial_matrix,
                                serial_ah,
                                quadrature,
                                face_quadrature);
  AssertThrow(matrix.m() == serial_matrix.m(), ExcInternalError());

  // The numbering of the degrees of freedom depends on the number of processes,
  // but the polytopes have the same ids.
  std::vector<types::global_dof_index> rows(fe.n_dofs_per_cell());
  std::vector<types::global_dof_index> columns(fe.n_dofs_per_cell());
  std::map<CellId, std::vector<types::global_dof_index>> serial_dof_indices;
  for (const auto &polytope : serial_ah.polytope_iterators())
    {
      polytope->get_dof_indices(rows);
      serial_dof_indices[polytope->id()] = rows;
    }

  const double tolerance = 1e-12 * serial_matrix.frobenius_norm();
  const auto   compare   = [&](const auto &polytope, const auto &neighbor) {
    polytope->get_dof_indices(rows);
    neighbor->get_dof_indices(columns);
    const auto &serial_rows    = serial_dof_indices.at(polytope->id());
    const auto &serial_columns = serial_dof_indices.at(neighbor->id());
    for (unsigned int i = 0; i < rows.size(); ++i)
      for (unsigned int j = 0; j < columns.size(); ++j)
        AssertThrow(std::abs(matrix(rows[i], columns[j]) -
                             serial_matrix(serial_rows[i], serial_columns[j])) <
                      tolerance,
                    ExcMessage("The matrices are different."));
  };

  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      {
        compare(polytope, polytope);
        for (unsigned int f = 0; f < polytope->n_faces(); ++f)
          if (!polytope->at_boundary(f))
            compare(polytope, polytope->neighbor(f));
      }

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << fe.get_name() << ": Ok" << std::endl;
}



template <int dim>
void
test()
{
  const unsigned int n_cells     = (dim == 2 ? 8 : 4);
  const unsigned int n_polytopes = 12;
  const unsigned int n_processes =
    Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);

  for (const bool simplices : {false, true})
    {
      Triangulation<dim> serial_tria;
      if (simplices)
        GridGenerator::subdivided_hyper_cube_with_simplices(serial_tria,
                                                            n_cells);
      else
        GridGenerator::subdivided_hyper_cube(serial_tria, n_cells);

      // The polytopes must not depend on the number of processes. Define them
      // first, and then distribute them.
      GridTools::partition_triangulation(n_polytopes, serial_tria);
      for (const auto &cell : serial_tria.active_cell_iterators())
        {
          const unsigned int polytope = cell->subdomain_id();
          cell->set_material_id(polytope);
          cell->set_subdomain_id(polytope * n_processes / n_polytopes);
        }
      parallel::fullydistributed::Triangulation<dim> tria(MPI_COMM_WORLD);
      tria.create_triangulation(
        TriangulationDescription::Utilities::
          create_description_from_triangulation(serial_tria, MPI_COMM_WORLD));

      for (unsigned int degree = 1; degree <= (dim == 2 ? 3 : 2); ++degree)
        if (simplices)
          test(tria,
               serial_tria,
               FE_SimplexDGP<dim>(degree),
               QGaussSimplex<dim>(degree + 1),
               QGaussSimplex<dim - 1>(degree + 1));
        else
          {
            const QGauss<dim>     quadrature(degree + 1);
            const QGauss<dim - 1> face_quadrature(degree + 1);
            test(tria,
                 serial_tria,
                 FE_DGQ<dim>(degree),
                 quadrature,
                 face_quadrature);
            test(tria,
                 serial_tria,
                 FE_DGP<dim>(degree),
                 quadrature,
                 face_quadrature);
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
