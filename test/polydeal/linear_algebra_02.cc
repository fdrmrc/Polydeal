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

// Use the vectors of Trilinos and of PETSc for a function on polytopes. The
// function is linear, so it is in the finite element space.
//
// Its jumps between two polytopes must be zero, also if they belong to
// different processes. This needs a vector with ghost entries. The
// interpolation to the background mesh must be exact, with and without a
// matrix, and the error must be zero.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgq.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/petsc_vector.h>
#include <deal.II/lac/trilinos_vector.h>

#include <deal.II/numerics/vector_tools_interpolate.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <poly_data_out.h>
#include <poly_utils.h>

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace dealii;

template <int dim, typename VectorType>
void
test(const std::string &backend)
{
  parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(tria);
  tria.refine_global(6 - dim);

  // Make two polytopes out of the children of each cell: the first child, and
  // all the others. They always belong to the same process.
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  for (const auto &cell : tria.cell_iterators_on_level(5 - dim))
    if (cell->has_children() && cell->child(0)->is_locally_owned())
      {
        std::vector<typename Triangulation<dim>::active_cell_iterator> cells;
        for (unsigned int c = 1; c < cell->n_children(); ++c)
          cells.push_back(cell->child(c));
        ah.define_agglomerate({cell->child(0)});
        ah.define_agglomerate(cells);
      }
  const FE_DGQ<dim> fe(1);
  ah.distribute_agglomerated_dofs(fe);

  const ScalarFunctionFromFunctionObject<dim> function(
    [](const Point<dim> &p) { return 1. + p[0] - 2. * p[dim - 1]; });
  const IndexSet &locally_owned_dofs = ah.agglo_dh.locally_owned_dofs();
  VectorType      solution(locally_owned_dofs, MPI_COMM_WORLD);
  VectorTools::interpolate(ah.get_agglomeration_mapping(),
                           ah.agglo_dh,
                           function,
                           solution);

  // The jumps also need the degrees of freedom of neighbors whose master cell
  // is not a ghost cell, see fe_polytope_interface_values_01.
  IndexSet interface_dofs =
    DoFTools::extract_locally_relevant_dofs(ah.agglo_dh);
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      for (unsigned int f = 0; f < polytope->n_faces(); ++f)
        if (!polytope->at_boundary(f))
          {
            polytope->neighbor(f)->get_dof_indices(dof_indices);
            interface_dofs.add_indices(dof_indices.begin(), dof_indices.end());
          }
  VectorType ghosted_solution(locally_owned_dofs,
                              interface_dofs,
                              MPI_COMM_WORLD);
  ghosted_solution = solution;

  FEPolytopeInterfaceValues<dim> fe_iv(ah.get_mapping(),
                                       fe,
                                       QGauss<dim - 1>(fe.degree + 1),
                                       update_values |
                                         update_quadrature_points);
  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      for (unsigned int f = 0; f < polytope->n_faces(); ++f)
        if (!polytope->at_boundary(f))
          {
            fe_iv.reinit(polytope, f);
            std::vector<double> jumps(fe_iv.n_quadrature_points());
            std::vector<double> averages(fe_iv.n_quadrature_points());
            fe_iv.get_jump_in_function_values(ghosted_solution, jumps);
            fe_iv.get_average_of_function_values(ghosted_solution, averages);
            for (const unsigned int q : fe_iv.quadrature_point_indices())
              AssertThrow(std::abs(jumps[q]) < 1e-12 &&
                            std::abs(averages[q] -
                                     function.value(
                                       fe_iv.quadrature_point(q))) < 1e-12,
                          ExcMessage("The values on a face are wrong."));
          }

  for (const bool on_the_fly : {true, false})
    {
      VectorType fine_solution;
      PolyUtils::interpolate_to_fine_grid(ah,
                                          fine_solution,
                                          solution,
                                          on_the_fly);
      VectorType exact_values(ah.output_dh.locally_owned_dofs(),
                              MPI_COMM_WORLD);
      VectorTools::interpolate(ah.output_dh, function, exact_values);
      fine_solution -= exact_values;
      AssertThrow(fine_solution.linfty_norm() < 1e-12,
                  ExcMessage("The interpolation is not exact."));
    }

  // Without a quadrature, compute_global_error() uses that of the handler.
  ah.initialize_fe_values(QGauss<dim>(fe.degree + 1),
                          update_values | update_gradients |
                            update_quadrature_points | update_JxW_values);
  std::vector<double> errors;
  PolyUtils::compute_global_error(
    ah, solution, function, {VectorTools::L2_norm}, errors);
  AssertThrow(errors[0] < 1e-12, ExcMessage("The error is not zero."));

#ifdef DEAL_II_WITH_VTK
  // Only check that the writer accepts the vector.
  PolyUtils::write_vtu_with_pvtu_record(
    ah, solution, {"u"}, "", "solution", 0, MPI_COMM_WORLD);
#endif

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << dim << "D, " << backend << ": Ok" << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  test<2, TrilinosWrappers::MPI::Vector>("Trilinos");
  test<2, PETScWrappers::MPI::Vector>("PETSc");
  test<3, TrilinosWrappers::MPI::Vector>("Trilinos");
  test<3, PETScWrappers::MPI::Vector>("PETSc");
}
