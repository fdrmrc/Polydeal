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

// Solve the Poisson problem with Trilinos and with PETSc in the same program.
// The mesh and its polytopes are the same for each number of processes. Both
// backends must give the same matrix, the same solution with a direct solver,
// and the same errors. The conjugate gradient method with the algebraic
// multigrid preconditioner of each backend must converge to this solution.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/fe/fe_dgq.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/petsc_vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
#include <fe_polytope_values.h>
#include <poly_utils.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace dealii;

// Check that two vectors of different backends have the same entries.
void
compare(const TrilinosWrappers::MPI::Vector &trilinos_vector,
        const PETScWrappers::MPI::Vector    &petsc_vector,
        const double                         tolerance)
{
  double difference = 0.;
  for (const auto i : trilinos_vector.locally_owned_elements())
    difference =
      std::max(difference, std::abs(trilinos_vector(i) - petsc_vector(i)));
  AssertThrow(Utilities::MPI::max(difference, MPI_COMM_WORLD) < tolerance,
              ExcMessage("The vectors are different."));
}



// The exact solution is zero on the boundary of [-1,1]^dim, so there are no
// boundary terms.
template <int dim, typename VectorType>
void
assemble_rhs(const AgglomerationHandler<dim>      &ah,
             const Functions::CosineFunction<dim> &exact_solution,
             VectorType                           &system_rhs)
{
  const unsigned int    dofs_per_cell = ah.n_dofs_per_cell();
  FEPolytopeValues<dim> fe_values(ah.get_mapping(),
                                  ah.get_fe(),
                                  QGauss<dim>(ah.get_fe().degree + 1),
                                  update_values | update_quadrature_points |
                                    update_JxW_values);
  Vector<double>        cell_rhs(dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  system_rhs = 0.;
  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      {
        fe_values.reinit(polytope);
        cell_rhs = 0.;
        for (const unsigned int q : fe_values.quadrature_point_indices())
          for (const unsigned int i : fe_values.dof_indices())
            cell_rhs(i) -=
              exact_solution.laplacian(fe_values.quadrature_point(q)) *
              fe_values.shape_value(i, q) * fe_values.JxW(q);
        polytope->get_dof_indices(local_dof_indices);
        system_rhs.add(local_dof_indices, cell_rhs);
      }
  system_rhs.compress(VectorOperation::add);
}



template <typename MatrixType, typename VectorType, typename PreconditionType>
void
solve_with_cg(const MatrixType       &system_matrix,
              VectorType             &solution,
              const VectorType       &system_rhs,
              const PreconditionType &preconditioner)
{
  SolverControl        solver_control(200, 1e-12 * system_rhs.l2_norm());
  SolverCG<VectorType> solver(solver_control);
  solution = 0.;
  solver.solve(system_matrix, solution, system_rhs, preconditioner);
}



template <int dim>
void
test(const unsigned int n_refinements)
{
  parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(tria, -1., 1.);
  tria.refine_global(n_refinements);

  // Make two polytopes out of the children of each cell: the first child, and
  // all the others. They always belong to the same process.
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  for (const auto &cell : tria.cell_iterators_on_level(n_refinements - 1))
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

  const QGauss<dim>                quadrature(fe.degree + 1);
  const QGauss<dim - 1>            face_quadrature(fe.degree + 1);
  TrilinosWrappers::SparseMatrix   trilinos_matrix;
  PETScWrappers::MPI::SparseMatrix petsc_matrix;
  PolyUtils::assemble_dg_matrix(trilinos_matrix,
                                ah,
                                quadrature,
                                face_quadrature);
  PolyUtils::assemble_dg_matrix(petsc_matrix, ah, quadrature, face_quadrature);
  const double norm = trilinos_matrix.frobenius_norm();
  AssertThrow(std::abs(petsc_matrix.frobenius_norm() - norm) < 1e-12 * norm,
              ExcMessage("The norms of the matrices are different."));

  const IndexSet               &owned_dofs = ah.agglo_dh.locally_owned_dofs();
  TrilinosWrappers::MPI::Vector trilinos_solution(owned_dofs, MPI_COMM_WORLD);
  TrilinosWrappers::MPI::Vector trilinos_rhs(owned_dofs, MPI_COMM_WORLD);
  PETScWrappers::MPI::Vector    petsc_solution(owned_dofs, MPI_COMM_WORLD);
  PETScWrappers::MPI::Vector    petsc_rhs(owned_dofs, MPI_COMM_WORLD);

  // Multiply the matrices with a few vectors.
  for (unsigned int k = 1; k <= 3; ++k)
    {
      for (const auto i : owned_dofs)
        {
          trilinos_solution(i) = std::cos(k * i);
          petsc_solution(i)    = std::cos(k * i);
        }
      trilinos_solution.compress(VectorOperation::insert);
      petsc_solution.compress(VectorOperation::insert);
      trilinos_matrix.vmult(trilinos_rhs, trilinos_solution);
      petsc_matrix.vmult(petsc_rhs, petsc_solution);
      compare(trilinos_rhs, petsc_rhs, 1e-12 * norm);
    }

  const Functions::CosineFunction<dim> exact_solution;
  assemble_rhs(ah, exact_solution, trilinos_rhs);
  assemble_rhs(ah, exact_solution, petsc_rhs);
  compare(trilinos_rhs, petsc_rhs, 1e-14);

  // Solve with a direct solver. SparseDirectMUMPS needs the communicator of the
  // matrix, which PETSc has duplicated.
  SolverControl                  solver_control;
  TrilinosWrappers::SolverDirect trilinos_solver(solver_control);
  trilinos_solver.solve(trilinos_matrix, trilinos_solution, trilinos_rhs);
  SparseDirectMUMPS petsc_solver(SparseDirectMUMPS::AdditionalData(),
                                 petsc_matrix.get_mpi_communicator());
  petsc_solver.initialize(petsc_matrix);
  petsc_solver.vmult(petsc_solution, petsc_rhs);
  compare(trilinos_solution, petsc_solution, 1e-10);

  const auto print_errors = [&](const std::string &name, const auto &solution) {
    std::vector<double> errors;
    PolyUtils::compute_global_error(ah,
                                    solution,
                                    exact_solution,
                                    QGauss<dim>(fe.degree + 3),
                                    {VectorTools::L2_norm,
                                     VectorTools::H1_seminorm},
                                    errors);
    if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      std::cout << dim << "D, " << ah.n_dofs() << " unknowns, " << name
                << ": L2 error " << errors[0] << ", H1 error " << errors[1]
                << std::endl;
  };
  print_errors("Trilinos", trilinos_solution);
  print_errors("PETSc", petsc_solution);

  // Solve again with algebraic multigrid: ML and BoomerAMG.
  TrilinosWrappers::PreconditionAMG trilinos_preconditioner;
  trilinos_preconditioner.initialize(trilinos_matrix);
  TrilinosWrappers::MPI::Vector trilinos_cg_solution(owned_dofs,
                                                     MPI_COMM_WORLD);
  solve_with_cg(trilinos_matrix,
                trilinos_cg_solution,
                trilinos_rhs,
                trilinos_preconditioner);
  compare(trilinos_cg_solution, petsc_solution, 1e-10);

  PETScWrappers::PreconditionBoomerAMG::AdditionalData data;
  data.symmetric_operator = true;
  PETScWrappers::PreconditionBoomerAMG petsc_preconditioner;
  petsc_preconditioner.initialize(petsc_matrix, data);
  PETScWrappers::MPI::Vector petsc_cg_solution(owned_dofs, MPI_COMM_WORLD);
  solve_with_cg(petsc_matrix,
                petsc_cg_solution,
                petsc_rhs,
                petsc_preconditioner);
  compare(trilinos_solution, petsc_cg_solution, 1e-10);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  for (const unsigned int n_refinements : {3, 4, 5})
    test<2>(n_refinements);
  for (const unsigned int n_refinements : {2, 3})
    test<3>(n_refinements);
}
