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

// Solve the Poisson problem with the symmetric interior penalty method. The
// program uses FEPolytopeValues and FEPolytopeInterfaceValues in the same way
// as other programs use FEValues and FEInterfaceValues. The exact solution is
// in the finite element space, so the discrete solution must be the exact one.
// PolyUtils::assemble_dg_matrix() must give the same matrix.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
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

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_sparsity_pattern.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>
#include <poly_utils.h>

#include <cmath>
#include <iostream>
#include <vector>

using namespace dealii;

template <int dim>
class ExactSolution : public Function<dim>
{
public:
  double
  value(const Point<dim> &p, const unsigned int = 0) const override
  {
    return p[0] * p[0] + p[0] * p[dim - 1] - p[1];
  }

  Tensor<1, dim>
  gradient(const Point<dim> &p, const unsigned int = 0) const override
  {
    Tensor<1, dim> gradient;
    gradient[0] = 2. * p[0] + p[dim - 1];
    gradient[1] = -1.;
    gradient[dim - 1] += p[0];
    return gradient;
  }
};

constexpr double right_hand_side = -2.;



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

  TrilinosWrappers::SparsityPattern sparsity_pattern;
  ah.create_agglomeration_sparsity_pattern(sparsity_pattern);
  TrilinosWrappers::SparseMatrix system_matrix;
  system_matrix.reinit(sparsity_pattern);
  const IndexSet               &owned_dofs = ah.agglo_dh.locally_owned_dofs();
  TrilinosWrappers::MPI::Vector system_rhs(owned_dofs, MPI_COMM_WORLD);
  AffineConstraints<double>     constraints;
  constraints.close();

  FEPolytopeValues<dim>          fe_values(ah.get_mapping(),
                                           fe,
                                           quadrature,
                                           update_values | update_gradients |
                                             update_JxW_values);
  FEPolytopeInterfaceValues<dim> fe_iv(ah.get_mapping(),
                                       fe,
                                       face_quadrature,
                                       update_values | update_gradients |
                                         update_quadrature_points |
                                         update_JxW_values |
                                         update_normal_vectors);

  const ExactSolution<dim>             exact_solution;
  std::vector<types::global_dof_index> local_dof_indices(fe.n_dofs_per_cell());
  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      {
        fe_values.reinit(polytope);
        FullMatrix<double> cell_matrix(fe_values.dofs_per_cell);
        Vector<double>     cell_rhs(fe_values.dofs_per_cell);
        for (const unsigned int q : fe_values.quadrature_point_indices())
          for (const unsigned int i : fe_values.dof_indices())
            {
              for (const unsigned int j : fe_values.dof_indices())
                cell_matrix(i, j) += fe_values.shape_grad(i, q) *
                                     fe_values.shape_grad(j, q) *
                                     fe_values.JxW(q);
              cell_rhs(i) += right_hand_side * fe_values.shape_value(i, q) *
                             fe_values.JxW(q);
            }
        polytope->get_dof_indices(local_dof_indices);
        constraints.distribute_local_to_global(
          cell_matrix, cell_rhs, local_dof_indices, system_matrix, system_rhs);

        for (unsigned int f = 0; f < polytope->n_faces(); ++f)
          {
            // Visit each interface only once.
            if (!polytope->at_boundary(f) &&
                polytope->neighbor(f)->id() < polytope->id())
              continue;

            fe_iv.reinit(polytope, f);
            const double penalty =
              10. * (fe.degree + 1) * (fe.degree + dim) / polytope->diameter();
            FullMatrix<double> face_matrix(fe_iv.n_current_interface_dofs());
            Vector<double>     face_rhs(fe_iv.n_current_interface_dofs());
            for (const unsigned int q : fe_iv.quadrature_point_indices())
              {
                const Tensor<1, dim> &normal = fe_iv.normal_vector(q);
                for (const unsigned int i : fe_iv.dof_indices())
                  for (const unsigned int j : fe_iv.dof_indices())
                    face_matrix(i, j) +=
                      (penalty * fe_iv.jump_in_shape_values(i, q) *
                         fe_iv.jump_in_shape_values(j, q) -
                       fe_iv.average_of_shape_gradients(i, q) * normal *
                         fe_iv.jump_in_shape_values(j, q) -
                       fe_iv.jump_in_shape_values(i, q) *
                         fe_iv.average_of_shape_gradients(j, q) * normal) *
                      fe_iv.JxW(q);

                if (fe_iv.at_boundary())
                  for (const unsigned int i : fe_iv.dof_indices())
                    face_rhs(i) +=
                      (penalty * fe_iv.jump_in_shape_values(i, q) -
                       fe_iv.average_of_shape_gradients(i, q) * normal) *
                      exact_solution.value(fe_iv.quadrature_point(q)) *
                      fe_iv.JxW(q);
              }
            constraints.distribute_local_to_global(
              face_matrix,
              face_rhs,
              fe_iv.get_interface_dof_indices(),
              system_matrix,
              system_rhs);
          }
      }
  system_matrix.compress(VectorOperation::add);
  system_rhs.compress(VectorOperation::add);

  TrilinosWrappers::SparseMatrix matrix;
  PolyUtils::assemble_dg_matrix(matrix, ah, quadrature, face_quadrature);
  matrix.add(-1., system_matrix);
  AssertThrow(matrix.frobenius_norm() < 1e-12 * system_matrix.frobenius_norm(),
              ExcMessage("The matrices are different."));

  TrilinosWrappers::MPI::Vector  solution(owned_dofs, MPI_COMM_WORLD);
  SolverControl                  solver_control(1, 1e-10);
  TrilinosWrappers::SolverDirect solver(solver_control);
  solver.solve(system_matrix, solution, system_rhs);

  std::vector<double> errors;
  PolyUtils::compute_global_error(ah,
                                  solution,
                                  exact_solution,
                                  quadrature,
                                  {VectorTools::L2_norm,
                                   VectorTools::H1_seminorm},
                                  errors);
  AssertThrow(errors[0] < 1e-10 && errors[1] < 1e-9,
              ExcMessage("The discrete solution is not the exact one."));

  // Compare with zero to get the norms of the solution, which are known.
  PolyUtils::compute_global_error(ah,
                                  solution,
                                  Functions::ZeroFunction<dim>(),
                                  quadrature,
                                  {VectorTools::H1_seminorm,
                                   VectorTools::L2_norm},
                                  errors);
  const double L2_norm = std::sqrt(dim == 2 ? 41. / 180. : 14. / 45.);
  AssertThrow(std::abs(errors[0] - std::sqrt(dim + 1.)) < 1e-9 &&
                std::abs(errors[1] - L2_norm) < 1e-9,
              ExcMessage("The norms are wrong."));

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << fe.get_name() << ": Ok" << std::endl;
}



template <int dim>
void
test()
{
  const unsigned int n_cells = (dim == 2 ? 8 : 4);
  const unsigned int degree  = 2;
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
