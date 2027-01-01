/* ---------------------------------------------------------------------
 *
 * Copyright (C) 2022 by the polyDEAL authors
 *
 * This file is part of the deal.II library.
 *
 * The deal.II library is free software; you can use it, redistribute
 * it, and/or modify it under the terms of the GNU Lesser General
 * Public License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 * The full text of the license can be found in the file LICENSE.md at
 * the top level directory of deal.II.
 *
 * ---------------------------------------------------------------------
 */


// Similar to exact_solutions.cc, but in the distributed setting.



#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools_integrate_difference.templates.h>
#include <deal.II/numerics/vector_tools_interpolate.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>
#include <poly_utils.h>


using namespace dealii;

static constexpr double TOL = 1e-14;

template <int dim>
class LinearFunction : public Function<dim>
{
public:
  LinearFunction(const std::vector<int> &coeffs)
  {
    Assert(coeffs.size() <= dim, ExcMessage("Wrong size!"));
    coefficients.resize(coeffs.size());
    for (size_t i = 0; i < coeffs.size(); i++)
      coefficients[i] = coeffs[i];
  }
  virtual double
  value(const Point<dim> &p, const unsigned int component = 0) const override;

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/) const override;

  std::vector<int> coefficients;
};

template <int dim>
double
LinearFunction<dim>::value(const Point<dim> &p, const unsigned int) const
{
  double value = 0.;
  for (size_t i = 0; i < coefficients.size(); i++)
    value += coefficients[i] * p[i];
  return value;
}



template <int dim>
void
LinearFunction<dim>::value_list(const std::vector<Point<dim>> &points,
                                std::vector<double>           &values,
                                const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = value(points[i]);
}

template <int dim>
class RightHandSide : public Function<dim>
{
public:
  RightHandSide()
    : Function<dim>()
  {}

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/ = 0) const override;
};


template <int dim>
void
RightHandSide<dim>::value_list(const std::vector<Point<dim>> &points,
                               std::vector<double>           &values,
                               const unsigned int /*component*/) const
{
  (void)points;
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = 0.;
}



template <int dim>
class SolutionLinear : public Function<dim>
{
public:
  SolutionLinear()
    : Function<dim>()
  {}

  virtual double
  value(const Point<dim> &p, const unsigned int component = 0) const override;

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/) const override;

  virtual Tensor<1, dim>
  gradient(const Point<dim>  &p,
           const unsigned int component = 0) const override;
};

template <int dim>
double
SolutionLinear<dim>::value(const Point<dim> &p, const unsigned int) const
{
  return p[0] + p[1] - 1; // linear
}

template <int dim>
Tensor<1, dim>
SolutionLinear<dim>::gradient(const Point<dim> &p, const unsigned int) const
{
  Assert(dim == 2, ExcMessage("This test only works in 2D."));
  (void)p;
  Tensor<1, dim> return_value;
  return_value[0] = 1.;
  return_value[1] = 1.;
  return return_value;
}


template <int dim>
void
SolutionLinear<dim>::value_list(const std::vector<Point<dim>> &points,
                                std::vector<double>           &values,
                                const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = this->value(points[i]);
}

template <int dim>
void
do_test()
{
  const MPI_Comm &comm    = MPI_COMM_WORLD;
  const unsigned  n_ranks = Utilities::MPI::n_mpi_processes(comm);
  Assert(n_ranks == 3,
         ExcMessage("This test is meant to be run with 3 ranks only."));
  if (Utilities::MPI::this_mpi_process(comm) == 0)
    std::cout << "Running with " << n_ranks
              << " MPI ranks in " + std::to_string(dim) << "D." << std::endl;

  parallel::distributed::Triangulation<dim> tria(comm);

  GridGenerator::hyper_cube(tria);
  tria.refine_global(3);

  AffineConstraints<double> constraints;
  constraints.close();
  TrilinosWrappers::SparseMatrix system_matrix;
  TrilinosWrappers::MPI::Vector  system_rhs;

  GridTools::Cache<dim>     cached_tria(tria);
  AgglomerationHandler<dim> ah(cached_tria);


  // For each rank, store each locally owned cell as a polytope
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      ah.define_agglomerate({cell});



  // Check ghosted indices
  FE_DGQ<dim> fe_dg(1);

  const unsigned int quadrature_degree      = 2 * fe_dg.get_degree() + 1;
  const unsigned int face_quadrature_degree = 2 * fe_dg.get_degree() + 1;
  ah.distribute_agglomerated_dofs(
    fe_dg); // setup_ghost_polytopes has been called here

  FEPolytopeValues<dim>          fe_values(ah.get_mapping(),
                                           fe_dg,
                                           QGauss<dim>(quadrature_degree),
                                           update_values | update_gradients |
                                             update_quadrature_points |
                                             update_JxW_values);
  FEPolytopeInterfaceValues<dim> fe_iv(ah.get_mapping(),
                                       fe_dg,
                                       QGauss<dim - 1>(face_quadrature_degree),
                                       update_values | update_gradients |
                                         update_quadrature_points |
                                         update_normal_vectors |
                                         update_JxW_values);

  TrilinosWrappers::SparsityPattern dsp;
  ah.create_agglomeration_sparsity_pattern(dsp);
  system_matrix.reinit(dsp);

  const IndexSet &locally_owned_dofs = ah.agglo_dh.locally_owned_dofs();
  const IndexSet  locally_relevant_dofs =
    DoFTools::extract_locally_relevant_dofs(ah.agglo_dh);

  system_rhs.reinit(locally_owned_dofs, comm);

  std::unique_ptr<const RightHandSide<dim>> rhs_function;
  rhs_function = std::make_unique<const RightHandSide<dim>>();



  const unsigned int dofs_per_cell = fe_dg.n_dofs_per_cell();

  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double>     cell_rhs(dofs_per_cell);

  // A face has the degrees of freedom of one or two polytopes.
  FullMatrix<double> face_matrix;
  Vector<double>     face_rhs;

  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);


  SolutionLinear<dim> analytical_solution;
  double              test_bdary = 0.;
  LinearFunction<dim> linear_func{{1, 1}};
  double              test_integral = 0.;
  double              test_volume   = 0.;

  for (const auto &polytope : ah.polytope_iterators())
    {
      if (polytope->is_locally_owned())
        {
          cell_matrix = 0.;
          cell_rhs    = 0.;
          fe_values.reinit(polytope);

          const auto         &q_points  = fe_values.get_quadrature_points();
          const unsigned int  n_qpoints = q_points.size();
          std::vector<double> rhs(n_qpoints);
          rhs_function->value_list(q_points, rhs);

          std::vector<double> linear_values(n_qpoints);
          linear_func.value_list(q_points, linear_values, 1);

          for (const unsigned int q_index :
               fe_values.quadrature_point_indices())
            {
              for (const unsigned int i : fe_values.dof_indices())
                {
                  for (const unsigned int j : fe_values.dof_indices())
                    cell_matrix(i, j) += fe_values.shape_grad(i, q_index) *
                                         fe_values.shape_grad(j, q_index) *
                                         fe_values.JxW(q_index);
                  cell_rhs(i) += fe_values.shape_value(i, q_index) *
                                 rhs[q_index] * fe_values.JxW(q_index);
                }
              test_integral += linear_values[q_index] * fe_values.JxW(q_index);
              test_volume += fe_values.JxW(q_index);
            }

          // distribute volumetric DoFs
          polytope->get_dof_indices(local_dof_indices);
          constraints.distribute_local_to_global(cell_matrix,
                                                 cell_rhs,
                                                 local_dof_indices,
                                                 system_matrix,
                                                 system_rhs);

          // Face terms
          const double dummy_hf = polytope.master_cell()->face(0)->measure();
          const double dummy_penalty = 10.;
          for (unsigned int f = 0; f < polytope->n_faces(); ++f)
            {
              // Visit each interface only once, also if the neighbor belongs to
              // another process.
              if (!polytope->at_boundary(f) &&
                  polytope->neighbor(f)->id() < polytope->id())
                continue;

              fe_iv.reinit(polytope, f);
              const unsigned int n_face_dofs = fe_iv.n_current_interface_dofs();
              face_matrix.reinit(n_face_dofs, n_face_dofs);
              face_rhs.reinit(n_face_dofs);

              // At the boundary, the jump and the average are the value itself.
              for (const unsigned int q_index :
                   fe_iv.quadrature_point_indices())
                {
                  const Tensor<1, dim> &normal = fe_iv.normal_vector(q_index);
                  for (const unsigned int i : fe_iv.dof_indices())
                    for (const unsigned int j : fe_iv.dof_indices())
                      face_matrix(i, j) +=
                        (-fe_iv.jump_in_shape_values(i, q_index) *
                           fe_iv.average_of_shape_gradients(j, q_index) *
                           normal -
                         fe_iv.average_of_shape_gradients(i, q_index) * normal *
                           fe_iv.jump_in_shape_values(j, q_index) +
                         (dummy_penalty / dummy_hf) *
                           fe_iv.jump_in_shape_values(i, q_index) *
                           fe_iv.jump_in_shape_values(j, q_index)) *
                        fe_iv.JxW(q_index);
                }

              if (fe_iv.at_boundary())
                {
                  std::vector<double> analytical_solution_values(
                    fe_iv.n_quadrature_points());
                  analytical_solution.value_list(fe_iv.get_quadrature_points(),
                                                 analytical_solution_values,
                                                 1);
                  for (const unsigned int q_index :
                       fe_iv.quadrature_point_indices())
                    {
                      for (const unsigned int i : fe_iv.dof_indices())
                        face_rhs(i) +=
                          ((dummy_penalty / dummy_hf) *
                             fe_iv.jump_in_shape_values(i, q_index) -
                           fe_iv.average_of_shape_gradients(i, q_index) *
                             fe_iv.normal_vector(q_index)) *
                          analytical_solution_values[q_index] *
                          fe_iv.JxW(q_index);
                      test_bdary += fe_iv.JxW(q_index);
                    }
                }

              constraints.distribute_local_to_global(
                face_matrix,
                face_rhs,
                fe_iv.get_interface_dof_indices(),
                system_matrix,
                system_rhs);
            } // face loop
        } // locally owned polytopes
    }

  system_matrix.compress(VectorOperation::add);
  system_rhs.compress(VectorOperation::add);

  TrilinosWrappers::MPI::Vector locally_relevant_solution;
  locally_relevant_solution.reinit(locally_relevant_dofs, comm);


  SolverControl                  control;
  TrilinosWrappers::SolverDirect solver(control);

  TrilinosWrappers::MPI::Vector completely_distributed_solution(system_rhs);
  solver.solve(system_matrix, completely_distributed_solution, system_rhs);
  constraints.distribute(completely_distributed_solution);
  locally_relevant_solution = completely_distributed_solution;


  // Compute L2 error
  {
    TrilinosWrappers::MPI::Vector interpolated_solution;

    PolyUtils::interpolate_to_fine_grid(ah,
                                        interpolated_solution,
                                        completely_distributed_solution);

    Vector<double> cellwise_error(locally_relevant_solution.size());
    VectorTools::integrate_difference(ah.output_dh,
                                      interpolated_solution,
                                      SolutionLinear<dim>(),
                                      cellwise_error,
                                      QGauss<dim>(2 * fe_dg.degree + 1),
                                      VectorTools::NormType::L2_norm);
    const double error =
      VectorTools::compute_global_error(tria,
                                        cellwise_error,
                                        VectorTools::NormType::L2_norm);

    double bdary_accumulated    = Utilities::MPI::sum(test_bdary, comm);
    double integral_accumulated = Utilities::MPI::sum(test_integral, comm);
    double volume               = Utilities::MPI::sum(test_volume, comm);
    AssertThrow(error < TOL, ExcMessage("L2 error too large."));
    if (Utilities::MPI::this_mpi_process(comm) == 0)
      {
        std::cout << "Volumetric check: " << volume << std::endl;
        std::cout << "Boundary check: " << bdary_accumulated << std::endl;
        std::cout << "Integral check: " << integral_accumulated << std::endl;

        std::cout << "Linear in " + std::to_string(dim) << "D: OK" << std::endl;
      }
  }
}


int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  do_test<2>();
  do_test<3>();
}
