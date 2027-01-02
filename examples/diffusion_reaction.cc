// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) XXXX - YYYY by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------


// Solve the diffusion reaction problem
// -Delta u + cu = f in \Omega
//             u = g on \partial Omega
// where Omega = [0,1]^3
//

#define HEX

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/tria.h>

#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/petsc_compatibility.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools_integrate_difference.templates.h>
#include <deal.II/numerics/vector_tools_interpolate.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>
#include <linear_algebra.h>
#include <poly_utils.h>

using namespace dealii;


template <int dim>
class RightHandSide : public Function<dim>
{
public:
  RightHandSide(const double c = 0.5)
    : Function<dim>()
  {
    reaction_coefficient = c;
  }

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/ = 0) const override;

private:
  double reaction_coefficient;
};


template <int dim>
void
RightHandSide<dim>::value_list(const std::vector<Point<dim>> &points,
                               std::vector<double>           &values,
                               const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < values.size(); ++i)
    {
      const double x = points[i][0];
      const double y = points[i][1];
      const double z = points[i][2];
      values[i] =
        -std::exp(x * y * z) * ((x * y) * (x * y) + (x * z) * (x * z) +
                                (y * z) * (y * z) - reaction_coefficient);
    }
}



template <int dim>
class Solution : public Function<dim>
{
public:
  Solution()
    : Function<dim>()
  {
    static_assert(dim == 3, "Only 3D case is implemented.");
  }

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
Solution<dim>::value(const Point<dim> &p, const unsigned int) const
{
  return std::exp(p[0] * p[1] * p[2]);
}

template <int dim>
Tensor<1, dim>
Solution<dim>::gradient(const Point<dim> &p, const unsigned int) const
{
  Tensor<1, dim> grad;
  const double   sol_at_p = std::exp(p[0] * p[1] * p[2]);
  grad[0]                 = p[1] * p[2] * sol_at_p;
  grad[1]                 = p[0] * p[2] * sol_at_p;
  grad[2]                 = p[0] * p[1] * sol_at_p;
  return grad;
}


template <int dim>
void
Solution<dim>::value_list(const std::vector<Point<dim>> &points,
                          std::vector<double>           &values,
                          const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = this->value(points[i]);
}



/*--------------------------------------------------------------------------*/
// Class describing the 3D diffusion reaction problem.

template <int dim>
class DiffusionReactionProblem
{
public:
  DiffusionReactionProblem(const unsigned int n_local_agglomerates,
                           const unsigned int degree,
                           const double       reaction_coefficient,
                           const MPI_Comm     comm);
  void
  run();

private:
  void
  make_fine_grid(const unsigned int);
  void
  setup_agglomerated_problem(const unsigned int);
  void
  assemble_system();
  void
  solve();
  void
  output_results() const;

  const MPI_Comm comm;
#ifdef HEX
  MappingQ1<dim>  mapping;
  FE_DGQ<dim>     fe_dg;
  QGauss<dim>     quadrature;
  QGauss<dim - 1> face_quadrature;
#else
  MappingFE<dim>         mapping;
  FE_SimplexDGP<dim>     fe_dg;
  QGaussSimplex<dim>     quadrature;
  QGaussSimplex<dim - 1> face_quadrature;
#endif
  const unsigned int n_ranks;

  const unsigned int                             n_local_agglomerates;
  const double                                   reaction_coefficient;
  parallel::fullydistributed::Triangulation<dim> tria_pft;
  ConditionalOStream                             pcout;
  double                                         penalty_constant;


  std::unique_ptr<AgglomerationHandler<dim>> ah;
  AffineConstraints<double>                  constraints;

  IndexSet locally_owned_dofs;
  IndexSet locally_relevant_dofs;

  LA::MPI::SparseMatrix system_matrix;
  LA::MPI::Vector       system_rhs;
  LA::MPI::Vector       locally_relevant_solution;
  LA::MPI::Vector       interpolated_solution;

  Solution<dim> analytical_solution;
};



template <int dim>
DiffusionReactionProblem<dim>::DiffusionReactionProblem(
  const unsigned int n_local_agglomerates,
  const unsigned int degree,
  const double       reaction_coefficient,
  const MPI_Comm     communicator)
  : comm(communicator)
#ifdef HEX
  , mapping()
#else
  , mapping(FE_SimplexP<dim>{1})
#endif
  , fe_dg(degree)
  , quadrature(degree + 1)
  , face_quadrature(degree + 1)
  , n_ranks(Utilities::MPI::n_mpi_processes(comm))
  , n_local_agglomerates(n_local_agglomerates)
  , reaction_coefficient(reaction_coefficient)
  , tria_pft(comm)
  , pcout(std::cout, (Utilities::MPI::this_mpi_process(comm) == 0))
{
  penalty_constant = 10. * degree * degree;
  pcout << "Running with " << n_ranks << " MPI ranks." << std::endl;
}



template <int dim>
void
DiffusionReactionProblem<dim>::make_fine_grid(
  const unsigned int n_global_refinements)
{
  Triangulation<dim> tria;
#ifdef HEX
  GridGenerator::hyper_cube(tria);
  tria.refine_global(n_global_refinements);
#else
  Triangulation<dim> tria_hex;
  GridGenerator::hyper_cube(tria_hex, 0., 1.);
  tria_hex.refine_global(n_global_refinements - 1);
  GridGenerator::convert_hypercube_to_simplex_mesh(tria_hex, tria);
#endif

  // Partition serial triangulation:
  GridTools::partition_triangulation(n_ranks, tria);

  // Create building blocks:
  const TriangulationDescription::Description<dim, dim> description =
    TriangulationDescription::Utilities::create_description_from_triangulation(
      tria, comm);

  tria_pft.create_triangulation(description);
}



template <int dim>
void
DiffusionReactionProblem<dim>::setup_agglomerated_problem(
  const unsigned int n_local_agglomerates)
{
  GridTools::Cache<dim> cached_tria(tria_pft);

  ah = std::make_unique<AgglomerationHandler<dim>>(cached_tria);

  // Call the METIS partitioner to agglomerate within each processor.
  PolyUtils::partition_locally_owned_regions(*ah,
                                             n_local_agglomerates,
                                             tria_pft,
                                             SparsityTools::Partitioner::metis);
  pcout << "Number of cells: " << tria_pft.n_global_active_cells() << std::endl;
}



template <int dim>
void
DiffusionReactionProblem<dim>::assemble_system()
{
  constraints.close();

  ah->distribute_agglomerated_dofs(fe_dg);

  DynamicSparsityPattern dsp;
  ah->create_agglomeration_sparsity_pattern(dsp);

  locally_owned_dofs    = ah->agglo_dh.locally_owned_dofs();
  locally_relevant_dofs = DoFTools::extract_locally_relevant_dofs(ah->agglo_dh);
  system_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, comm);
  system_rhs.reinit(locally_owned_dofs, comm);

  std::unique_ptr<const RightHandSide<dim>> rhs_function;
  rhs_function =
    std::make_unique<const RightHandSide<dim>>(reaction_coefficient);

  FEPolytopeValues<dim>          fe_values(mapping,
                                           fe_dg,
                                           quadrature,
                                           update_values | update_gradients |
                                             update_quadrature_points |
                                             update_JxW_values);
  FEPolytopeInterfaceValues<dim> fe_iv(mapping,
                                       fe_dg,
                                       face_quadrature,
                                       update_values | update_gradients |
                                         update_quadrature_points |
                                         update_normal_vectors |
                                         update_JxW_values);

  const unsigned int dofs_per_cell = fe_dg.n_dofs_per_cell();

  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double>     cell_rhs(dofs_per_cell);

  // A face has the degrees of freedom of one or two polytopes. These objects
  // get their size below.
  FullMatrix<double> face_matrix;
  Vector<double>     face_rhs;

  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  double start_assembly, stop_assembly;
  start_assembly = MPI_Wtime();
  for (const auto &polytope : ah->polytope_iterators())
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

          for (const unsigned int q_index :
               fe_values.quadrature_point_indices())
            for (const unsigned int i : fe_values.dof_indices())
              {
                for (const unsigned int j : fe_values.dof_indices())
                  cell_matrix(i, j) +=
                    (fe_values.shape_grad(i, q_index) *
                       fe_values.shape_grad(j, q_index) +
                     reaction_coefficient * fe_values.shape_value(i, q_index) *
                       fe_values.shape_value(j, q_index)) *
                    fe_values.JxW(q_index);
                cell_rhs(i) += fe_values.shape_value(i, q_index) *
                               rhs[q_index] * fe_values.JxW(q_index);
              }

          polytope->get_dof_indices(local_dof_indices);
          constraints.distribute_local_to_global(cell_matrix,
                                                 cell_rhs,
                                                 local_dof_indices,
                                                 system_matrix,
                                                 system_rhs);

          // Assemble face terms
          const double penalty = penalty_constant / polytope->diameter();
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
              // The terms are then those of Nitsche's method.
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
                         penalty * fe_iv.jump_in_shape_values(i, q_index) *
                           fe_iv.jump_in_shape_values(j, q_index)) *
                        fe_iv.JxW(q_index);
                }

              if (fe_iv.at_boundary())
                {
                  std::vector<double> boundary_values(
                    fe_iv.n_quadrature_points());
                  analytical_solution.value_list(fe_iv.get_quadrature_points(),
                                                 boundary_values,
                                                 0);
                  for (const unsigned int q_index :
                       fe_iv.quadrature_point_indices())
                    for (const unsigned int i : fe_iv.dof_indices())
                      face_rhs(i) +=
                        (penalty * fe_iv.jump_in_shape_values(i, q_index) -
                         fe_iv.average_of_shape_gradients(i, q_index) *
                           fe_iv.normal_vector(q_index)) *
                        boundary_values[q_index] * fe_iv.JxW(q_index);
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
  stop_assembly = MPI_Wtime();
  pcout << "Assembled in: " << stop_assembly - start_assembly << "[s]."
        << std::endl;
}



template <int dim>
void
DiffusionReactionProblem<dim>::solve()
{
  locally_relevant_solution.reinit(locally_owned_dofs,
                                   locally_relevant_dofs,
                                   comm);

  pcout << "Start solver" << std::endl;
  SolverControl                            control(10000, 1e-12);
  SolverCG<LA::MPI::Vector>                solver(control);
  LA::MPI::PreconditionAMG                 precondition;
  LA::MPI::PreconditionAMG::AdditionalData additional_data;

#ifdef USE_PETSC_LA
  additional_data.symmetric_operator = true;
  additional_data.strong_threshold   = 0.5;
  // The default smoother works on one unknown at a time. For higher degrees, it
  // needs many iterations, because the unknowns of a polytope are strongly
  // coupled. The Schwarz smoother solves for groups of unknowns instead.
  PETScWrappers::set_option_value("-pc_hypre_boomeramg_smooth_type",
                                  "Schwarz-smoothers");
  PETScWrappers::set_option_value("-pc_hypre_boomeramg_smooth_num_levels", "1");
#else
  if (fe_dg.degree > 1)
    additional_data.higher_order_elements = true;
#endif
  precondition.initialize(system_matrix, additional_data);

  LA::MPI::Vector completely_distributed_solution(system_rhs);
  double          start_solver, stop_solver;
  start_solver = MPI_Wtime();
  solver.solve(system_matrix,
               completely_distributed_solution,
               system_rhs,
               precondition);
  stop_solver = MPI_Wtime();

  pcout << "Linear system solved in: " << stop_solver - start_solver << "[s]."
        << std::endl;
  pcout << "Number of outer iterations: " << control.last_step() << std::endl;

  constraints.distribute(completely_distributed_solution);
  locally_relevant_solution = completely_distributed_solution;

  PolyUtils::interpolate_to_fine_grid(*ah,
                                      interpolated_solution,
                                      completely_distributed_solution);

  // Use other method to compute the error
#ifdef FALSE
  Vector<double> cellwise_error(completely_distributed_solution.size());
  VectorTools::integrate_difference(ah->output_dh,
                                    interpolated_solution,
                                    Solution<dim>(),
                                    cellwise_error,
                                    QGauss<dim>(2 * fe_dg.degree + 1),
                                    VectorTools::NormType::L2_norm);
  const double error =
    VectorTools::compute_global_error(tria_pft,
                                      cellwise_error,
                                      VectorTools::NormType::L2_norm);

  VectorTools::integrate_difference(ah->output_dh,
                                    interpolated_solution,
                                    Solution<dim>(),
                                    cellwise_error,
                                    QGauss<dim>(2 * fe_dg.degree + 1),
                                    VectorTools::NormType::H1_seminorm);
  const double semiH1error =
    VectorTools::compute_global_error(tria_pft,
                                      cellwise_error,
                                      VectorTools::NormType::H1_seminorm);
#endif

  std::vector<double> global_errors;
  PolyUtils::compute_global_error(*ah,
                                  completely_distributed_solution,
                                  Solution<dim>(),
                                  quadrature,
                                  {VectorTools::L2_norm,
                                   VectorTools::H1_seminorm},
                                  global_errors);

  pcout << "L2 error (exponential solution): " << global_errors[0] << std::endl;
  pcout << "Semi H1 error (exponential solution): " << global_errors[1]
        << std::endl;
}



template <int dim>
void
DiffusionReactionProblem<dim>::output_results() const
{
  DataOut<dim> data_out;
  data_out.attach_dof_handler(ah->output_dh);

  data_out.add_data_vector(interpolated_solution,
                           "u",
                           DataOut<dim>::type_dof_data);

  Vector<float> subdomain(tria_pft.n_active_cells());

  for (unsigned int i = 0; i < subdomain.size(); ++i)
    subdomain(i) = tria_pft.locally_owned_subdomain();

  data_out.add_data_vector(subdomain, "subdomain");

  Vector<float> agglo_idx(tria_pft.n_active_cells());
  for (const auto &cell : tria_pft.active_cell_iterators())
    {
      if (cell->is_locally_owned())
        agglo_idx[cell->active_cell_index()] = cell->material_id();
    }
  data_out.add_data_vector(agglo_idx,
                           "agglo_idx",
                           DataOut<dim>::type_cell_data);

  data_out.build_patches();
  const std::string filename =
    ("3D_diffusion_reaction." +
     Utilities::int_to_string(tria_pft.locally_owned_subdomain(), 4));

  std::ofstream output((filename + ".vtu").c_str());
  data_out.write_vtu(output);


  {
    std::vector<std::string> filenames;
    for (unsigned int i = 0; i < Utilities::MPI::n_mpi_processes(comm); i++)
      {
        filenames.push_back("3D_diffusion_reaction." +
                            Utilities::int_to_string(i, 4) + ".vtu");
      }
    std::ofstream master_output("3D_diffusion_reaction.pvtu");
    data_out.write_pvtu_record(master_output, filenames);
  }
}



template <int dim>
void
DiffusionReactionProblem<dim>::run()
{
  make_fine_grid(3); // 3 global refinements of unit cube
  setup_agglomerated_problem(n_local_agglomerates);
  assemble_system();
  solve();
  output_results();
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  const MPI_Comm                   comm = MPI_COMM_WORLD;
  static constexpr unsigned int    dim  = 3;


  // number of agglomerates in each local subdomain
  const unsigned int n_local_agglomerates = 10;
  const double       reaction_coefficient = .5;
#ifdef HEX
  for (unsigned int degree : {1, 2})
#else
  for (unsigned int degree : {1, 2, 3}) // degree > 4 not implemented
#endif
    {
      DiffusionReactionProblem<dim> problem(n_local_agglomerates,
                                            degree,
                                            reaction_coefficient,
                                            comm);
      problem.run();
    }
}