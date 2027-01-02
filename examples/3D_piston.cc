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
// where Omega an external 3D grid which described a piston.
//

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/tria.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools_integrate_difference.templates.h>
#include <deal.II/numerics/vector_tools_interpolate.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>
#include <linear_algebra.h>
#include <poly_utils.h>

using namespace dealii;

static constexpr double factor = 0.1;

enum class PartitionerType
{
  metis,
  rtree
};

/**
 * POD type which stores relevant information about the agglomeration procedure.
 * In case of METIS, @p agglomeration_parameter is supposed to be the number of
 * agglomerates (eventually local to each process).
 * When employing the r-tree strategy, @p agglomeration_parameter is supposed
 * to be the level of the hierarchy to be extracted.
 */
struct AgglomerationData
{
  PartitionerType partitioning_strategy;
  unsigned int    agglomeration_parameter;
};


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
      values[i] = values[i] = (3. * factor * factor) * numbers::PI *
                              numbers::PI * std::sin(factor * numbers::PI * x) *
                              std::sin(factor * numbers::PI * y) *
                              std::sin(factor * numbers::PI * z);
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
  return std::sin(factor * numbers::PI * p[0]) *
         std::sin(factor * numbers::PI * p[1]) *
         std::sin(factor * numbers::PI * p[2]);
}

template <int dim>
Tensor<1, dim>
Solution<dim>::gradient(const Point<dim> &p, const unsigned int) const
{
  Tensor<1, dim> grad;
  grad[0] = factor * numbers::PI * std::cos(factor * numbers::PI * p[0]) *
            std::sin(factor * numbers::PI * p[1]) *
            std::sin(factor * numbers::PI * p[2]);
  grad[1] = factor * numbers::PI * std::sin(factor * numbers::PI * p[0]) *
            std::cos(factor * numbers::PI * p[1]) *
            std::sin(factor * numbers::PI * p[2]);
  grad[2] = factor * numbers::PI * std::sin(factor * numbers::PI * p[0]) *
            std::sin(factor * numbers::PI * p[1]) *
            std::cos(factor * numbers::PI * p[2]);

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
  DiffusionReactionProblem(const AgglomerationData &agglomeration_data,
                           const unsigned int       degree,
                           const double             reaction_coefficient,
                           const MPI_Comm           comm);
  void
  run();

private:
  void
  make_fine_grid();
  void
  setup_agglomerated_problem();
  void
  assemble_system();
  void
  solve();
  void
  output_results() const;

  const MPI_Comm                                 comm;
  const unsigned int                             n_ranks;
  FE_DGQ<dim>                                    fe_dg;
  AgglomerationData                              agglomeration_data;
  const double                                   reaction_coefficient;
  parallel::fullydistributed::Triangulation<dim> tria_pft;
  ConditionalOStream                             pcout;
  double                                         penalty_constant;
  PartitionerType                                partitioner_type;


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
  const AgglomerationData &agglomeration_data,
  const unsigned int       degree,
  const double             reaction_coefficient,
  const MPI_Comm           communicator)
  : comm(communicator)
  , n_ranks(Utilities::MPI::n_mpi_processes(comm))
  , fe_dg(degree)
  , agglomeration_data(agglomeration_data)
  , reaction_coefficient(reaction_coefficient)
  , tria_pft(comm)
  , pcout(std::cout, (Utilities::MPI::this_mpi_process(comm) == 0))
{
  penalty_constant = 10. * degree * degree;
  pcout << "Running with " << n_ranks << " MPI ranks." << std::endl;
  partitioner_type = PartitionerType::rtree;
}



template <int dim>
void
DiffusionReactionProblem<dim>::make_fine_grid()
{
  Triangulation<dim> tria;

  GridIn<dim> grid_in;
  grid_in.attach_triangulation(tria);
  std::ifstream gmsh_file(std::string(MESH_DIR) +
                          "/piston_3.inp"); // piston mesh
  grid_in.read_abaqus(gmsh_file);
  // tria.refine_global(1);


  // Partition serial triangulation:
  GridTools::partition_triangulation(n_ranks, tria);

  // Create building blocks:
  const TriangulationDescription::Description<dim, dim> description =
    TriangulationDescription::Utilities::create_description_from_triangulation(
      tria, comm);

  tria_pft.create_triangulation(description);
  pcout << "Total number of fine cells: " << tria_pft.n_global_active_cells()
        << std::endl;
}



template <int dim>
void
DiffusionReactionProblem<dim>::setup_agglomerated_problem()
{
  GridTools::Cache<dim> cached_tria(tria_pft);

  ah = std::make_unique<AgglomerationHandler<dim>>(cached_tria);

  double start, stop;
  start = MPI_Wtime();
  if (agglomeration_data.partitioning_strategy == PartitionerType::metis)
    {
      // Call the METIS partitioner to agglomerate within each processor.
      PolyUtils::partition_locally_owned_regions(
        *ah,
        agglomeration_data.agglomeration_parameter,
        tria_pft,
        SparsityTools::Partitioner::metis);
    }
  else if (agglomeration_data.partitioning_strategy == PartitionerType::rtree)
    {
      // Partition with Rtree
      MappingQ1<dim> mapping; // use standard mapping

      namespace bgi = boost::geometry::index;
      static constexpr unsigned int max_elem_per_node =
        PolyUtils::constexpr_pow(2, dim); // 2^dim
      std::vector<std::pair<BoundingBox<dim>,
                            typename Triangulation<dim>::active_cell_iterator>>
                   boxes(tria_pft.n_locally_owned_active_cells());
      unsigned int i = 0;
      for (const auto &cell : tria_pft.active_cell_iterators())
        if (cell->is_locally_owned())
          boxes[i++] = std::make_pair(mapping.get_bounding_box(cell), cell);

      const auto tree = pack_rtree<bgi::rstar<max_elem_per_node>>(boxes);
      pcout << "Total number of available levels: " << n_levels(tree)
            << std::endl;

      Assert(n_levels(tree) >= 2,
             ExcMessage("At least two levels are needed."));

      const auto &csr_and_agglomerates = PolyUtils::extract_children_of_level(
        tree, agglomeration_data.agglomeration_parameter);
      const auto &agglomerates = csr_and_agglomerates.second; // vec<vec<>>

      unsigned int agglo_index = 0;
      for (const auto &agglo : agglomerates)
        {
          ah->define_agglomerate(agglo);
          ++agglo_index;
        }

#ifdef AGGLO_DEBUG
      std::cout << "N agglomerates in process "
                << Utilities::MPI::this_mpi_process(comm) << ": " << agglo_index
                << std::endl;
#endif
    }
  else
    {
      Assert(false, ExcNotImplemented());
    }

  // Irrespective of the partitioner strategy, define agglomerates based on the
  // material_id(s) attached to each cell.
  stop = MPI_Wtime();
  pcout << "Total number of agglomerates: "
        << Utilities::MPI::sum(ah->n_agglomerates(), comm) << std::endl;
  pcout << "Agglomeration performed in " << stop - start << "[s]" << std::endl;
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


  const QGauss<dim>              quadrature(fe_dg.degree + 1);
  const QGauss<dim - 1>          face_quadrature(fe_dg.degree + 1);
  FEPolytopeValues<dim>          fe_values(ah->get_mapping(),
                                           fe_dg,
                                           quadrature,
                                           update_values | update_gradients |
                                             update_quadrature_points |
                                             update_JxW_values);
  FEPolytopeInterfaceValues<dim> fe_iv(ah->get_mapping(),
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
          FullMatrix<double>  partial_matrix(dofs_per_cell, n_qpoints * dim);
          std::vector<double> rhs(n_qpoints);
          rhs_function->value_list(q_points, rhs);

          for (const unsigned int q_index :
               fe_values.quadrature_point_indices())
            {
              const double sqrtjxw = std::sqrt(fe_values.JxW(q_index));
              for (const unsigned int i : fe_values.dof_indices())
                {
                  const auto &grad = fe_values.shape_grad(i, q_index);
                  for (unsigned int d = 0; d < dim; ++d)
                    {
                      partial_matrix(i, q_index * dim + d) = sqrtjxw * grad[d];
                    }
                  cell_rhs(i) += fe_values.shape_value(i, q_index) *
                                 rhs[q_index] * fe_values.JxW(q_index);
                }
            }
          partial_matrix.mTmult(cell_matrix, partial_matrix);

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

  SolverControl             control(system_rhs.size(), 1e-13, false, false);
  SolverCG<LA::MPI::Vector> solver(control);
#ifdef USE_PETSC_LA
  // One ILU per process, as with Trilinos. The ILU of PETSc is serial only.
  PETScWrappers::PreconditionBlockJacobi precondition;
#else
  TrilinosWrappers::PreconditionILU precondition;
#endif
  precondition.initialize(system_matrix);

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

  pcout << "L2 error: " << error << std::endl;
  pcout << "Semi H1 error: " << semiH1error << std::endl;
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
    ("3D_piston_testcase." +
     Utilities::int_to_string(tria_pft.locally_owned_subdomain(), 4));

  std::ofstream output((filename + ".vtu").c_str());
  data_out.write_vtu(output);

  {
    std::vector<std::string> filenames;
    for (unsigned int i = 0; i < Utilities::MPI::n_mpi_processes(comm); i++)
      {
        filenames.push_back("3D_piston_testcase." +
                            Utilities::int_to_string(i, 4) + ".vtu");
      }
    std::ofstream master_output("3D_piston_testcase.pvtu");
    data_out.write_pvtu_record(master_output, filenames);
  }
}



template <int dim>
void
DiffusionReactionProblem<dim>::run()
{
  make_fine_grid();
  setup_agglomerated_problem();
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


  // Setup agglomeration data for rtree and METIS
  AgglomerationData rtree_data;
  rtree_data.partitioning_strategy   = PartitionerType::rtree;
  rtree_data.agglomeration_parameter = 2; // extraction level

  AgglomerationData metis_data;
  metis_data.partitioning_strategy = PartitionerType::metis;
  metis_data.agglomeration_parameter =
    static_cast<unsigned int>(722. / Utilities::MPI::n_mpi_processes(
                                       comm)); // number of local agglomerates

  const unsigned int reaction_coefficient = 0.;
  for (const AgglomerationData &agglomeration_strategy :
       {rtree_data, metis_data})
    for (unsigned int degree : {1, 2, 3, 4, 5, 6})
      {
        DiffusionReactionProblem<dim> problem(agglomeration_strategy,
                                              degree,
                                              reaction_coefficient,
                                              comm);
        problem.run();
      }
}