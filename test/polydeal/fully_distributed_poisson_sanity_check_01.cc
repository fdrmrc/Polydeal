/* ---------------------------------------------------------------------
 *
 * Copyright (C) 2022 by the deal.II authors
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


// Similar to distributed_poisson_sanity_check_01.cc, but with a fully
// distributed triangulation.



#include <deal.II/base/mpi.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/tria.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools_interpolate.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>
#include <poly_utils.h>


using namespace dealii;

template <int dim, int spacedim>
LinearAlgebra::distributed::Vector<double>
partition_distributed_triangulation(const Triangulation<dim, spacedim> &tria_in,
                                    const unsigned int n_partitions)
{
  const auto tria =
    dynamic_cast<const parallel::TriangulationBase<dim, spacedim> *>(&tria_in);

  Assert(tria, ExcNotImplemented());

  LinearAlgebra::distributed::Vector<double> partition(
    tria->global_active_cell_index_partitioner().lock());

  for (const auto &cell :
       tria_in.active_cell_iterators() | IteratorFilters::LocallyOwnedCell())
    partition[cell->global_active_cell_index()] =
      std::floor(cell->center()[0] * n_partitions);

  partition.update_ghost_values();

  return partition;
}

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
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = 8. * numbers::PI * numbers::PI *
                std::sin(2. * numbers::PI * points[i][0]) *
                std::sin(2. * numbers::PI * points[i][1]);
}


int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  const MPI_Comm                  &comm = MPI_COMM_WORLD;
  unsigned int my_rank = Utilities::MPI::this_mpi_process(comm);

  static constexpr int dim     = 2;
  const unsigned       n_ranks = Utilities::MPI::n_mpi_processes(comm);
  Assert(n_ranks == 3,
         ExcMessage("This test is meant to be run with 3 ranks only."));
  if (Utilities::MPI::this_mpi_process(comm) == 0)
    std::cout << "Running with " << n_ranks << " MPI ranks." << std::endl;

  AffineConstraints<double> constraints;
  constraints.close();

  TrilinosWrappers::SparseMatrix system_matrix;

  // First, create a parallel distributed triangulation.
  parallel::distributed::Triangulation<dim> tria(comm);

  GridGenerator::hyper_cube(tria);
  tria.refine_global(4);

  // create a new partition strategy
  const auto partition_new = partition_distributed_triangulation(tria, n_ranks);

  // repartition triangulation so that it has strided partitioning
  const auto construction_data =
    TriangulationDescription::Utilities::create_description_from_triangulation(
      tria, partition_new, TriangulationDescription::Settings::default_setting);

  //   actually build the fully distributed tria
  parallel::fullydistributed::Triangulation<dim> tria_pft(comm);
  tria_pft.create_triangulation(construction_data);

  if (Utilities::MPI::this_mpi_process(comm) == 0)
    std::cout << "Number of cells: " << tria_pft.n_global_active_cells()
              << std::endl;

  const unsigned int n_local_agglomerates =
    10; // number of agglomerates in each local subdomain

  // Setup the agglomeration handler.
  GridTools::Cache<dim>     cached_tria(tria_pft);
  AgglomerationHandler<dim> ah(cached_tria);

  // Call the METIS partitioner to agglomerate within each processor.
  PolyUtils::partition_locally_owned_regions(ah,
                                             n_local_agglomerates,
                                             tria_pft,
                                             SparsityTools::Partitioner::metis);


  FE_DGQ<2> fe_dg(1);

  const unsigned int quadrature_degree      = 2 * fe_dg.get_degree() + 1;
  const unsigned int face_quadrature_degree = 2 * fe_dg.get_degree() + 1;
  ah.distribute_agglomerated_dofs(
    fe_dg); // setup_ghost_polytopes has been called here

  FEPolytopeValues<2>          fe_values(ah.get_mapping(),
                                         fe_dg,
                                         QGauss<2>(quadrature_degree),
                                         update_gradients | update_JxW_values);
  FEPolytopeInterfaceValues<2> fe_iv(ah.get_mapping(),
                                     fe_dg,
                                     QGauss<1>(face_quadrature_degree),
                                     update_values | update_gradients |
                                       update_normal_vectors |
                                       update_JxW_values);

  TrilinosWrappers::SparsityPattern dsp;
  ah.create_agglomeration_sparsity_pattern(dsp);

  system_matrix.reinit(dsp);

  std::ofstream out("sparsity_agglomeration_from_rank_" +
                    std::to_string(Utilities::MPI::this_mpi_process(comm)) +
                    ".svg");

  const unsigned int dofs_per_cell = fe_dg.n_dofs_per_cell();

  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  FullMatrix<double> face_matrix;

  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  for (const auto &polytope : ah.polytope_iterators())
    {
      if (polytope->is_locally_owned())
        {
          cell_matrix = 0.;
          fe_values.reinit(polytope);

          for (const unsigned int q_index :
               fe_values.quadrature_point_indices())
            for (const unsigned int i : fe_values.dof_indices())
              for (const unsigned int j : fe_values.dof_indices())
                cell_matrix(i, j) += fe_values.shape_grad(i, q_index) *
                                     fe_values.shape_grad(j, q_index) *
                                     fe_values.JxW(q_index);

          // distribute volumetric DoFs
          polytope->get_dof_indices(local_dof_indices);
          constraints.distribute_local_to_global(cell_matrix,
                                                 local_dof_indices,
                                                 system_matrix);

          // Face terms
          const double dummy_hf      = 1.;
          const double dummy_penalty = 1.;
          for (unsigned int f = 0; f < polytope->n_faces(); ++f)
            {
              // Do nothing at the boundary. Visit each interface only once,
              // also if the neighbor belongs to another process.
              if (polytope->at_boundary(f) ||
                  polytope->neighbor(f)->id() < polytope->id())
                continue;

              fe_iv.reinit(polytope, f);
              const unsigned int n_face_dofs = fe_iv.n_current_interface_dofs();
              face_matrix.reinit(n_face_dofs, n_face_dofs);

              for (const unsigned int q_index :
                   fe_iv.quadrature_point_indices())
                {
                  const Tensor<1, 2> &normal = fe_iv.normal_vector(q_index);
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

              constraints.distribute_local_to_global(
                face_matrix, fe_iv.get_interface_dof_indices(), system_matrix);
            } // every face
        } // locally owned
    }

  system_matrix.compress(VectorOperation::add);



  // Once matrix is assembled, perform the sanity checks
  {
    TrilinosWrappers::MPI::Vector interpx(
      system_matrix.locally_owned_domain_indices()); // f(x,y)=x
    TrilinosWrappers::MPI::Vector interpxplusy(
      system_matrix.locally_owned_domain_indices()); // f(x,y)=x+y
    LinearFunction<2> xfunction{{1, 0}};
    LinearFunction<2> xplusyfunction{{1, 1}};

    VectorTools::interpolate(ah.get_agglomeration_mapping(),
                             ah.get_dof_handler(),
                             xfunction,
                             interpx);

    VectorTools::interpolate(ah.get_agglomeration_mapping(),
                             ah.get_dof_handler(),
                             xplusyfunction,
                             interpxplusy);


    const double valuex = system_matrix.matrix_scalar_product(interpx, interpx);
    if (my_rank == 0)
      std::cout << "Test with f(x,y)=x: " << valuex << std::endl;

    const double valuexpy =
      system_matrix.matrix_scalar_product(interpxplusy, interpxplusy);
    if (my_rank == 0)
      std::cout << "Test with f(x,y)=x+y: " << valuexpy << std::endl;
  }
}
