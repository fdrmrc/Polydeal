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


// Similar to poisson_sanity_check_01.cc, but in the distributed setting.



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
#include <deal.II/numerics/vector_tools_interpolate.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>
#include <poly_utils.h>


using namespace dealii;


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
  const unsigned n_ranks                = Utilities::MPI::n_mpi_processes(comm);
  Assert(n_ranks == 3,
         ExcMessage("This test is meant to be run with 3 ranks only."));
  if (Utilities::MPI::this_mpi_process(comm) == 0)
    std::cout << "Running with " << n_ranks << " MPI ranks." << std::endl;

  parallel::distributed::Triangulation<2> tria(comm);

  GridGenerator::hyper_cube(tria);
  tria.refine_global(3);

  AffineConstraints<double> constraints;
  constraints.close();

  TrilinosWrappers::SparseMatrix system_matrix;

  GridTools::Cache<2>     cached_tria(tria);
  AgglomerationHandler<2> ah(cached_tria);

  /*
  {
    DataOut<2> data_out;
    data_out.attach_dof_handler(ah.agglo_dh);

    Vector<float> subdomain(tria.n_active_cells());
    for (unsigned int i = 0; i < subdomain.size(); ++i)
      {
        subdomain(i) = tria.locally_owned_subdomain();
      }

    Vector<float> local_cell_index(tria.n_active_cells());
    unsigned int  i = 0;
    for (const auto &cell : tria.active_cell_iterators())
      {
        local_cell_index(i) = cell->active_cell_index();
        ++i;
      }

    data_out.add_data_vector(subdomain, "subdomain");
    data_out.add_data_vector(local_cell_index, "cell_index");

    data_out.build_patches();

    data_out.write_vtu_in_parallel("MPI_sandbox_2.vtu", comm);
  }
  */

  unsigned int my_rank = Utilities::MPI::this_mpi_process(comm);

  const auto &get_all_locally_owned_indices = [&tria]() {
    std::vector<types::global_cell_index> local_indices;
    for (const auto &cell : tria.active_cell_iterators())
      {
        if (cell->is_locally_owned())
          local_indices.push_back(cell->active_cell_index());
      }
    return local_indices;
  };


  if (my_rank == 0)
    {
      std::vector<types::global_cell_index> idxs_to_be_agglomerated0 = {5,
                                                                        6,
                                                                        7,
                                                                        8};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated0;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated0,
                                                 cells_to_be_agglomerated0);
      ah.define_agglomerate(cells_to_be_agglomerated0);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated1 = {9,
                                                                        10,
                                                                        11,
                                                                        12};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated1;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated1,
                                                 cells_to_be_agglomerated1);
      ah.define_agglomerate(cells_to_be_agglomerated1);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated2 = {21,
                                                                        22,
                                                                        23,
                                                                        24};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated2;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated2,
                                                 cells_to_be_agglomerated2);
      ah.define_agglomerate(cells_to_be_agglomerated2);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated3 = {13,
                                                                        14,
                                                                        15,
                                                                        16};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated3;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated3,
                                                 cells_to_be_agglomerated3);
      ah.define_agglomerate(cells_to_be_agglomerated3);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated4 = {17,
                                                                        18,
                                                                        19,
                                                                        20};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated4;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated4,
                                                 cells_to_be_agglomerated4);
      ah.define_agglomerate(cells_to_be_agglomerated4);
    }
  else if (my_rank == 1)
    {
      std::vector<types::global_cell_index> idxs_to_be_agglomerated0 = {18,
                                                                        19,
                                                                        20,
                                                                        21};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated0;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated0,
                                                 cells_to_be_agglomerated0);
      ah.define_agglomerate(cells_to_be_agglomerated0);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated1 = {22,
                                                                        23,
                                                                        24,
                                                                        25};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated1;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated1,
                                                 cells_to_be_agglomerated1);
      ah.define_agglomerate(cells_to_be_agglomerated1);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated2 = {26,
                                                                        27,
                                                                        28,
                                                                        29};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated2;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated2,
                                                 cells_to_be_agglomerated2);
      ah.define_agglomerate(cells_to_be_agglomerated2);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated3 = {30,
                                                                        31,
                                                                        32,
                                                                        33};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated3;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated3,
                                                 cells_to_be_agglomerated3);
      ah.define_agglomerate(cells_to_be_agglomerated3);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated4 = {34,
                                                                        35,
                                                                        36,
                                                                        37};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated4;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated4,
                                                 cells_to_be_agglomerated4);
      ah.define_agglomerate(cells_to_be_agglomerated4);

      std::vector<types::global_cell_index> idxs_to_be_agglomerated5 = {38,
                                                                        39,
                                                                        40,
                                                                        41};
      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated5;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated5,
                                                 cells_to_be_agglomerated5);
      ah.define_agglomerate(cells_to_be_agglomerated5);
    }
  else
    {
      const auto &idxs_to_be_agglomerated = get_all_locally_owned_indices();

      std::vector<typename Triangulation<2>::active_cell_iterator>
        cells_to_be_agglomerated;
      PolyUtils::collect_cells_for_agglomeration(tria,
                                                 idxs_to_be_agglomerated,
                                                 cells_to_be_agglomerated);
      ah.define_agglomerate(cells_to_be_agglomerated);
    }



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
