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

// If each polytope is a single rectangular cell, its bounding box is the cell
// itself. All the functions of FEPolytopeInterfaceValues must then return the
// same as those of FEInterfaceValues, also if the neighbor is ghosted.
//
// For polytopes of several cells, test the jump of a finite element function
// between two processes. It needs a vector with more ghost entries than those
// of DoFTools::extract_locally_relevant_dofs().

#include <deal.II/base/exceptions.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/tensor.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

using namespace dealii;

// Compile also the functions that this test does not call.
template class dealii::FEPolytopeValues<2>;
template class dealii::FEPolytopeInterfaceValues<2>;



// Both classes have the same functions. Call all of them for the shape function
// i at the quadrature point q, and multiply the tensors with a fixed vector.
template <int dim, typename FEInterfaceValuesClass>
std::vector<double>
evaluate(const FEInterfaceValuesClass &fe_iv,
         const unsigned int            i,
         const unsigned int            q)
{
  Tensor<1, dim> v;
  for (unsigned int d = 0; d < dim; ++d)
    v[d] = 1. + d;

  return {fe_iv.JxW(q),
          v * fe_iv.quadrature_point(q),
          v * fe_iv.normal_vector(q),
          fe_iv.shape_value(true, i, q),
          fe_iv.shape_value(false, i, q),
          fe_iv.jump_in_shape_values(i, q),
          v * fe_iv.jump_in_shape_gradients(i, q),
          v * fe_iv.jump_in_shape_hessians(i, q) * v,
          fe_iv.average_of_shape_values(i, q),
          v * fe_iv.average_of_shape_gradients(i, q),
          v * fe_iv.average_of_shape_hessians(i, q) * v};
}



void
compare(const std::vector<double> &a, const std::vector<double> &b)
{
  AssertDimension(a.size(), b.size());
  for (unsigned int k = 0; k < a.size(); ++k)
    AssertThrow(std::abs(a[k] - b[k]) < 1e-11,
                ExcMessage("The values are different."));
}



template <int dim>
void
test(const Triangulation<dim> &tria, const FiniteElement<dim> &fe)
{
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      ah.define_agglomerate({cell});
  ah.distribute_agglomerated_dofs(fe);

  const QGauss<dim - 1> face_quadrature(fe.degree + 1);
  const UpdateFlags flags = update_values | update_gradients | update_hessians |
                            update_quadrature_points | update_JxW_values |
                            update_normal_vectors;
  FEPolytopeInterfaceValues<dim> fe_iv(ah.get_mapping(),
                                       fe,
                                       face_quadrature,
                                       flags);
  FEInterfaceValues<dim>         expected_fe_iv(ah.get_mapping(),
                                                fe,
                                                face_quadrature,
                                                flags);

  // This index set is only large enough because each polytope is a single cell.
  // See test_jump_of_function() for polytopes of several cells.
  LinearAlgebra::distributed::Vector<double> solution(
    ah.agglo_dh.locally_owned_dofs(),
    DoFTools::extract_locally_relevant_dofs(ah.agglo_dh),
    MPI_COMM_WORLD);
  for (const auto i : solution.locally_owned_elements())
    solution[i] = std::sin(i);
  solution.update_ghost_values();

  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      for (unsigned int f = 0; f < polytope->n_faces(); ++f)
        {
          fe_iv.reinit(polytope, f);
          const auto dof_indices = fe_iv.get_interface_dof_indices();

          // At the boundary, a polytope has only one face, which can consist of
          // several faces of the cell.
          unsigned int q = 0;
          for (const auto &[tria_cell, face_no] : polytope->background_faces(f))
            {
              const auto cell = tria_cell->as_dof_handler_iterator(ah.agglo_dh);
              if (cell->at_boundary(face_no))
                expected_fe_iv.reinit(cell, face_no);
              else
                expected_fe_iv.reinit(cell,
                                      face_no,
                                      numbers::invalid_unsigned_int,
                                      cell->neighbor(face_no),
                                      cell->neighbor_of_neighbor(face_no),
                                      numbers::invalid_unsigned_int);

              const auto expected_dof_indices =
                expected_fe_iv.get_interface_dof_indices();
              AssertThrow(fe_iv.at_boundary() == expected_fe_iv.at_boundary() &&
                            dof_indices.size() == expected_dof_indices.size(),
                          ExcInternalError());

              for (const unsigned int expected_q :
                   expected_fe_iv.quadrature_point_indices())
                {
                  for (const unsigned int expected_i :
                       expected_fe_iv.dof_indices())
                    {
                      // The degrees of freedom can have another order.
                      const unsigned int i =
                        std::find(dof_indices.begin(),
                                  dof_indices.end(),
                                  expected_dof_indices[expected_i]) -
                        dof_indices.begin();
                      // The shape functions of the given polytope come first.
                      // They are zero on the other side.
                      AssertThrow(fe_iv.shape_value(i >= fe.n_dofs_per_cell(),
                                                    i,
                                                    q) == 0.,
                                  ExcInternalError());
                      compare(evaluate<dim>(fe_iv, i, q),
                              evaluate<dim>(expected_fe_iv,
                                            expected_i,
                                            expected_q));
                    }

                  // Each side has its own points, weights and normal vectors.
                  for (unsigned int side = 0;
                       side < (fe_iv.at_boundary() ? 1 : 2);
                       ++side)
                    {
                      const auto &fe_face = fe_iv.get_fe_face_values(side);
                      const auto &expected_fe_face =
                        expected_fe_iv.get_fe_face_values(side);
                      compare({fe_face.JxW(q),
                               fe_face.quadrature_point(q).distance(
                                 expected_fe_face.quadrature_point(expected_q)),
                               (fe_face.normal_vector(q) -
                                expected_fe_face.normal_vector(expected_q))
                                 .norm()},
                              {expected_fe_face.JxW(expected_q), 0., 0.});
                    }
                  ++q;
                }
            }
          AssertThrow(q == fe_iv.n_quadrature_points(), ExcInternalError());

          // Subtract the definition of the jumps and averages of a finite
          // element function. Nothing must remain, whatever the vectors
          // contained before.
          std::vector<double>         jumps(q, 1.), averages(q, 1.);
          std::vector<Tensor<1, dim>> grad_jumps(q, fe_iv.normal_vector(0));
          std::vector<Tensor<1, dim>> grad_averages(q, fe_iv.normal_vector(0));
          fe_iv.get_jump_in_function_values(solution, jumps);
          fe_iv.get_average_of_function_values(solution, averages);
          fe_iv.get_jump_in_function_gradients(solution, grad_jumps);
          fe_iv.get_average_of_function_gradients(solution, grad_averages);
          for (const unsigned int k : fe_iv.quadrature_point_indices())
            {
              for (const unsigned int i : fe_iv.dof_indices())
                {
                  const double u = solution[dof_indices[i]];
                  jumps[k] -= u * fe_iv.jump_in_shape_values(i, k);
                  averages[k] -= u * fe_iv.average_of_shape_values(i, k);
                  grad_jumps[k] -= u * fe_iv.jump_in_shape_gradients(i, k);
                  grad_averages[k] -=
                    u * fe_iv.average_of_shape_gradients(i, k);
                }
              compare({jumps[k],
                       averages[k],
                       grad_jumps[k].norm(),
                       grad_averages[k].norm()},
                      {0., 0., 0., 0.});
            }
        }

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    std::cout << fe.get_name() << ": Ok" << std::endl;
}



// The jump of a finite element function needs the degrees of freedom of the
// neighbor. If the neighbor is ghosted, the vector must have them as ghost
// entries. DoFTools::extract_locally_relevant_dofs() does not always return
// them: besides the locally owned ones, it only returns those of the ghost
// cells. But all the degrees of freedom of a polytope belong to one of its
// cells, the master cell, and this is not a ghost cell if it does not touch a
// cell of this process. Therefore, add the degrees of freedom of the neighbors
// to the index set.
//
// Otherwise, the program stops in debug mode. In release mode, it crashes, or
// the jumps are wrong without a message: a Trilinos vector returns zero for a
// missing entry.
template <int dim>
void
test_jump_of_function(const Triangulation<dim> &tria)
{
  // All the cells of a process form one polytope. The first one is the master
  // cell.
  std::vector<typename Triangulation<dim>::active_cell_iterator> cells;
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      cells.push_back(cell);
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  ah.define_agglomerate(cells);
  const FE_DGQ<dim> fe(1);
  ah.distribute_agglomerated_dofs(fe);

  const IndexSet locally_relevant_dofs =
    DoFTools::extract_locally_relevant_dofs(ah.agglo_dh);

  // The remedy: add the degrees of freedom of the neighbors.
  IndexSet                             interface_dofs = locally_relevant_dofs;
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      for (unsigned int f = 0; f < polytope->n_faces(); ++f)
        if (!polytope->at_boundary(f))
          {
            polytope->neighbor(f)->get_dof_indices(dof_indices);
            interface_dofs.add_indices(dof_indices.begin(), dof_indices.end());
          }

  // Check that this mesh shows the problem: without the loop above, at least
  // one process would not have all the degrees of freedom that it needs.
  AssertThrow(Utilities::MPI::logical_or(interface_dofs !=
                                           locally_relevant_dofs,
                                         MPI_COMM_WORLD) ||
                Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) == 1,
              ExcInternalError());

  // On each polytope, the function is the rank of its process plus one, so its
  // jumps are the differences of two ranks. It is never zero. Otherwise, a
  // missing entry that is read as zero could give the right jump.
  const unsigned int rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  LinearAlgebra::distributed::Vector<double> solution(
    ah.agglo_dh.locally_owned_dofs(), interface_dofs, MPI_COMM_WORLD);
  for (const auto i : solution.locally_owned_elements())
    solution[i] = rank + 1;
  solution.update_ghost_values();

  FEPolytopeInterfaceValues<dim> fe_iv(ah.get_mapping(),
                                       fe,
                                       QGauss<dim - 1>(fe.degree + 1),
                                       update_values);
  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      for (unsigned int f = 0; f < polytope->n_faces(); ++f)
        if (!polytope->at_boundary(f))
          {
            fe_iv.reinit(polytope, f);
            std::vector<double> jumps(fe_iv.n_quadrature_points());
            fe_iv.get_jump_in_function_values(solution, jumps);
            const double neighbor_rank = polytope->neighbor(f)->subdomain_id();
            std::vector<double> expected_jumps(jumps.size(),
                                               rank - neighbor_rank);
            compare(jumps, expected_jumps);
          }

  if (rank == 0)
    std::cout << fe.get_name() << ", jump of a function: Ok" << std::endl;
}



template <int dim>
void
test()
{
  // Use cells with different side lengths.
  std::vector<unsigned int> repetitions(dim);
  Point<dim>                corner;
  for (unsigned int d = 0; d < dim; ++d)
    {
      repetitions[d] = 4 - d;
      corner[d]      = 1. + d;
    }
  parallel::distributed::Triangulation<dim> tria(MPI_COMM_WORLD);
  GridGenerator::subdivided_hyper_rectangle(tria,
                                            repetitions,
                                            Point<dim>(),
                                            corner);

  for (unsigned int degree = 1; degree <= 2; ++degree)
    {
      test(tria, FE_DGQ<dim>(degree));
      test(tria, FE_DGP<dim>(degree));
    }

  // In the refined mesh, the first cell is a master cell in a corner of the
  // domain. It only touches its siblings, which p4est keeps on the same
  // process. So it is not a ghost cell of any other process.
  tria.refine_global();
  test_jump_of_function(tria);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  test<2>();
  test<3>();
}
