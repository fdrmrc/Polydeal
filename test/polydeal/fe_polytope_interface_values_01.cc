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

#include <deal.II/base/exceptions.h>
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
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  test<2>();
  test<3>();
}
