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

// Check that FEPolytopeValues::reinit(box, points, weights, normals) reuses its
// memory: after the call with the largest number of points, it must not
// allocate any more.

#include <deal.II/base/config.h>

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_simplex_p.h>

#include <fe_polytope_values.h>

#include <cstdlib>
#include <iostream>
#include <vector>

using namespace dealii;

// deal.II can have other threads that allocate memory at the same time.
thread_local unsigned int n_allocations = 0;

void *
operator new(const std::size_t size)
{
  ++n_allocations;
  return std::malloc(size);
}

void
operator delete(void *memory) noexcept
{
  std::free(memory);
}

void
operator delete(void *memory, std::size_t) noexcept
{
  std::free(memory);
}



template <int dim>
void
test(const FiniteElement<dim> &fe)
{
  FEPolytopeValues<dim> fe_values(fe,
                                  update_values | update_gradients |
                                    update_hessians | update_quadrature_points |
                                    update_JxW_values | update_normal_vectors);

  // Returns how often operator new was called.
  const auto reinit = [&](const unsigned int n_points_1d) {
    const QGauss<dim>                 quadrature(n_points_1d);
    const std::vector<Tensor<1, dim>> normals(quadrature.size());

    const unsigned int n_previous_allocations = n_allocations;
    fe_values.reinit(create_unit_bounding_box<dim>(),
                     quadrature.get_points(),
                     quadrature.get_weights(),
                     normals);
    return n_allocations - n_previous_allocations;
  };

  AssertThrow(reinit(4) > 0, ExcInternalError());
  for (const unsigned int n_points_1d : {2, 0, 3, 4})
    AssertThrow(reinit(n_points_1d) == 0, ExcInternalError());
}



template <int dim>
void
test()
{
  test(FE_DGQ<dim>(2));
  test(FE_SimplexDGP<dim>(2));
#if DEAL_II_VERSION_GTE(9, 8, 0)
  // In older versions, the polynomials of this element allocate memory.
  test(FE_DGP<dim>(2));
#endif
  std::cout << dim << "D: Ok" << std::endl;
}



int
main()
{
  test<2>();
  test<3>();
}
