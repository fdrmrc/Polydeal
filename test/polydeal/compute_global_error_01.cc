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

// PolyUtils::compute_global_error() must return the errors in the order of the
// given norms, also if only one of them is asked for.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_dgq.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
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
    return p[0];
  }

  Tensor<1, dim>
  gradient(const Point<dim> &, const unsigned int = 0) const override
  {
    Tensor<1, dim> gradient;
    gradient[0] = 1.;
    return gradient;
  }
};



template <int dim>
void
test()
{
  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria);
  tria.refine_global(2);

  // Make two polytopes out of the children of each cell: the first child, and
  // all the others.
  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  for (const auto &cell : tria.cell_iterators_on_level(1))
    {
      std::vector<typename Triangulation<dim>::active_cell_iterator> cells;
      for (unsigned int c = 1; c < cell->n_children(); ++c)
        cells.push_back(cell->child(c));
      ah.define_agglomerate({cell->child(0)});
      ah.define_agglomerate(cells);
    }
  ah.distribute_agglomerated_dofs(FE_DGQ<dim>(1));
  const QGauss<dim> quadrature(2);
  ah.initialize_fe_values(quadrature,
                          update_values | update_gradients |
                            update_quadrature_points | update_JxW_values);

  // The errors of the discrete solution zero are the norms of the exact one:
  // 1/sqrt(3) in L2, and 1 for the gradient.
  const Vector<double>     solution(ah.n_dofs());
  const ExactSolution<dim> exact_solution;
  const auto               L2 = VectorTools::L2_norm;
  const auto               H1 = VectorTools::H1_seminorm;
  for (const std::vector<VectorTools::NormType> &norms :
       {std::vector<VectorTools::NormType>{L2, H1}, {H1, L2}, {L2}, {H1}})
    {
      std::vector<double> errors;
      PolyUtils::compute_global_error(
        ah, solution, exact_solution, norms, errors);
      AssertDimension(errors.size(), norms.size());
      for (unsigned int n = 0; n < norms.size(); ++n)
        AssertThrow(std::abs(errors[n] - (norms[n] == L2 ? std::sqrt(1. / 3.) :
                                                           1.)) < 1e-12,
                    ExcMessage("The error is wrong."));
    }
  std::cout << dim << "D: Ok" << std::endl;
}



int
main()
{
  test<2>();
  test<3>();
}
