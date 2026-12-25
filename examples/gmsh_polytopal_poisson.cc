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

// Solve the Poisson problem with the symmetric interior penalty method and
// polynomials of degree 1 on the polygonal meshes of the unit square that
// scripts/generate_gmsh_polytopal_meshes.py generates with Gmsh 5. Each Voronoi
// mesh is compared with a mesh that has about the same number of polygons, but
// where METIS has built them out of triangles.
//
// Usage: gmsh_polytopal_poisson <folder with the meshes>

#include <deal.II/base/convergence_table.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>

#include <agglomeration_handler.h>
#include <gmsh_polytopal_io.h>
#include <poly_utils.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace dealii;

constexpr unsigned int fe_degree = 1;



/**
 * The exact solution, sin(pi x) sin(pi y) in 2D.
 */
template <int dim>
class Solution : public Function<dim>
{
public:
  virtual double
  value(const Point<dim> &p, const unsigned int = 0) const override
  {
    double product = 1.;
    for (unsigned int d = 0; d < dim; ++d)
      product *= std::sin(numbers::PI * p[d]);
    return product;
  }

  virtual Tensor<1, dim>
  gradient(const Point<dim> &p, const unsigned int = 0) const override
  {
    Tensor<1, dim> gradient;
    for (unsigned int d = 0; d < dim; ++d)
      {
        gradient[d] = numbers::PI * std::cos(numbers::PI * p[d]);
        for (unsigned int e = 0; e < dim; ++e)
          if (e != d)
            gradient[d] *= std::sin(numbers::PI * p[e]);
      }
    return gradient;
  }

  virtual double
  laplacian(const Point<dim> &p, const unsigned int = 0) const override
  {
    return -dim * numbers::PI * numbers::PI * value(p);
  }
};



struct Results
{
  std::string  mesh;
  unsigned int n_polytopes;
  unsigned int n_cells;
  double       h; // largest diagonal of the bounding box of a polytope
  double       L2_error;
  double       H1_error; // broken H1 seminorm
};



/**
 * Solve the problem on the polytopes of @p ah. Write the solution to the file
 * @p name.vtu, together with the index of the polytope each background cell
 * belongs to.
 */
template <int dim>
Results
solve(AgglomerationHandler<dim> &ah, const std::string &name)
{
  const Solution<dim>      exact_solution;
  const FE_SimplexDGP<dim> fe(fe_degree);

  ah.initialize_fe_values(QGaussSimplex<dim>(fe_degree + 2),
                          update_values | update_gradients | update_JxW_values |
                            update_quadrature_points,
                          QGaussSimplex<dim - 1>(fe_degree + 2));
  ah.distribute_agglomerated_dofs(fe);

  TrilinosWrappers::SparseMatrix system_matrix;
  PolyUtils::assemble_dg_matrix(system_matrix, fe, ah);

  // Right hand side with Nitsche's terms for the Dirichlet boundary condition.
  // The penalty must be the one that assemble_dg_matrix() uses.
  const double   penalty_constant = 10. * (fe_degree + dim) * (fe_degree + 1);
  Vector<double> system_rhs(ah.n_dofs());
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  Results results = {name, ah.n_agglomerates(), 0, 0., 0., 0.};
  for (const auto &polytope : ah.polytope_iterators())
    {
      polytope->get_dof_indices(dof_indices);

      const auto &fe_values = ah.reinit(polytope);
      for (const unsigned int q : fe_values.quadrature_point_indices())
        {
          const double f =
            -exact_solution.laplacian(fe_values.quadrature_point(q));
          for (const unsigned int i : fe_values.dof_indices())
            system_rhs(dof_indices[i]) +=
              f * fe_values.shape_value(i, q) * fe_values.JxW(q);
        }

      for (unsigned int face = 0; face < polytope->n_faces(); ++face)
        if (polytope->at_boundary(face))
          {
            const auto &fe_face_values = ah.reinit(polytope, face);
            for (const unsigned int q :
                 fe_face_values.quadrature_point_indices())
              {
                const double g =
                  exact_solution.value(fe_face_values.quadrature_point(q));
                for (const unsigned int i : fe_face_values.dof_indices())
                  system_rhs(dof_indices[i]) +=
                    (penalty_constant / polytope->diameter() *
                       fe_face_values.shape_value(i, q) -
                     fe_face_values.shape_grad(i, q) *
                       fe_face_values.normal_vector(q)) *
                    g * fe_face_values.JxW(q);
              }
          }

      results.n_cells += polytope->n_background_cells();
      results.h = std::max(results.h, polytope->diameter());
    }

  Vector<double>                 solution(ah.n_dofs());
  TrilinosWrappers::SolverDirect direct_solver;
  direct_solver.solve(system_matrix, solution, system_rhs);

  std::vector<double> errors;
  PolyUtils::compute_global_error(ah,
                                  solution,
                                  exact_solution,
                                  {VectorTools::L2_norm,
                                   VectorTools::H1_seminorm},
                                  errors);
  results.L2_error = errors[0];
  results.H1_error = errors[1];

  Vector<double> solution_on_background_mesh;
  PolyUtils::interpolate_to_fine_grid(ah,
                                      solution_on_background_mesh,
                                      solution);
  Vector<double> polytope_ids(ah.get_triangulation().n_active_cells());
  for (const auto &polytope : ah.polytope_iterators())
    for (const auto &cell : polytope->get_agglomerate())
      polytope_ids(cell->active_cell_index()) = polytope->index();

  DataOut<dim> data_out;
  data_out.attach_dof_handler(ah.output_dh);
  data_out.add_data_vector(solution_on_background_mesh,
                           "u",
                           DataOut<dim>::type_dof_data);
  data_out.add_data_vector(polytope_ids,
                           "polytope_id",
                           DataOut<dim>::type_cell_data);
  data_out.build_patches(ah.get_mapping());
  std::ofstream output(name + ".vtu");
  data_out.write_vtu(output);

  return results;
}



/**
 * Solve on the polygons of a Gmsh file.
 */
Results
solve_on_gmsh_mesh(const std::string &folder, const std::string &name)
{
  Triangulation<2> tria;
  const auto       polytopes =
    GmshPolytopalIO::read_msh(folder + "/" + name + ".msh", tria);

  std::cout << name << ".msh: " << polytopes.n_polytopes() << " polytopes, "
            << tria.n_active_cells() << " triangles, smallest Jacobian "
            << polytopes.min_jacobian
            << ", area - 1 = " << polytopes.domain_measure - 1. << std::endl;
  AssertThrow(std::abs(polytopes.domain_measure - 1.) < 1e-12,
              ExcMessage("This is not a mesh of the unit square."));
  AssertThrow(polytopes.n_boundary_faces_without_id == 0,
              ExcMessage("Boundary ids are missing."));

  const MappingFE<2>        mapping(FE_SimplexP<2>(1));
  const GridTools::Cache<2> cached_tria(tria, mapping);
  AgglomerationHandler<2>   ah(cached_tria);
  GmshPolytopalIO::define_agglomerates(polytopes, ah);
  return solve(ah, name);
}



/**
 * Solve on polygons that METIS builds out of the triangles of a structured
 * mesh. With 48 triangles per polygon, only about one polygon in a hundred is
 * not connected. With 6 to 24, it is a third to a half of them on fine meshes,
 * which makes the errors larger.
 */
Results
solve_on_metis_mesh(const unsigned int n_polytopes, const std::string &name)
{
  const unsigned int n_triangles_per_polytope = 48;

  Triangulation<2> tria;
  GridGenerator::subdivided_hyper_cube_with_simplices(
    tria, std::lround(std::sqrt(n_polytopes * n_triangles_per_polytope / 2.)));
  GridTools::partition_triangulation(n_polytopes,
                                     tria,
                                     SparsityTools::Partitioner::metis);
  std::vector<std::vector<Triangulation<2>::active_cell_iterator>>
    cells_of_polytope(n_polytopes);
  for (const auto &cell : tria.active_cell_iterators())
    cells_of_polytope[cell->subdomain_id()].push_back(cell);

  const MappingFE<2>        mapping(FE_SimplexP<2>(1));
  const GridTools::Cache<2> cached_tria(tria, mapping);
  AgglomerationHandler<2>   ah(cached_tria);
  // If METIS has to build many polygons, it leaves a few of them empty. Then it
  // prints a message about too many parts, which is harmless here.
  for (const auto &cells : cells_of_polytope)
    if (!cells.empty())
      ah.define_agglomerate(cells);
  return solve(ah, name);
}



/**
 * Print the results as a ConvergenceTable. The rates are those with respect to
 * the mesh size, which is proportional to the number of polytopes to the power
 * -1/2.
 */
void
print_table(const std::string          &title,
            const std::vector<Results> &results,
            const bool                  print_rates)
{
  if (results.empty())
    return;

  ConvergenceTable convergence_table;
  for (const Results &result : results)
    {
      convergence_table.add_value("mesh", result.mesh);
      convergence_table.add_value("polytopes", result.n_polytopes);
      convergence_table.add_value("triangles", result.n_cells);
      convergence_table.add_value("h", result.h);
      convergence_table.add_value("L2 error", result.L2_error);
      convergence_table.add_value("broken H1 error", result.H1_error);
    }

  for (const std::string error : {"L2 error", "broken H1 error"})
    {
      convergence_table.set_precision(error, 3);
      convergence_table.set_scientific(error, true);
      if (print_rates)
        convergence_table.evaluate_convergence_rates(
          error, "polytopes", ConvergenceTable::reduction_rate_log2, 2);
    }

  std::cout << "\n### " << title << "\n\n";
  convergence_table.write_text(std::cout);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  if (argc != 2)
    {
      std::cerr << "Usage: " << argv[0] << " <folder with the meshes>"
                << std::endl;
      return 1;
    }
  const std::string folder = argv[1];
  const auto        exists = [&folder](const std::string &name) {
    return std::ifstream(folder + "/" + name + ".msh").good();
  };

  std::vector<Results> voronoi, non_conformal;
  for (unsigned int level = 0; level < 5; ++level)
    {
      const std::string number = std::to_string(level);
      if (exists("voronoi_" + number))
        {
          voronoi.push_back(solve_on_gmsh_mesh(folder, "voronoi_" + number));
          // metis.push_back(
          //   solve_on_metis_mesh(voronoi.back().n_polytopes, "metis_" +
          //   number));
        }
    }

  for (const std::string name : {"ncr_corner", "ncr_line"})
    if (exists(name))
      non_conformal.push_back(solve_on_gmsh_mesh(folder, name));
  AssertThrow(voronoi.size() + non_conformal.size() > 0,
              ExcMessage("There are no meshes in " + folder +
                         ". Generate them with "
                         "scripts/generate_gmsh_polytopal_meshes.py."));

  print_table("Voronoi meshes of Gmsh", voronoi, true);
  // print_table("Agglomerates of triangles computed by METIS", metis, true);
  print_table("Non-conformal refinement of Gmsh", non_conformal, false);
  std::cout
    << "\nh is the largest diagonal of the bounding box of a polytope. The "
       "rates are those\nwith respect to the number of polytopes to the "
       "power -1/2."
    << std::endl;
}
