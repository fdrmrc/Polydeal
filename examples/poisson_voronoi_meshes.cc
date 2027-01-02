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
// polynomials of degree 1 on the polygonal meshes of the unit square and the
// polyhedral meshes of the unit cube that
// scripts/generate_gmsh_polytopal_meshes.py generates with Gmsh 5. Each Voronoi
// mesh of the square is compared with a mesh that has about the same number of
// polygons, but where METIS has built them out of triangles.
//
// Usage: poisson_voronoi_meshes <folder with the meshes>

#include <deal.II/base/convergence_table.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>

#include <agglomeration_handler.h>
#include <gmsh_polytopal_io.h>
#include <linear_algebra.h>
#include <poly_data_out.h>
#include <poly_utils.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace dealii;

constexpr unsigned int fe_degree = 1;



/**
 * The exact solution, sin(pi x) sin(pi y) in 2D and
 * sin(pi x) sin(pi y) sin(pi z) in 3D.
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
 * belongs to. If deal.II is configured with VTK, also write it to the file
 * @p name_polytopes.vtk, where each polytope is one cell.
 */
template <int dim>
Results
solve(AgglomerationHandler<dim> &ah, const std::string &name)
{
  const Solution<dim>          exact_solution;
  const FE_SimplexDGP<dim>     fe(fe_degree);
  const QGaussSimplex<dim>     quadrature(fe_degree + 2);
  const QGaussSimplex<dim - 1> face_quadrature(fe_degree + 2);

  ah.distribute_agglomerated_dofs(fe);
  ah.initialize_fe_values(quadrature,
                          update_values | update_gradients | update_JxW_values |
                            update_quadrature_points,
                          face_quadrature);

  LA::MPI::SparseMatrix system_matrix;
  PolyUtils::assemble_dg_matrix(system_matrix, ah, quadrature, face_quadrature);

  // Right hand side with Nitsche's terms for the Dirichlet boundary condition.
  // The penalty must be the one that assemble_dg_matrix() uses.
  const double    penalty_constant = 10. * (fe_degree + dim) * (fe_degree + 1);
  const IndexSet &locally_owned_dofs = ah.agglo_dh.locally_owned_dofs();
  const MPI_Comm  communicator       = ah.agglo_dh.get_mpi_communicator();
  LA::MPI::Vector system_rhs(locally_owned_dofs, communicator);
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
  system_rhs.compress(VectorOperation::add);

  LA::MPI::Vector solution(locally_owned_dofs, communicator);

  if (system_matrix.m() < 1e4)
    {
#ifdef USE_PETSC_LA
      SparseDirectMUMPS direct_solver(SparseDirectMUMPS::AdditionalData(),
                                      system_matrix.get_mpi_communicator());
      direct_solver.initialize(system_matrix);
      direct_solver.vmult(solution, system_rhs);
#else
      TrilinosWrappers::SolverDirect direct_solver;
      direct_solver.solve(system_matrix, solution, system_rhs);
#endif
    }
  else
    {
      // use an iterative solver for large systems
      LA::MPI::PreconditionAMG::AdditionalData data;
#ifdef USE_PETSC_LA
      data.symmetric_operator = true;
      data.strong_threshold   = (dim == 2 ? 0.25 : 0.5);
#endif
      LA::MPI::PreconditionAMG preconditioner;
      preconditioner.initialize(system_matrix, data);
      SolverControl             solver_control(1000, 1e-12);
      SolverCG<LA::MPI::Vector> solver(solver_control);
      solver.solve(system_matrix, solution, system_rhs, preconditioner);
      std::cout << "Solver converged in " << solver_control.last_step()
                << " iterations." << std::endl;
    }

  std::vector<double> errors;
  PolyUtils::compute_global_error(ah,
                                  solution,
                                  exact_solution,
                                  {VectorTools::L2_norm,
                                   VectorTools::H1_seminorm},
                                  errors);
  results.L2_error = errors[0];
  results.H1_error = errors[1];

  LA::MPI::Vector solution_on_background_mesh;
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

#ifdef DEAL_II_WITH_VTK
  PolyUtils::write_vtk(ah, solution, {"u"}, name + "_polytopes.vtk");
#endif

  return results;
}



/**
 * Solve on the polygons or polyhedra of a Gmsh file.
 */
template <int dim>
Results
solve_on_gmsh_mesh(const std::string &folder, const std::string &name)
{
  Triangulation<dim> tria;
  GmshPolytopalIO::read_msh(folder + "/" + name + ".msh", tria);

  const MappingFE<dim>        mapping(FE_SimplexP<dim>(1));
  const GridTools::Cache<dim> cached_tria(tria, mapping);
  AgglomerationHandler<dim>   ah(cached_tria);
  GmshPolytopalIO::define_agglomerates(ah);

  // The determinant of the Jacobian is dim! times the volume of the cell.
  double volume = 0., min_jacobian = std::numeric_limits<double>::max();
  for (const auto &cell : tria.active_cell_iterators())
    {
      volume += cell->measure();
      min_jacobian =
        std::min(min_jacobian, (dim == 2 ? 2. : 6.) * cell->measure());
    }
  std::cout << name << ".msh: " << ah.n_agglomerates() << " polytopes, "
            << tria.n_active_cells() << " simplices, smallest Jacobian "
            << min_jacobian << ", volume - 1 = " << volume - 1. << std::endl;
  AssertThrow(std::abs(volume - 1.) < 1e-12,
              ExcMessage("This is not a mesh of the unit square or cube."));
  return solve(ah, name);
}



/**
 * Print the results as a ConvergenceTable. The rates are those with respect to
 * the mesh size, which is proportional to the number of polytopes to the power
 * -1/dim.
 */
void
print_table(const std::string          &title,
            const std::vector<Results> &results,
            const bool                  print_rates,
            const unsigned int          dim = 2)
{
  if (results.empty())
    return;

  ConvergenceTable convergence_table;
  for (const Results &result : results)
    {
      convergence_table.add_value("mesh", result.mesh);
      convergence_table.add_value("polytopes", result.n_polytopes);
      convergence_table.add_value("simplices", result.n_cells);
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
          error, "polytopes", ConvergenceTable::reduction_rate_log2, dim);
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

  std::vector<Results> voronoi, non_conformal, voronoi_3d;
  for (unsigned int level = 0; level < 5; ++level)
    {
      const std::string number = std::to_string(level);
      if (exists("voronoi_" + number))
        {
          voronoi.push_back(solve_on_gmsh_mesh<2>(folder, "voronoi_" + number));
          // metis.push_back(
          //   solve_on_metis_mesh(voronoi.back().n_polytopes, "metis_" +
          //   number));
        }
    }

  for (const std::string name : {"ncr_corner", "ncr_line"})
    if (exists(name))
      non_conformal.push_back(solve_on_gmsh_mesh<2>(folder, name));

  for (unsigned int level = 0; level < 5; ++level)
    {
      const std::string name = "voronoi_3d_" + std::to_string(level);
      if (exists(name))
        voronoi_3d.push_back(solve_on_gmsh_mesh<3>(folder, name));
    }
  AssertThrow(voronoi.size() + non_conformal.size() + voronoi_3d.size() > 0,
              ExcMessage("There are no meshes in " + folder +
                         ". Generate them with "
                         "scripts/generate_gmsh_polytopal_meshes.py."));

  print_table("Voronoi meshes of Gmsh, 2D", voronoi, true);
  // print_table("Agglomerates of triangles computed by METIS", metis, true);
  print_table("Non-conformal refinement of Gmsh, 2D", non_conformal, false);
  print_table("Voronoi meshes of Gmsh, 3D", voronoi_3d, true, 3);
  std::cout
    << "\nh is the largest diagonal of the bounding box of a polytope. The "
       "rates are those\nwith respect to the number of polytopes to the "
       "power -1/dim."
    << std::endl;
}
