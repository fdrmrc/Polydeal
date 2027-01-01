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

// Similar to the tutorial program step-40 of deal.II: solve the Laplace problem
// in parallel, here on Voronoi meshes of the unit square and of the unit cube,
// and write the solution with PolyUtils::write_vtu_with_pvtu_record().

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
#include <gmsh_polytopal_io.h>
#include <poly_data_out.h>
#include <poly_utils.h>
#include <vtkXMLPUnstructuredGridReader.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace dealii;

// The exact solution, sin(pi x) sin(pi y) in 2D and
// sin(pi x) sin(pi y) sin(pi z) in 3D. It is zero on the boundary.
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
};



template <int dim>
class LaplaceProblem
{
public:
  LaplaceProblem();

  void
  run(const std::string &mesh_name);

private:
  void
  make_grid(const std::string &mesh_name);
  void
  setup_system();
  void
  assemble_system();
  void
  solve();
  void
  output_results() const;

  const MPI_Comm mpi_communicator;

  parallel::fullydistributed::Triangulation<dim> triangulation;

  const MappingFE<dim>     mapping;
  const FE_SimplexDGP<dim> fe;

  std::unique_ptr<AgglomerationHandler<dim>> ah;

  const Solution<dim> exact_solution;

  TrilinosWrappers::SparseMatrix system_matrix;
  TrilinosWrappers::MPI::Vector  solution;
  TrilinosWrappers::MPI::Vector  system_rhs;

  ConditionalOStream pcout;
};



template <int dim>
LaplaceProblem<dim>::LaplaceProblem()
  : mpi_communicator(MPI_COMM_WORLD)
  , triangulation(mpi_communicator)
  , mapping(FE_SimplexP<dim>(1))
  , fe(1)
  , pcout(std::cout, Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
{}



template <int dim>
void
LaplaceProblem<dim>::make_grid(const std::string &mesh_name)
{
  // Each process reads the whole mesh, and then only keeps its own part.
  Triangulation<dim> serial_triangulation;
  GmshPolytopalIO::read_msh(std::string(MESH_DIR) + "/" + mesh_name,
                            serial_triangulation);
  GridTools::partition_triangulation(
    Utilities::MPI::n_mpi_processes(mpi_communicator), serial_triangulation);

  // A polytope consists of the cells with the same material id. All of them
  // must be on the same process: take that of the first one.
  std::map<types::material_id, types::subdomain_id> owners;
  for (const auto &cell : serial_triangulation.active_cell_iterators())
    {
      owners.insert({cell->material_id(), cell->subdomain_id()});
      cell->set_subdomain_id(owners[cell->material_id()]);
    }

  triangulation.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(
      serial_triangulation, mpi_communicator));
}



template <int dim>
void
LaplaceProblem<dim>::setup_system()
{
  const GridTools::Cache<dim> cached_tria(triangulation, mapping);
  ah = std::make_unique<AgglomerationHandler<dim>>(cached_tria);
  GmshPolytopalIO::define_agglomerates(*ah);

  ah->distribute_agglomerated_dofs(fe);
  ah->initialize_fe_values(QGaussSimplex<dim>(fe.degree + 2),
                           update_values | update_gradients |
                             update_JxW_values | update_quadrature_points,
                           QGaussSimplex<dim - 1>(fe.degree + 2));
  pcout << "  Number of polytopes: "
        << Utilities::MPI::sum(ah->n_agglomerates(), mpi_communicator)
        << std::endl
        << "  Number of degrees of freedom: " << ah->n_dofs() << std::endl;

  solution.reinit(ah->agglo_dh.locally_owned_dofs(), mpi_communicator);
  system_rhs.reinit(ah->agglo_dh.locally_owned_dofs(), mpi_communicator);
}



template <int dim>
void
LaplaceProblem<dim>::assemble_system()
{
  PolyUtils::assemble_dg_matrix(system_matrix,
                                *ah,
                                QGaussSimplex<dim>(fe.degree + 2),
                                QGaussSimplex<dim - 1>(fe.degree + 2));

  // The right hand side has no terms on the boundary, where the solution is
  // zero.
  Vector<double>                       cell_rhs(fe.n_dofs_per_cell());
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &polytope : ah->polytope_iterators())
    {
      const auto &fe_values = ah->reinit(polytope);
      cell_rhs              = 0.;
      for (const unsigned int q : fe_values.quadrature_point_indices())
        {
          const double f = dim * numbers::PI * numbers::PI *
                           exact_solution.value(fe_values.quadrature_point(q));
          for (const unsigned int i : fe_values.dof_indices())
            cell_rhs(i) += f * fe_values.shape_value(i, q) * fe_values.JxW(q);
        }
      polytope->get_dof_indices(dof_indices);
      system_rhs.add(dof_indices, cell_rhs);
    }
  system_rhs.compress(VectorOperation::add);
}



template <int dim>
void
LaplaceProblem<dim>::solve()
{
  TrilinosWrappers::PreconditionAMG preconditioner;
  preconditioner.initialize(system_matrix);

  SolverControl solver_control(1000, 1e-10 * system_rhs.l2_norm());
  SolverCG<TrilinosWrappers::MPI::Vector> solver(solver_control);
  solver.solve(system_matrix, solution, system_rhs, preconditioner);
}



template <int dim>
void
LaplaceProblem<dim>::output_results() const
{
  std::vector<double> errors;
  PolyUtils::compute_global_error(
    *ah, solution, exact_solution, {VectorTools::L2_norm}, errors);
  pcout << "  L2 error: " << std::setprecision(4) << errors[0] << std::endl;

  const std::string file_name = "solution_" + std::to_string(dim) + "d";
  const std::string record    = PolyUtils::write_vtu_with_pvtu_record(
    *ah, solution, {"u"}, "./", file_name, 0, mpi_communicator);

  // Read the files of all processes again, as ParaView does.
  MPI_Barrier(mpi_communicator);
  if (Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    {
      vtkNew<vtkXMLPUnstructuredGridReader> reader;
      reader->SetFileName(record.c_str());
      reader->Update();
      std::cout << "  Polytopes in " << record << ": "
                << reader->GetOutput()->GetNumberOfCells() << std::endl;
    }
}



template <int dim>
void
LaplaceProblem<dim>::run(const std::string &mesh_name)
{
  pcout << "Running with " << mesh_name << " on "
        << Utilities::MPI::n_mpi_processes(mpi_communicator) << " MPI processes"
        << std::endl;

  make_grid(mesh_name);
  setup_system();
  assemble_system();
  solve();
  output_results();
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  LaplaceProblem<2> laplace_problem_2d;
  laplace_problem_2d.run("voronoi_0.msh");

  LaplaceProblem<3> laplace_problem_3d;
  laplace_problem_3d.run("voronoi_3d_0.msh");
}
