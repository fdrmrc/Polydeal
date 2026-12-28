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

// Write polytopes with PolyUtils::write_vtu_with_pvtu_record() and read the
// record again. It must have the same cells and values as the file that
// write_vtk() writes for the same polytopes on a single process. Either all
// processes own polytopes, or there are only two polytopes and the last process
// owns them, so that the other ones write files without cells.

#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>

#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
#include <poly_data_out.h>
#include <vtkCell.h>
#include <vtkUnstructuredGridReader.h>
#include <vtkXMLPUnstructuredGridReader.h>
#include <vtkXMLUnstructuredGridReader.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace dealii;

// Create polytopes on a mesh of the unit cube and a solution that jumps between
// them, and call @p write with both.
template <int dim, typename WriteFunction>
void
write_polytopes(Triangulation<dim>             &tria,
                const unsigned int              n_refinements,
                const std::vector<std::string> &names,
                const WriteFunction            &write)
{
  GridGenerator::hyper_cube(tria);
  tria.refine_global(n_refinements);
  const MappingQ1<dim>        mapping;
  const GridTools::Cache<dim> cached_tria(tria, mapping);
  AgglomerationHandler<dim>   ah(cached_tria);

  // Divide the children of each cell into two polytopes. In the lower half of
  // the cube, they are like the black and white fields of a chessboard. These
  // are not written as polyhedra in 3D, so that the first files have none.
  for (const auto &parent : tria.cell_iterators_on_level(n_refinements - 1))
    if (parent->has_children() && parent->child(0)->is_locally_owned())
      {
        const bool chessboard = parent->center()[dim - 1] < 0.5;
        std::array<
          std::vector<typename Triangulation<dim>::active_cell_iterator>,
          2>
          cells;
        for (unsigned int c = 0; c < parent->n_children(); ++c)
          cells[chessboard ? (c + c / 2 + c / 4) % 2 : c / 2 > 0].push_back(
            parent->child(c));
        ah.define_agglomerate(cells[0]);
        ah.define_agglomerate(cells[1]);
      }

  const FESystem<dim> fe(FE_DGQ<dim>(1), names.size());
  if (names.size() == 1)
    {
      ah.initialize_fe_values(QGauss<dim>(2));
      ah.distribute_agglomerated_dofs(FE_DGQ<dim>(1));
    }
  else
    ah.distribute_agglomerated_dofs(hp::FECollection<dim>(fe));

  LinearAlgebra::distributed::Vector<double> solution(
    ah.agglo_dh.locally_owned_dofs(), tria.get_mpi_communicator());
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &polytope : ah.polytope_iterators())
    {
      const Point<dim> center = polytope->get_agglomerate()[0]->center();
      polytope->get_dof_indices(dof_indices);
      for (unsigned int i = 0; i < dof_indices.size(); ++i)
        {
          const Point<dim> p =
            polytope->get_bounding_box().unit_to_real(fe.unit_support_point(i));
          double value = fe.system_to_component_index(i).first;
          for (unsigned int d = 0; d < dim; ++d)
            value += (d + 1.) * p[d] + (d + 4.) * center[d];
          solution(dof_indices[i]) = value;
        }
    }

  write(ah, solution);
}



// Return the type, the name and the number of components of each array.
std::string
get_arrays(vtkUnstructuredGrid *grid)
{
  std::string arrays;
  for (vtkFieldData *data : {static_cast<vtkFieldData *>(grid->GetPointData()),
                             static_cast<vtkFieldData *>(grid->GetCellData())})
    for (int a = 0; a < data->GetNumberOfArrays(); ++a)
      arrays += std::string(" ") + data->GetArray(a)->GetDataTypeAsString() +
                " " + data->GetArrayName(a) + "[" +
                std::to_string(data->GetArray(a)->GetNumberOfComponents()) +
                "]";
  return arrays;
}



std::set<int>
get_subdomains(vtkUnstructuredGrid *grid)
{
  std::set<int> subdomains;
  for (vtkIdType c = 0; c < grid->GetNumberOfCells(); ++c)
    subdomains.insert(grid->GetCellData()->GetArray("subdomain")->GetTuple1(c));
  return subdomains;
}



// Return the edges (in 2D) or faces (in 3D) of each cell, as sets of points
// with the values of the solution there. In this way, one can compare grids in
// which the cells have a different order.
std::multiset<std::set<std::set<std::vector<double>>>>
get_cells(vtkUnstructuredGrid *grid)
{
  std::multiset<std::set<std::set<std::vector<double>>>> cells;
  for (vtkIdType c = 0; c < grid->GetNumberOfCells(); ++c)
    {
      vtkCell   *cell  = grid->GetCell(c);
      const bool is_3d = cell->GetCellDimension() == 3;
      const int  n_faces =
        is_3d ? cell->GetNumberOfFaces() : cell->GetNumberOfEdges();
      std::set<std::set<std::vector<double>>> faces;
      for (int f = 0; f < n_faces; ++f)
        {
          vtkCell *face = is_3d ? cell->GetFace(f) : cell->GetEdge(f);
          std::set<std::vector<double>> points;
          for (vtkIdType i = 0; i < face->GetNumberOfPoints(); ++i)
            {
              const vtkIdType     p = face->GetPointId(i);
              const double       *x = grid->GetPoint(p);
              std::vector<double> point(x, x + 3);
              for (int a = 0; a < grid->GetPointData()->GetNumberOfArrays();
                   ++a)
                {
                  vtkDataArray *values = grid->GetPointData()->GetArray(a);
                  for (int k = 0; k < values->GetNumberOfComponents(); ++k)
                    point.push_back(values->GetComponent(p, k));
                }
              points.insert(point);
            }
          faces.insert(points);
        }
      cells.insert(faces);
    }
  return cells;
}



template <int dim>
void
test(const bool only_last_process, const unsigned int n_groups)
{
  const MPI_Comm     comm      = MPI_COMM_WORLD;
  const unsigned int rank      = Utilities::MPI::this_mpi_process(comm);
  const unsigned int n_ranks   = Utilities::MPI::n_mpi_processes(comm);
  const std::string  directory = "files/";
  const std::string  filename  = std::to_string(dim) + "d_" +
                                 (only_last_process ? "last" : "all") +
                                 "_n_groups_" + std::to_string(n_groups);
  std::filesystem::create_directory(directory);

  // The last process has a serial triangulation if it owns all polytopes. Only
  // there, the solution can have several components: polyDEAL does not support
  // such elements on parallel triangulations.
  const unsigned int       n_refinements = only_last_process ? 1 : 2;
  std::vector<std::string> names         = {"u"};
  if (only_last_process)
    {
      names.assign(dim, "u");
      names.push_back("p");
    }

  std::string  record_name;
  unsigned int n_polytopes = 0;
  const auto   write       = [&](const auto &ah, const auto &solution) {
    record_name = PolyUtils::write_vtu_with_pvtu_record(
      ah, solution, names, directory, filename, 7, comm, 3, n_groups);
    n_polytopes = ah.n_agglomerates();
  };
  if (!only_last_process)
    {
      parallel::distributed::Triangulation<dim> tria(comm);
      write_polytopes(tria, n_refinements, names, write);
    }
  else
    {
      Triangulation<dim> tria;
      if (rank == n_ranks - 1)
        write_polytopes(tria, n_refinements, names, write);
      else
        {
          GridGenerator::hyper_cube(tria);
          const MappingQ1<dim>        mapping;
          const GridTools::Cache<dim> cached_tria(tria, mapping);
          write(AgglomerationHandler<dim>(cached_tria), Vector<double>());
        }
    }

  // This also waits until all files are written.
  const std::vector<unsigned int> n_polytopes_of_processes =
    Utilities::MPI::gather(comm, n_polytopes);
  if (rank != 0)
    return;

  vtkNew<vtkXMLPUnstructuredGridReader> reader;
  reader->SetFileName((directory + record_name).c_str());
  reader->Update();
  vtkUnstructuredGrid *grid = reader->GetOutput();
  std::cout << record_name << ":" << get_arrays(grid) << std::endl;

  // The files in the record, and the ones that exist
  std::set<std::string> files_in_record, files_in_folder;
  std::ifstream         record(directory + record_name);
  for (std::string line; std::getline(record, line);)
    if (line.find("<Piece Source=\"") != std::string::npos)
      {
        const auto begin = line.find('"') + 1;
        files_in_record.insert(line.substr(begin, line.rfind('"') - begin));
      }
  for (const auto &entry : std::filesystem::directory_iterator(directory))
    {
      const std::string name = entry.path().filename().string();
      if (name.find(filename + "_") == 0 && name != record_name)
        files_in_folder.insert(name);
    }
  for (const std::string &name : files_in_record)
    {
      vtkNew<vtkXMLUnstructuredGridReader> piece_reader;
      piece_reader->SetFileName((directory + name).c_str());
      piece_reader->Update();
      vtkUnstructuredGrid *piece = piece_reader->GetOutput();
      std::cout << "    " << name << ": "
                << (get_arrays(piece) == get_arrays(grid) ? "same" : "other")
                << " arrays, subdomains:";
      for (const int subdomain : get_subdomains(piece))
        std::cout << " " << subdomain;
      std::cout << std::endl;
    }
  std::cout << "    these are the files in the folder: "
            << (files_in_record == files_in_folder ? "yes" : "no") << std::endl;

  // The polytopes of each process
  std::set<std::pair<int, int>> polytopes;
  std::vector<unsigned int>     n_polytopes_in_record(n_ranks);
  for (vtkIdType c = 0; c < grid->GetNumberOfCells(); ++c)
    {
      const int subdomain =
        grid->GetCellData()->GetArray("subdomain")->GetTuple1(c);
      const int polytope_id =
        grid->GetCellData()->GetArray("polytope_id")->GetTuple1(c);
      if (polytopes.insert({subdomain, polytope_id}).second)
        ++n_polytopes_in_record.at(subdomain);
    }
  std::cout << "    " << polytopes.size() << " polytopes in subdomains:";
  for (const int subdomain : get_subdomains(grid))
    std::cout << " " << subdomain;
  std::cout << ", right number for each process: "
            << (n_polytopes_in_record == n_polytopes_of_processes ? "yes" :
                                                                    "no")
            << std::endl;

  // The same polytopes on this process only
  Triangulation<dim> tria;
  write_polytopes(
    tria, n_refinements, names, [&](const auto &ah, const auto &solution) {
      PolyUtils::write_vtk(ah, solution, names, directory + filename + ".vtk");
    });
  vtkNew<vtkUnstructuredGridReader> vtk_reader;
  vtk_reader->SetFileName((directory + filename + ".vtk").c_str());
  vtk_reader->ReadAllFieldsOn();
  vtk_reader->Update();
  std::cout << "    " << grid->GetNumberOfCells() << " cells and "
            << grid->GetNumberOfPoints() << " points, same as on one process: "
            << (get_cells(grid) == get_cells(vtk_reader->GetOutput()) ? "yes" :
                                                                        "no")
            << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  for (const bool only_last_process : {false, true})
    for (const unsigned int n_groups : {0, 1, 2})
      {
        test<2>(only_last_process, n_groups);
        test<3>(only_last_process, n_groups);
      }

  return 0;
}
