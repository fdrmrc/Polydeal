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

// Check details of PolyUtils::write_vtk(): components with the same name are
// written as one vector, only polytopes with a single closed shell are written
// as a polyhedron, and only the faces of convex ones are merged.

#include <deal.II/base/mpi.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <deal.II/hp/fe_collection.h>

#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
#include <poly_data_out.h>
#include <vtkUnstructuredGridReader.h>

#include <array>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace dealii;
using PolyUtils::internal::Polygon;

template <int dim>
void
test_names(const std::vector<std::string> &names)
{
  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube(tria, 2);
  const MappingQ1<dim>        mapping;
  const GridTools::Cache<dim> cached_tria(tria, mapping);
  AgglomerationHandler<dim>   ah(cached_tria);
  std::vector<typename Triangulation<dim>::active_cell_iterator> cells;
  for (const auto &cell : tria.active_cell_iterators())
    cells.push_back(cell);
  ah.define_agglomerate(cells);

  // Component c of the solution is the constant c + 1.
  const FESystem<dim> fe(FE_DGQ<dim>(1), names.size());
  ah.distribute_agglomerated_dofs(hp::FECollection<dim>(fe));
  Vector<double>                       solution(ah.n_dofs());
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &polytope : ah.polytope_iterators())
    {
      polytope->get_dof_indices(dof_indices);
      for (unsigned int i = 0; i < dof_indices.size(); ++i)
        solution(dof_indices[i]) = fe.system_to_component_index(i).first + 1.;
    }
  PolyUtils::write_vtk(ah, solution, names, "names.vtk");

  vtkNew<vtkUnstructuredGridReader> reader;
  reader->SetFileName("names.vtk");
  reader->ReadAllFieldsOn();
  reader->Update();
  vtkPointData *point_data = reader->GetOutput()->GetPointData();
  std::cout << dim << "D, " << names.size() << " components" << std::endl;
  for (int a = 0; a < point_data->GetNumberOfArrays(); ++a)
    {
      vtkDataArray *values = point_data->GetArray(a);
      std::cout << "    " << values->GetName() << ":";
      for (int c = 0; c < values->GetNumberOfComponents(); ++c)
        std::cout << " " << values->GetComponent(0, c);
      std::cout << std::endl;
    }
}



// Return the outer faces of a set of unit cubes, counterclockwise if seen from
// outside. The cubes and the vertices have the numbers x + 10 * y + 100 * z.
std::vector<Polygon>
get_faces(const std::set<unsigned int> &cubes)
{
  const std::array<unsigned int, 5> directions = {{1, 10, 100, 1, 10}};
  std::vector<Polygon>              faces;
  for (const unsigned int cube : cubes)
    for (unsigned int d = 0; d < 3; ++d)
      {
        const unsigned int opposite = cube + directions[d];
        const unsigned int a        = directions[d + 1];
        const unsigned int b        = directions[d + 2];
        if (cubes.count(cube - directions[d]) == 0)
          faces.push_back({cube, cube + b, cube + a + b, cube + a});
        if (cubes.count(opposite) == 0)
          faces.push_back(
            {opposite, opposite + a, opposite + a + b, opposite + b});
      }
  return faces;
}



void
test_shells()
{
  const auto print = [](const std::string          &name,
                        const std::vector<Polygon> &faces) {
    std::cout << "    " << name << ": "
              << (PolyUtils::internal::is_single_closed_shell(faces) ? "yes" :
                                                                       "no")
              << std::endl;
  };

  std::cout << "Single closed shell?" << std::endl;
  print("cube", get_faces({0}));
  print("three cubes", get_faces({0, 1, 10}));

  // Several shells. For the last ones, V - E + F = 2, and each edge belongs to
  // two faces.
  print("no contact", get_faces({0, 2}));
  print("contact at an edge", get_faces({0, 11}));
  print("contact at a vertex", get_faces({0, 111}));
  print("contact at two vertices", get_faces({0, 1, 2, 100, 102, 211}));

  // 3 x 3 cubes with a tunnel, and 3 x 3 x 3 cubes with a hole inside.
  print("tunnel", get_faces({0, 1, 2, 10, 12, 20, 21, 22}));
  std::set<unsigned int> cubes;
  for (unsigned int x = 0; x < 3; ++x)
    for (unsigned int y = 0; y < 3; ++y)
      for (unsigned int z = 0; z < 3; ++z)
        cubes.insert(x + 10 * y + 100 * z);
  cubes.erase(111);
  print("hole", get_faces(cubes));

  std::vector<Polygon> faces = get_faces({0});
  faces.back().insert(faces.back().begin() + 1, 1000);
  print("hanging node", faces);
  faces.pop_back();
  print("missing face", faces);
}



void
test_merging()
{
  std::vector<Point<3>> vertices;
  for (unsigned int v = 0; v < 1000; ++v)
    vertices.push_back(Point<3>(v % 10, v / 10 % 10, v / 100));

  const auto print = [&](const std::string            &name,
                         const std::set<unsigned int> &cubes) {
    const std::vector<Polygon> faces = get_faces(cubes);
    const std::vector<Polygon> merged_faces =
      PolyUtils::internal::merge_faces(faces, vertices);
    std::set<unsigned int> corners;
    for (const Polygon &face : merged_faces)
      corners.insert(face.begin(), face.end());
    std::cout << "    " << name << ": " << faces.size()
              << " faces, after merging " << merged_faces.size() << " with "
              << corners.size() << " corners, "
              << (PolyUtils::internal::is_convex(merged_faces, vertices) ?
                    "convex" :
                    "not convex")
              << std::endl;
  };

  std::cout << "Merged faces" << std::endl;
  print("cube", {0});
  print("row of three cubes", {0, 1, 2});
  print("three cubes", {0, 1, 10});
  print("cube on top of nine", {0, 1, 2, 10, 11, 12, 20, 21, 22, 111});
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  test_names<2>({"u", "u", "p"});
  test_names<3>({"u", "u", "u", "p"});
  test_names<2>({"", ""});
  test_shells();
  test_merging();

  return 0;
}
