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

// Read a mesh with all the supported 2D elements, and check that meshes with
// errors are rejected.
//
//   4 --------- 5 --- 10 --- 6         element 1: polygon with the stored
//   |           |            |           triangles around its inner node 8
//   |     8     7 ---------- 9         element 2: quadrilateral 2 7 9 3
//   |           |            |  \      element 3: polygon 7 9 6 10 5 without
//   1 --------- 2 ---------- 3 - 11      stored triangles
//                                      element 4: triangle 3 9 11
// Node 7 is a hanging node of element 1, node 10 one of element 3. The elements
// 2 and 4 are clockwise.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <agglomeration_handler.h>
#include <gmsh.h>
#include <gmsh_polytopal_io.h>

#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace dealii;

// Start a new mesh with nodes that have the tags 1, 2, ...
template <int dim>
void
create_nodes(const std::vector<Point<dim>> &points)
{
  gmsh::clear();
  gmsh::model::addDiscreteEntity(dim, 1);
  for (unsigned int i = 0; i < points.size(); ++i)
    gmsh::model::mesh::addNodes(dim,
                                1,
                                {i + 1},
                                {points[i][0],
                                 points[i][1],
                                 dim == 3 ? points[i][dim - 1] : 0.});
}



// Create the mesh above. The lower side is curve 1, the right side is curve 2
// and the rest of the boundary is curve 3. Only the first two are in a physical
// group, the second one with reversed orientation.
void
create_mesh()
{
  create_nodes<2>({{0, 0},
                   {1, 0},
                   {2, 0},
                   {0, 1},
                   {1, 1},
                   {2, 1},
                   {1, 0.5},
                   {0.5, 0.5},
                   {2, 0.5},
                   {1.5, 1},
                   {3, 0}});
  for (const int curve : {1, 2, 3})
    gmsh::model::addDiscreteEntity(1, curve);
  gmsh::model::addPhysicalGroup(1, {1}, 21);
  gmsh::model::addPhysicalGroup(1, {-2}, 22);
  gmsh::model::addPhysicalGroup(2, {1}, 10);

  const int line = 1, triangle = 2, quadrilateral = 3;
  gmsh::model::mesh::addElementsByType(1,
                                       line,
                                       {11, 12, 13},
                                       {1, 2, 2, 3, 3, 11});
  gmsh::model::mesh::addElementsByType(2, line, {14, 15}, {11, 9, 9, 6});
  gmsh::model::mesh::addElementsByType(3,
                                       line,
                                       {16, 17, 18},
                                       {6, 10, 10, 5, 5, 4});
  gmsh::model::mesh::addElementsByType(3, line, {19}, {4, 1});
  gmsh::model::mesh::addElementsByType(1, triangle, {4}, {3, 9, 11});
  gmsh::model::mesh::addElementsByType(1, quadrilateral, {2}, {2, 7, 9, 3});
  gmsh::model::mesh::addPolygons(1,
                                 {1, 3},
                                 {1, 2, 7, 5, 4, 7, 9, 6, 10, 5},
                                 {5, 5});
  gmsh::model::mesh::setPolytopeSimplices(
    {1}, {5}, {8, 1, 2, 8, 2, 7, 8, 7, 5, 8, 5, 4, 8, 4, 1});
}



// Write the mesh to a file and read it.
template <int dim>
void
test(const std::string &description)
{
  gmsh::write("mesh.msh");
  std::cout << description << std::endl;
  try
    {
      Triangulation<dim> tria;
      const auto physical_ids = GmshPolytopalIO::read_msh("mesh.msh", tria);

      std::map<types::boundary_id, double> boundary;
      for (const auto &face : tria.active_face_iterators())
        if (face->at_boundary())
          boundary[face->boundary_id()] += face->measure();
      for (const auto &[id, measure] : boundary)
        std::cout << "    boundary " << id << " has measure " << measure
                  << std::endl;

      // The cells of a polytope are also known after refining the mesh.
      for (unsigned int i = 0; i < 2; ++i)
        {
          const MappingFE<dim>      mapping(FE_SimplexP<dim>(1));
          GridTools::Cache<dim>     cached_tria(tria, mapping);
          AgglomerationHandler<dim> ah(cached_tria);
          GmshPolytopalIO::define_agglomerates(ah);
          for (const auto &polytope : ah.polytope_iterators())
            {
              double volume = 0.;
              for (const auto &cell : polytope->get_agglomerate())
                volume += cell->measure();
              std::cout << "    polytope " << polytope->index() << " has "
                        << polytope->n_background_cells() << " cells, volume "
                        << volume << " and physical tag "
                        << physical_ids[polytope->index()] << std::endl;
            }
          tria.refine_global(1);
        }
    }
  catch (const ExceptionBase &exception)
    {
      exception.print_info(std::cout);
    }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  deal_II_exceptions::disable_abort_on_exception();
  if (!gmsh::isInitialized())
    gmsh::initialize(0, nullptr, false);
  gmsh::option::setNumber("General.Verbosity", 2); // errors and warnings
  gmsh::option::setNumber("Mesh.MshFileVersion", 4.2);
  gmsh::option::setNumber("Mesh.SaveAll", 1); // also without a physical group

  create_mesh();
  test<2>("All supported elements");

  create_mesh();
  gmsh::model::mesh::removeElements(2, 1, {1});
  gmsh::model::mesh::addPolygons(1, {1}, {1, 2, 5, 4}, {4});
  test<2>("Hanging node 7 missing in element 1");

  create_mesh();
  gmsh::model::mesh::removeElements(2, 1, {2});
  test<2>("Element 2 missing");

  create_mesh();
  gmsh::model::mesh::removeElements(1, 3, {19});
  test<2>("Left side of the boundary missing");

  // The same cube as a polyhedron and as a hexahedron
  const std::vector<Point<3>> cube = {{0, 0, 0},
                                      {1, 0, 0},
                                      {1, 1, 0},
                                      {0, 1, 0},
                                      {0, 0, 1},
                                      {1, 0, 1},
                                      {1, 1, 1},
                                      {0, 1, 1}};
  create_nodes(cube);
  gmsh::model::mesh::addPolyhedra(
    1, {1}, {6}, {4, 4, 4, 4, 4, 4}, {1, 4, 3, 2, 5, 6, 7, 8, 1, 2, 6, 5,
                                      2, 3, 7, 6, 3, 4, 8, 7, 4, 1, 5, 8});
  test<3>("Polyhedron without stored tetrahedra");

  create_nodes(cube);
  const int hexahedron = 5;
  gmsh::model::mesh::addElementsByType(1,
                                       hexahedron,
                                       {1},
                                       {1, 2, 3, 4, 5, 6, 7, 8});
  test<3>("Hexahedron");
}
