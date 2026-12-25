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

// Read a small polygonal mesh in the MSH 4.2 format of Gmsh 5 and define one
// agglomerate per element. Then check that unusual meshes are accepted, and
// that meshes with errors are rejected.
//
//   40 --------- 50 -- 100 -- 60       element 11: polygon with the stored
//   |            |            |          triangles around its inner node 80
//   |     80     70 --------- 90       element 12: quadrilateral 20 30 90 70
//   |            |            |  \     element 13: polygon 70 90 60 100 50
//   10 --------- 20 --------- 30 - 110   without stored triangles
//                                      element 14: triangle 30 110 90
//
// Node 70 is a hanging node of element 11, node 100 one of element 13.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <agglomeration_handler.h>
#include <gmsh_polytopal_io.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace dealii;

struct Polygon
{
  unsigned int              tag;
  std::vector<unsigned int> nodes;
  std::vector<unsigned int> nodes_of_triangles;
};

struct Element
{
  unsigned int              tag;
  std::vector<unsigned int> nodes;
};

struct Mesh
{
  std::map<unsigned int, Point<2>>             nodes;
  std::vector<Polygon>                         polygons;
  std::vector<Element>                         triangles;
  std::vector<Element>                         quadrilaterals;
  std::map<unsigned int, std::vector<Element>> lines; // for each physical curve
  bool physical_groups_are_reversed = false;
};



Mesh
create_mesh()
{
  Mesh mesh;
  mesh.nodes    = {{10, {0, 0}},
                   {20, {1, 0}},
                   {30, {2, 0}},
                   {40, {0, 1}},
                   {50, {1, 1}},
                   {60, {2, 1}},
                   {70, {1, 0.5}},
                   {80, {0.5, 0.5}},
                   {90, {2, 0.5}},
                   {100, {1.5, 1}},
                   {110, {3, 0}}};
  mesh.polygons = {
    {11,
     {10, 20, 70, 50, 40},
     {80, 10, 20, 80, 20, 70, 80, 70, 50, 80, 50, 40, 80, 40, 10}},
    {13, {70, 90, 60, 100, 50}, {}}};
  mesh.quadrilaterals = {{12, {20, 30, 90, 70}}};
  mesh.triangles      = {{14, {30, 110, 90}}};
  // The boundary edge 50 40 has no line, and the line 20 70 is inside.
  mesh.lines = {{1, {{1, {40, 10}}}},
                {2, {{2, {10, 20}}, {3, {20, 30}}, {4, {30, 110}}}},
                {3, {{5, {110, 90}}, {6, {90, 60}}}},
                {4, {{7, {60, 100}}, {8, {100, 50}}}},
                {5, {{9, {20, 70}}}}};
  return mesh;
}



void
write_msh(const Mesh &mesh, const std::string &file_name)
{
  std::ofstream out(file_name);
  out.precision(16);
  out << "$MeshFormat\n4.2 0 8\n$EndMeshFormat\n";

  // One curve for each physical curve. The surface has the physical tag 10.
  const std::string sign = mesh.physical_groups_are_reversed ? "-" : "";
  out << "$Entities\n0 " << mesh.lines.size() << " 1 0\n";
  for (const auto &[id, lines] : mesh.lines)
    out << id << " 0 0 0 0 0 0 1 " << sign << id << " 0 0\n";
  out << "1 0 0 0 0 0 0 1 " << sign << "10 0 0\n$EndEntities\n";

  out << "$Nodes\n1 " << mesh.nodes.size() << ' ' << mesh.nodes.begin()->first
      << ' ' << mesh.nodes.rbegin()->first << "\n2 1 0 " << mesh.nodes.size()
      << '\n';
  for (const auto &[tag, point] : mesh.nodes)
    out << tag << '\n';
  for (const auto &[tag, point] : mesh.nodes)
    out << point << " 0\n";
  out << "$EndNodes\n";

  // One block for each element. Its type in Gmsh depends on the dimension and
  // on the number of nodes.
  const std::map<std::pair<int, std::size_t>, int> element_types = {
    {{1, 2}, 1}, {{1, 3}, 8}, {{2, 3}, 2}, {{2, 4}, 3}, {{2, 6}, 9}};
  std::set<unsigned int> tags;
  std::ostringstream     blocks;
  const auto             write_element =
    [&](const int dim, const unsigned int entity, const Element &element) {
      blocks << dim << ' ' << entity << ' '
             << element_types.at({dim, element.nodes.size()}) << " 1\n"
             << element.tag;
      for (const unsigned int node : element.nodes)
        blocks << ' ' << node;
      blocks << '\n';
      tags.insert(element.tag);
    };
  for (const auto &[id, lines] : mesh.lines)
    for (const Element &line : lines)
      write_element(1, id, line);
  for (const Element &triangle : mesh.triangles)
    write_element(2, 1, triangle);
  for (const Element &quadrilateral : mesh.quadrilaterals)
    write_element(2, 1, quadrilateral);
  out << "$Elements\n"
      << tags.size() << ' ' << tags.size() << ' ' << *tags.begin() << ' '
      << *tags.rbegin() << '\n'
      << blocks.str() << "$EndElements\n";

  tags.clear();
  for (const Polygon &polygon : mesh.polygons)
    tags.insert(polygon.tag);
  out << "$Polytopes\n1 " << mesh.polygons.size() << ' ' << *tags.begin() << ' '
      << *tags.rbegin() << "\n2 1 34 " << mesh.polygons.size() << "\n0";
  std::size_t offset = 0;
  for (const Polygon &polygon : mesh.polygons)
    {
      offset += 3 + polygon.nodes.size() + polygon.nodes_of_triangles.size();
      out << ' ' << offset;
    }
  out << '\n';
  for (const Polygon &polygon : mesh.polygons)
    {
      out << polygon.tag << ' ' << polygon.nodes.size();
      for (const unsigned int node : polygon.nodes)
        out << ' ' << node;
      out << ' ' << polygon.nodes_of_triangles.size() / 3;
      for (const unsigned int node : polygon.nodes_of_triangles)
        out << ' ' << node;
      out << '\n';
    }
  out << "$EndPolytopes\n";
}



void
read_and_agglomerate(const std::string &file_name)
{
  Triangulation<2> tria;
  const auto       polytopes = GmshPolytopalIO::read_msh(file_name, tria);

  std::cout << "Polytopes: " << polytopes.n_polytopes()
            << ", background cells: " << tria.n_active_cells()
            << ", vertices: " << tria.n_used_vertices() << std::endl;
  for (unsigned int i = 0; i < polytopes.n_polytopes(); ++i)
    std::cout << "  element " << polytopes.element_tags[i]
              << ", physical surface " << polytopes.physical_ids[i] << ", area "
              << polytopes.measures[i] << std::endl;
  std::cout << "Area of the domain: " << polytopes.domain_measure << std::endl
            << "Smallest Jacobian: " << polytopes.min_jacobian << std::endl
            << "Decompositions computed by Gmsh: "
            << polytopes.n_computed_decompositions << std::endl
            << "Boundary faces without id: "
            << polytopes.n_boundary_faces_without_id << std::endl;

  std::map<types::boundary_id, double> length_of_boundary;
  for (const auto &face : tria.active_face_iterators())
    if (face->at_boundary())
      length_of_boundary[face->boundary_id()] += face->measure();
  for (const auto &[id, length] : length_of_boundary)
    std::cout << "Boundary " << id << " has length " << length << std::endl;

  const auto agglomerate = [&polytopes, &tria]() {
    const MappingFE<2>      mapping(FE_SimplexP<2>(1));
    GridTools::Cache<2>     cached_tria(tria, mapping);
    AgglomerationHandler<2> ah(cached_tria);
    GmshPolytopalIO::define_agglomerates(polytopes, ah);
    for (const auto &polytope : ah.polytope_iterators())
      std::cout << "Agglomerate " << polytope->index() << " has "
                << polytope->n_background_cells() << " cells" << std::endl;
  };
  agglomerate();

  // The material ids are inherited, so the background mesh can be refined.
  tria.refine_global(1);
  agglomerate();

  // An agglomerate with a cell of another polytope must be detected.
  tria.begin_active()->set_material_id(polytopes.n_polytopes() - 1);
  try
    {
      agglomerate();
      std::cout << "ERROR: wrong agglomerates were not detected" << std::endl;
    }
  catch (const ExceptionBase &exception)
    {
      std::cout << "Wrong agglomerates are rejected:" << std::endl;
      exception.print_info(std::cout);
    }
}



// Print whether a file is accepted.
void
try_to_read(const std::string &description, const std::string &file_name)
{
  std::cout << description << ": ";
  try
    {
      Triangulation<2> tria;
      const auto       polytopes = GmshPolytopalIO::read_msh(file_name, tria);
      std::cout << "accepted, " << polytopes.n_polytopes()
                << " polytopes with area " << polytopes.domain_measure
                << std::endl;
    }
  catch (const ExceptionBase &exception)
    {
      std::ostringstream info;
      exception.print_info(info);
      std::string text = info.str();
      // Leave out the message of Gmsh, which may depend on its version, and the
      // line break at the end.
      text.resize(std::min(text.find(" Warning:"), text.size() - 1));
      std::cout << "rejected" << std::endl << text << std::endl;
    }
}



// Change the mesh and print whether it is still accepted.
void
read_changed_mesh(const std::string                 &description,
                  const std::function<void(Mesh &)> &change)
{
  Mesh mesh = create_mesh();
  change(mesh);
  write_msh(mesh, "changed.msh");
  try_to_read(description, "changed.msh");
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  deal_II_exceptions::disable_abort_on_exception();

  Mesh mesh = create_mesh();
  write_msh(mesh, "mesh.msh");
  read_and_agglomerate("mesh.msh");

  std::cout << std::endl
            << "All elements clockwise, physical groups reversed" << std::endl;
  const auto reverse = [](std::vector<unsigned int> &nodes) {
    std::reverse(nodes.begin(), nodes.end());
  };
  for (auto &polygon : mesh.polygons)
    {
      reverse(polygon.nodes);
      reverse(polygon.nodes_of_triangles);
    }
  for (auto &element : mesh.triangles)
    reverse(element.nodes);
  for (auto &element : mesh.quadrilaterals)
    reverse(element.nodes);
  mesh.physical_groups_are_reversed = true;
  write_msh(mesh, "clockwise.msh");
  read_and_agglomerate("clockwise.msh");

  std::cout << std::endl;
  read_changed_mesh("slit in element 11 from node 70 to 80", [](Mesh &mesh) {
    mesh.polygons[0].nodes = {10, 20, 70, 80, 70, 50, 40};
  });
  read_changed_mesh("very thin triangle in element 11", [](Mesh &mesh) {
    mesh.nodes[80] = Point<2>(1. - 1e-13, 0.75);
  });
  read_changed_mesh("element 14 refined towards node 110", [](Mesh &mesh) {
    // Quadrilaterals whose size is 1, 1e-4, and 1e-8, and a triangle
    unsigned int a = 30, b = 90;
    for (unsigned int i = 1; i <= 3; ++i)
      {
        const double size   = std::pow(1e-4, i);
        mesh.nodes[110 + i] = Point<2>(3. - size, 0);
        mesh.nodes[120 + i] = Point<2>(3. - size, 0.5 * size);
        mesh.quadrilaterals.push_back({14 + i, {a, 110 + i, 120 + i, b}});
        a = 110 + i;
        b = 120 + i;
      }
    mesh.triangles = {{14, {a, 110, b}}};
    mesh.lines.erase(2);
    mesh.lines.erase(3);
  });

  std::cout << std::endl;
  read_changed_mesh("hanging node 70 missing in element 11", [](Mesh &mesh) {
    mesh.polygons[0].nodes              = {10, 20, 50, 40};
    mesh.polygons[0].nodes_of_triangles = {
      80, 10, 20, 80, 20, 50, 80, 50, 40, 80, 40, 10};
    mesh.lines.erase(5);
  });
  read_changed_mesh("hanging node 70 only in the triangles of element 11",
                    [](Mesh &mesh) {
                      mesh.polygons[0].nodes = {10, 20, 50, 40};
                    });
  read_changed_mesh("second node at the position of node 70", [](Mesh &mesh) {
    mesh.nodes[71]                      = mesh.nodes[70];
    mesh.polygons[0].nodes              = {10, 20, 71, 50, 40};
    mesh.polygons[0].nodes_of_triangles = {
      80, 10, 20, 80, 20, 71, 80, 71, 50, 80, 50, 40, 80, 40, 10};
  });
  read_changed_mesh("triangle missing in element 11", [](Mesh &mesh) {
    mesh.polygons[0].nodes_of_triangles.resize(12);
  });
  read_changed_mesh("inner node of element 11 outside of it",
                    [](Mesh &mesh) { mesh.nodes[80] = Point<2>(1.25, 0.5); });
  read_changed_mesh("inner node of element 11 on its boundary",
                    [](Mesh &mesh) { mesh.nodes[80] = Point<2>(1., 0.75); });
  read_changed_mesh("hole in element 11", [](Mesh &mesh) {
    // The triangles leave out the triangle 81 82 83.
    mesh.nodes[81]                      = Point<2>(0.25, 0.25);
    mesh.nodes[82]                      = Point<2>(0.75, 0.25);
    mesh.nodes[83]                      = Point<2>(0.5, 0.75);
    mesh.polygons[0].nodes_of_triangles = {10, 20, 81, 20, 82, 81, 20, 70,
                                           82, 70, 83, 82, 70, 50, 83, 50,
                                           40, 83, 40, 81, 83, 40, 10, 81};
  });
  read_changed_mesh("triangle 14 on the wrong side", [](Mesh &mesh) {
    mesh.nodes[110] = Point<2>(1.75, 0.25);
    mesh.lines.erase(2);
    mesh.lines.erase(3);
  });
  read_changed_mesh("triangle 15 inside of element 11", [](Mesh &mesh) {
    mesh.nodes[121] = Point<2>(0.25, 0.25);
    mesh.nodes[122] = Point<2>(0.5, 0.25);
    mesh.nodes[123] = Point<2>(0.25, 0.5);
    mesh.triangles.push_back({15, {121, 122, 123}});
  });
  read_changed_mesh("polygon with the tag of triangle 14",
                    [](Mesh &mesh) { mesh.polygons[1].tag = 14; });
  read_changed_mesh("line that is not an edge", [](Mesh &mesh) {
    mesh.lines[2] = {{2, {10, 30}}, {4, {30, 110}}};
  });
  read_changed_mesh("line of second order", [](Mesh &mesh) {
    mesh.nodes[41] = Point<2>(0, 0.5);
    mesh.lines[1]  = {{1, {40, 10, 41}}};
  });
  read_changed_mesh("triangle 15 of second order", [](Mesh &mesh) {
    mesh.nodes[120] = Point<2>(3, 0.5);
    mesh.nodes[121] = Point<2>(3, 0.25);
    mesh.nodes[122] = Point<2>(2.5, 0.5);
    mesh.nodes[123] = Point<2>(2.5, 0.25);
    mesh.triangles.push_back({15, {110, 120, 90, 121, 122, 123}});
  });

  // Gmsh would run this script and create a mesh.
  std::ofstream("script.geo") << "SetFactory(\"OpenCASCADE\");\n"
                              << "Rectangle(1) = {0, 0, 0, 1, 1};\n"
                              << "Mesh 2;\n";
  try_to_read("script instead of a mesh", "script.geo");
}
