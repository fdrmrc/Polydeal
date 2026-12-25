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

// Create Voronoi meshes of the unit square and of the unit cube with Gmsh, read
// them and define one agglomerate for each Voronoi cell. The output only has
// what does not depend on the mesh generator.

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <agglomeration_handler.h>
#include <gmsh.h>
#include <gmsh_polytopal_io.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace dealii;

// Write a Voronoi mesh of the unit square or cube to a file, and return its
// number of cells. The sides of the domain have the physical tags 1, 2, ...,
// and the domain itself has the physical tag 10.
std::size_t
create_mesh(const int dim, const std::string &file_name)
{
  if (dim == 2)
    gmsh::model::occ::addRectangle(0, 0, 0, 1, 1);
  else
    gmsh::model::occ::addBox(0, 0, 0, 1, 1, 1);
  gmsh::model::occ::synchronize();

  gmsh::vectorpair sides;
  gmsh::model::getEntities(sides, dim - 1);
  for (const auto &side : sides)
    gmsh::model::addPhysicalGroup(dim - 1, {side.second}, side.second);
  gmsh::model::addPhysicalGroup(dim, {1}, 10);

  gmsh::option::setNumber("Mesh.MeshSizeMax", 0.3);
  gmsh::model::mesh::generate(dim);
  gmsh::plugin::setNumber("DualMesh", "Voronoi", 1);
  gmsh::plugin::run("DualMesh");

  gmsh::option::setNumber("Mesh.MshFileVersion", 4.2);
  gmsh::write(file_name);

  const int                polygon = 34, polyhedron = 35;
  std::vector<std::size_t> cells, nodes;
  gmsh::model::mesh::getElementsByType(dim == 2 ? polygon : polyhedron,
                                       cells,
                                       nodes);
  return cells.size();
}



template <int dim>
void
test()
{
  const std::string file_name = "voronoi_" + std::to_string(dim) + "d.msh";
  const std::size_t n_voronoi_cells = create_mesh(dim, file_name);

  Triangulation<dim> tria;
  const auto         physical_ids = GmshPolytopalIO::read_msh(file_name, tria);

  const MappingFE<dim>      mapping(FE_SimplexP<dim>(1));
  GridTools::Cache<dim>     cached_tria(tria, mapping);
  AgglomerationHandler<dim> ah(cached_tria);
  GmshPolytopalIO::define_agglomerates(ah);

  // By the divergence theorem, the volume of a polytope is also the integral of
  // x*n/dim on its faces.
  ah.initialize_fe_values(QGaussSimplex<dim>(1),
                          update_JxW_values,
                          QGaussSimplex<dim - 1>(1));
  ah.distribute_agglomerated_dofs(FE_SimplexDGP<dim>(1));
  double volume = 0., largest_difference = 0.;
  for (const auto &polytope : ah.polytope_iterators())
    {
      double volume_from_cells = 0., volume_from_faces = 0.;
      for (const double JxW : ah.reinit(polytope).get_JxW_values())
        volume_from_cells += JxW;
      for (unsigned int face = 0; face < polytope->n_faces(); ++face)
        {
          const auto &fe_face_values = ah.reinit(polytope, face);
          for (const unsigned int q : fe_face_values.quadrature_point_indices())
            volume_from_faces += fe_face_values.quadrature_point(q) *
                                 fe_face_values.normal_vector(q) *
                                 fe_face_values.JxW(q) / dim;
        }
      volume += volume_from_cells;
      largest_difference =
        std::max(largest_difference,
                 std::abs(volume_from_cells - volume_from_faces));
    }

  std::cout << dim << "D" << std::endl
            << "  one agglomerate for each Voronoi cell: "
            << (ah.n_agglomerates() == n_voronoi_cells) << std::endl
            << "  all of them have the physical tag 10: "
            << (physical_ids ==
                std::vector<types::material_id>(n_voronoi_cells, 10))
            << std::endl
            << "  their faces enclose their volume: "
            << (largest_difference < 1e-12) << std::endl
            << "  volume: " << volume << std::endl;

  std::map<types::boundary_id, double> boundary;
  for (const auto &face : tria.active_face_iterators())
    if (face->at_boundary())
      boundary[face->boundary_id()] += face->measure();
  for (const auto &[id, measure] : boundary)
    std::cout << "  measure of boundary " << id << ": " << measure << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  if (!gmsh::isInitialized())
    gmsh::initialize(0, nullptr, false);
  gmsh::option::setNumber("General.Verbosity", 2); // errors and warnings
  std::cout << std::boolalpha;

  test<2>();
  test<3>();
}
