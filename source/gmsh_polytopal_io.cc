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

#include <deal.II/base/patterns.h>
#include <deal.II/base/scope_exit.h>

#include <deal.II/grid/cell_data.h>
#include <deal.II/grid/grid_tools.h>

#include <gmsh_polytopal_io.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>

#if !defined(GMSH_API_VERSION_MAJOR) || GMSH_API_VERSION_MAJOR < 5
#  error "polyDEAL needs Gmsh 5 or newer: older versions have no polytopes."
#endif

namespace dealii::GmshPolytopalIO
{
  namespace
  {
    /**
     * Get the elements of dimension @p dim on an entity of the Gmsh model,
     * sorted by their tags. Each of them is a list of simplices, whose vertices
     * are the tags of the nodes.
     */
    template <int dim>
    std::map<std::size_t, std::vector<CellData<dim>>>
    get_elements(const int entity_tag)
    {
      std::vector<int>                      types;
      std::vector<std::vector<std::size_t>> tags, nodes;
      gmsh::model::mesh::getElements(types, tags, nodes, dim, entity_tag);

      std::map<std::size_t, std::vector<CellData<dim>>> elements;
      for (unsigned int t = 0; t < types.size(); ++t)
        {
          // Replace the nodes of the elements by those of their simplices.
          std::vector<int> n_simplices(tags[t].size(), 1);
          switch (types[t])
            {
              case 1: // line
              case 2: // triangle
              case 4: // tetrahedron
                break;

              case 3: // quadrilateral, for which Gmsh has no triangles
                {
                  std::vector<std::size_t> nodes_of_triangles;
                  for (std::size_t i = 0; i < nodes[t].size(); i += 4)
                    for (const unsigned int v : {0, 1, 2, 0, 2, 3})
                      nodes_of_triangles.push_back(nodes[t][i + v]);
                  nodes[t] = nodes_of_triangles;
                  n_simplices.assign(tags[t].size(), 2);
                  break;
                }

              case 34: // polygon
              case 35: // polyhedron
                {
                  std::vector<int> is_in_file;
                  gmsh::model::mesh::getPolytopeSimplices(types[t],
                                                          tags[t],
                                                          n_simplices,
                                                          nodes[t],
                                                          is_in_file,
                                                          entity_tag);
                  AssertThrow(
                    types[t] == 34 ||
                      std::count(is_in_file.begin(), is_in_file.end(), 0) == 0,
                    ExcMessage("The file does not have the tetrahedra "
                               "of all polyhedra."));
                  break;
                }

              default:
                AssertThrow(false,
                            ExcMessage("Elements with the Gmsh type " +
                                       std::to_string(types[t]) +
                                       " are not supported."));
            }

          auto node = nodes[t].begin();
          for (std::size_t i = 0; i < tags[t].size(); ++i)
            {
              std::vector<CellData<dim>> &simplices = elements[tags[t][i]];
              simplices.assign(n_simplices[i], CellData<dim>(dim + 1));
              for (CellData<dim> &simplex : simplices)
                for (unsigned int &vertex : simplex.vertices)
                  vertex = *node++;
            }
        }
      return elements;
    }
  } // namespace



  template <int dim>
  std::vector<types::material_id>
  read_msh(const std::string &file_name, Triangulation<dim> &triangulation)
  {
    // Gmsh is already running if deal.II is configured with it.
    const bool gmsh_was_running = gmsh::isInitialized();
    if (!gmsh_was_running)
      gmsh::initialize(0, nullptr, false);
    const ScopeExit clean_up([gmsh_was_running]() {
      gmsh::clear();
      if (!gmsh_was_running)
        gmsh::finalize();
    });
    gmsh::option::setNumber("General.Verbosity", 2); // errors and warnings
    gmsh::clear();
    gmsh::open(file_name);

    // Take the tags of the nodes as indices. Those that are not in use are
    // removed below.
    std::size_t max_node_tag;
    gmsh::model::mesh::getMaxNodeTag(max_node_tag);
    std::vector<Point<dim>>  vertices(max_node_tag + 1);
    std::vector<std::size_t> node_tags;
    std::vector<double>      coordinates, parametric_coordinates;
    gmsh::model::mesh::getNodes(node_tags, coordinates, parametric_coordinates);
    for (std::size_t i = 0; i < node_tags.size(); ++i)
      {
        for (unsigned int d = 0; d < dim; ++d)
          vertices[node_tags[i]][d] = coordinates[3 * i + d];
        AssertThrow(dim == 3 || std::abs(coordinates[3 * i + 2]) < 1e-10,
                    ExcMessage("The mesh is not in the plane z = 0."));
      }

    std::vector<CellData<dim>>      cells;
    SubCellData                     boundary;
    std::vector<types::material_id> physical_ids;

    gmsh::vectorpair entities;
    gmsh::model::getEntities(entities);
    for (const auto &[entity_dim, entity_tag] : entities)
      {
        // The tag is negative if the group has the entity in reversed
        // orientation.
        std::vector<int> physical_tags;
        gmsh::model::getPhysicalGroupsForEntity(entity_dim,
                                                entity_tag,
                                                physical_tags);
        const unsigned int physical_id =
          physical_tags.empty() ? 0 : std::abs(physical_tags[0]);

        if (entity_dim == dim)
          for (auto &[tag, polytope] : get_elements<dim>(entity_tag))
            {
              for (CellData<dim> &cell : polytope)
                {
                  cell.material_id = physical_ids.size();
                  cells.push_back(cell);
                }
              physical_ids.push_back(physical_id);
            }
        else if (entity_dim == dim - 1)
          for (auto &[tag, polytope] : get_elements<dim - 1>(entity_tag))
            for (CellData<dim - 1> &face : polytope)
              {
                // Add 1 for now: 0 is for the faces that are not in the file.
                face.boundary_id = physical_id + 1;
                if constexpr (dim == 2)
                  boundary.boundary_lines.push_back(face);
                else
                  boundary.boundary_quads.push_back(face);
              }
      }
    AssertThrow(!cells.empty(),
                ExcMessage("There are no " + std::to_string(dim) +
                           "D elements in " + file_name +
                           ". If a mesh has physical groups, Gmsh only saves "
                           "the elements in these groups."));

    GridTools::delete_unused_vertices(vertices, cells, boundary);
    GridTools::invert_cells_with_negative_measure(vertices, cells);
    triangulation.create_triangulation(vertices, cells, boundary);

#ifdef AGGLO_DEBUG
    for (const auto &cell : triangulation.active_cell_iterators())
      {
        AssertThrow(cell->measure() > 0,
                    ExcMessage("There is a degenerate simplex at " +
                               Patterns::Tools::to_string(cell->center()) +
                               "."));
        for (const auto &face : cell->face_iterators())
          if (face->at_boundary())
            {
              AssertThrow(face->boundary_id() > 0,
                          ExcMessage(
                            "The background mesh has a boundary face at " +
                            Patterns::Tools::to_string(face->center()) +
                            " that is not in the file. Either the polytopes do "
                            "not fit together there, or the file does not have "
                            "the whole boundary of the domain. If a mesh has "
                            "physical groups, Gmsh only saves the elements in "
                            "these groups."));
              face->set_boundary_id(face->boundary_id() - 1);
            }
      }
#endif

    return physical_ids;
  }



#ifndef DOXYGEN
  template std::vector<types::material_id>
  read_msh(const std::string &, Triangulation<2> &);
  template std::vector<types::material_id>
  read_msh(const std::string &, Triangulation<3> &);
#endif
} // namespace dealii::GmshPolytopalIO
