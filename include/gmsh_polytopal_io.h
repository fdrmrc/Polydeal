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


#ifndef gmsh_polytopal_io_h
#define gmsh_polytopal_io_h

#include <deal.II/base/config.h>

// Only available if polyDEAL is configured with POLYDEAL_WITH_GMSH. Projects
// with their own build system have to define this macro themselves.
#ifdef POLYDEAL_WITH_GMSH

#  include <deal.II/base/mpi.h>

#  include <deal.II/grid/tria.h>

#  include <cmath>
#  include <cstddef>
#  include <string>
#  include <vector>

template <int, int>
class AgglomerationHandler;

/**
 * Import of the polygonal meshes that Gmsh 5 and newer store in MSH 4.2 files.
 *
 * Gmsh describes a polytope by its boundary and by a decomposition into
 * simplices. The simplices of all the polytopes become the background mesh, and
 * the background cells of each polytope are agglomerated again:
 * @code
 *   Triangulation<2> tria;
 *   const auto       polytopes = GmshPolytopalIO::read_msh("mesh.msh", tria);
 *
 *   const MappingFE<2>      mapping(FE_SimplexP<2>(1));
 *   GridTools::Cache<2>     cached_tria(tria, mapping);
 *   AgglomerationHandler<2> ah(cached_tria);
 *   GmshPolytopalIO::define_agglomerates(polytopes, ah);
 * @endcode
 * Include agglomeration_handler.h to call define_agglomerates().
 */
namespace dealii::GmshPolytopalIO
{
  /**
   * Description of the polytopes of a mesh. The vectors have one entry per
   * polytope. The position of a polytope in them is its id: it is the material
   * id of its background cells, and its index in an AgglomerationHandler filled
   * by define_agglomerates() on a serial Triangulation.
   */
  struct PolytopeData
  {
    /**
     * Number of polytopes.
     */
    unsigned int
    n_polytopes() const
    {
      return element_tags.size();
    }

    /**
     * Tags of the polytopes in the Gmsh file, in increasing order.
     */
    std::vector<std::size_t> element_tags;

    /**
     * Physical surfaces (physical volumes in 3D) of the polytopes, 0 for those
     * that belong to none.
     */
    std::vector<unsigned int> physical_ids;

    /**
     * Areas (volumes in 3D) of the polytopes, computed from their boundaries
     * only, that is, without using the simplices.
     */
    std::vector<double> measures;

    /**
     * Area (volume in 3D) of the domain, computed from its boundary only. If
     * you know the correct value, compare it with this one: a polytope that is
     * missing in the file looks like a hole in the domain.
     */
    double domain_measure = 0.;

    /**
     * Smallest determinant of the Jacobian over all the background cells. In 2D
     * this is twice the area of the smallest triangle.
     */
    double min_jacobian = 0.;

    /**
     * Number of polygons (polyhedra in 3D) without simplices in the file. Gmsh
     * has computed their simplices, by ear clipping in 2D.
     */
    unsigned int n_computed_decompositions = 0;

    /**
     * Number of boundary faces outside every physical curve (physical surface
     * in 3D). Their boundary id is 0.
     */
    unsigned int n_boundary_faces_without_id = 0;
  };



  /**
   * Read the mesh in @p file_name with the API of Gmsh, and fill the empty
   * @p triangulation with the simplices of all its polytopes.
   *
   * Ordinary triangles are polytopes made of one background cell. Ordinary
   * quadrilaterals are polytopes made of two: Gmsh has no decomposition for
   * them, so they are cut along the diagonal that gives the larger smallest
   * triangle.
   *
   * The material id of a background cell is the id of its polytope. The
   * boundary id of a boundary face is the tag of its physical curve, or 0 if it
   * has none. Physical curves inside the domain are ignored.
   *
   * An exception is thrown, in release mode as well, if
   *  - the file is not a MSH file;
   *  - Gmsh gives an error or a warning when it reads the file, for example
   *    because it leaves out elements with a tag that is already in use;
   *  - the mesh is not in a plane z = constant;
   *  - there are no 2D elements, for example because the mesh has physical
   *    curves but no physical surface: if there are physical groups, Gmsh only
   *    saves the elements in them;
   *  - there are 3D elements, or 2D elements other than polygons, triangles of
   *    first order and quadrilaterals of first order;
   *  - the simplices of a polytope do not have the same boundary edges as the
   *    polytope. If they are not in the file, this also happens for polygons
   *    with some very short edges, for which the ear clipping of Gmsh fails;
   *  - a background cell is inverted or degenerate;
   *  - polytopes overlap;
   *  - polytopes touch without sharing an edge, because a hanging node is
   *    missing in the node list of one of them, or because there are several
   *    nodes at the same position. Nodes count as being on an edge if their
   *    distance from it is less than 1e-8 times its length;
   *  - a line of a physical curve is not an edge of a polytope, or not of first
   *    order;
   *  - a curve or a surface belongs to several physical groups.
   *
   * Thin background cells are accepted, see PolytopeData::min_jacobian, unless
   * an edge at the boundary of the domain is shorter than 1e-8 times the edge
   * next to it. However, in debug mode, MappingFE throws an exception if the
   * determinant of the Jacobian is less than about 1e-12 times the squared
   * diameter of the cell. Voronoi meshes made from structured triangulations
   * may have such cells.
   *
   * @note If your program uses Gmsh itself, its current model, its views and
   * its options for messages are kept. But reading a file changes the default
   * mesh size of Gmsh, and Gmsh forgets the surfaces that were made with
   * gmsh::model::geo::addGeometry(). Gmsh also applies the options in the files
   * mesh.msh.opt and mesh.msh.vis, if they exist next to the file mesh.msh.
   * Options for View[0] in them change the first view of your program.
   *
   * @note Only implemented for dim = 2.
   */
  template <int dim>
  PolytopeData
  read_msh(const std::string &file_name, Triangulation<dim> &triangulation);



  /**
   * Define one agglomerate for each of the @p polytopes, in the order of their
   * ids. The background cells are recognized by the material ids that
   * read_msh() has set. This also works after refining the background mesh
   * globally, with an AgglomerationHandler created after that. Since
   * TriangulationDescription keeps material ids, it also works on a
   * parallel::fullydistributed::Triangulation created from the background mesh,
   * as long as each polytope is owned by a single process, and each process
   * owns a polytope.
   *
   * An exception is thrown, in release mode as well, if a process owns no
   * polytope, if the number of agglomerates is not the number of polytopes, if
   * an agglomerate does not have the area (volume in 3D) of its polytope, or if
   * they do not fill the domain.
   */
  template <int dim>
  void
  define_agglomerates(const PolytopeData             &polytopes,
                      AgglomerationHandler<dim, dim> &agglomeration_handler)
  {
    const Triangulation<dim> &triangulation =
      agglomeration_handler.get_triangulation();
    const MPI_Comm communicator = triangulation.get_mpi_communicator();

    std::vector<std::vector<typename Triangulation<dim>::active_cell_iterator>>
      cells_of_polytope(polytopes.n_polytopes());
    for (const auto &cell : triangulation.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          AssertThrow(cell->material_id() < polytopes.n_polytopes(),
                      ExcMessage("The material id of a cell is not the id of a "
                                 "polytope."));
          cells_of_polytope[cell->material_id()].push_back(cell);
        }
    for (const auto &cells : cells_of_polytope)
      if (!cells.empty())
        agglomeration_handler.define_agglomerate(cells);

    const unsigned int n_agglomerates =
      Utilities::MPI::sum(agglomeration_handler.n_agglomerates(), communicator);
    AssertThrow(n_agglomerates == polytopes.n_polytopes(),
                ExcMessage("There are " + std::to_string(n_agglomerates) +
                           " agglomerates for " +
                           std::to_string(polytopes.n_polytopes()) +
                           " polytopes."));
    AssertThrow(Utilities::MPI::min(agglomeration_handler.n_agglomerates(),
                                    communicator) > 0,
                ExcMessage("Each process must own at least one polytope."));

    double domain_measure = 0, domain_tolerance = 0;
#  ifdef AGGLO_DEBUG
    for (const auto &polytope : agglomeration_handler.polytope_iterators())
      if (polytope->is_locally_owned())
        {
          const auto cells   = polytope->get_agglomerate();
          double     measure = 0;
          for (const auto &cell : cells)
            measure += cell->measure();

          // Vertices created by refining the mesh have a round-off error that
          // is proportional to their distance from the origin.
          const auto corners =
            polytope->get_bounding_box().get_boundary_points();
          const double diameter  = corners.first.distance(corners.second);
          const double tolerance = 1e-12 * std::pow(diameter, dim - 1) *
                                   (diameter + corners.first.norm());
          const types::material_id id = cells[0]->material_id();
          AssertThrow(std::abs(measure - polytopes.measures[id]) <= tolerance,
                      ExcMessage("The agglomerate for element " +
                                 std::to_string(polytopes.element_tags[id]) +
                                 " does not have the measure of the element."));
          domain_measure += measure;
          domain_tolerance += tolerance;
        }
    domain_measure   = Utilities::MPI::sum(domain_measure, communicator);
    domain_tolerance = Utilities::MPI::sum(domain_tolerance, communicator);
    AssertThrow(std::abs(domain_measure - polytopes.domain_measure) <=
                  domain_tolerance,
                ExcMessage("The agglomerates do not fill the domain."));
#  endif
  }
} // namespace dealii::GmshPolytopalIO

#endif

#endif
