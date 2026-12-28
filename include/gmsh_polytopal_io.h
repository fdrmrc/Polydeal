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

#  include <gmsh.h>

#  include <map>
#  include <string>
#  include <vector>

template <int, int>
class AgglomerationHandler;

/**
 * Import of the polygonal and polyhedral meshes that Gmsh 5 and newer store in
 * MSH 4.2 files.
 *
 * Gmsh decomposes each polytope into simplices. The simplices of all the
 * polytopes become the background mesh, and those of each polytope are
 * agglomerated again:
 * @code
 *   Triangulation<dim> tria;
 *   GmshPolytopalIO::read_msh("mesh.msh", tria);
 *
 *   const MappingFE<dim>      mapping(FE_SimplexP<dim>(1));
 *   GridTools::Cache<dim>     cached_tria(tria, mapping);
 *   AgglomerationHandler<dim> ah(cached_tria);
 *   GmshPolytopalIO::define_agglomerates(ah);
 * @endcode
 * Include agglomeration_handler.h to call define_agglomerates().
 */
namespace dealii::GmshPolytopalIO
{
  /**
   * Read a mesh with the API of Gmsh, like GridIn::read_msh(), but with
   * polygons in 2D and polyhedra in 3D. The empty @p triangulation is filled
   * with their simplices.
   *
   * The material id of a cell is the index of its polytope. The boundary id of
   * a face is the tag of its physical curve (surface in 3D), or 0 if it has
   * none. The function returns the tags of the physical surfaces (volumes in
   * 3D) of the polytopes, again with 0 for none.
   *
   * Ordinary triangles and tetrahedra are polytopes with one cell. Convex
   * quadrilaterals are cut into two triangles. Hexahedra, prisms and pyramids
   * are not supported, since Gmsh has no simplices for them.
   *
   * The file must have the tetrahedra of the polyhedra, as the meshes made by
   * the plugins DualMesh and NonConformalRefinement do: those that Gmsh
   * computes otherwise do not fit together. It must also have the elements on
   * the whole boundary of the domain. An exception is thrown if the background
   * mesh has other boundary faces than these, because then a polytope is
   * missing, or the neighbors at a face do not cut it in the same way.
   *
   * Compare the volume of the background mesh with that of your domain: it is
   * larger if the simplices of a polytope overlap.
   *
   * @note Like GridIn::read_msh(), this function removes everything that is
   * open in Gmsh, and it does not accept curves (surfaces in 3D) inside of the
   * domain.
   */
  template <int dim>
  std::vector<types::material_id>
  read_msh(const std::string &file_name, Triangulation<dim> &triangulation);



  /**
   * Define one agglomerate for each polytope of a mesh from read_msh(). The
   * cells of a polytope are those with the same material id, which are still
   * known after refining the mesh globally, or after distributing it with
   * parallel::fullydistributed::Triangulation. An exception is thrown if the
   * cells of a polytope are on several processes.
   */
  template <int dim>
  void
  define_agglomerates(AgglomerationHandler<dim, dim> &agglomeration_handler)
  {
    const Triangulation<dim> &triangulation =
      agglomeration_handler.get_triangulation();

    std::map<types::material_id,
             std::vector<typename Triangulation<dim>::active_cell_iterator>>
      polytopes;
    for (const auto &cell : triangulation.active_cell_iterators())
      if (cell->is_locally_owned())
        polytopes[cell->material_id()].push_back(cell);
    for (const auto &[id, cells] : polytopes)
      agglomeration_handler.define_agglomerate(cells);

#  ifdef AGGLO_DEBUG
    const MPI_Comm     communicator = triangulation.get_mpi_communicator();
    const unsigned int n_agglomerates =
      Utilities::MPI::sum(agglomeration_handler.n_agglomerates(), communicator);
    const unsigned int n_polytopes =
      1 + Utilities::MPI::max(polytopes.empty() ? 0 : polytopes.rbegin()->first,
                              communicator);
    Assert(n_agglomerates == n_polytopes,
           ExcMessage("There are " + std::to_string(n_agglomerates) +
                      " agglomerates for " + std::to_string(n_polytopes) +
                      " polytopes."));
#  endif
  }
} // namespace dealii::GmshPolytopalIO

#endif

#endif
