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


#ifndef poly_data_out_h
#define poly_data_out_h

#include <deal.II/base/config.h>

// Only available if deal.II is configured with VTK.
#ifdef DEAL_II_WITH_VTK

#  include <deal.II/base/exceptions.h>
#  include <deal.II/base/point.h>
#  include <deal.II/base/tensor.h>

#  include <deal.II/fe/fe.h>

#  include <deal.II/grid/tria.h>

#  include <agglomeration_handler.h>
#  include <vtkCellData.h>
#  include <vtkDoubleArray.h>
#  include <vtkIdList.h>
#  include <vtkIntArray.h>
#  include <vtkNew.h>
#  include <vtkPointData.h>
#  include <vtkPoints.h>
#  include <vtkUnstructuredGrid.h>
#  include <vtkUnstructuredGridWriter.h>

#  include <algorithm>
#  include <map>
#  include <set>
#  include <string>
#  include <utility>
#  include <vector>

namespace dealii::PolyUtils
{
  namespace internal
  {
    /**
     * The vertex indices of a polygon in the order that VTK expects: one after
     * the other along the boundary.
     */
    using Polygon = std::vector<unsigned int>;



    /**
     * Return a cell (in 2D) or a face (in 3D) of deal.II as a polygon.
     */
    template <typename Iterator>
    Polygon
    get_polygon(const Iterator &cell_or_face)
    {
      Polygon polygon;
      for (const unsigned int v : cell_or_face->vertex_indices())
        polygon.push_back(cell_or_face->vertex_index(
          cell_or_face->reference_cell().vtk_vertex_to_deal_vertex(v)));
      return polygon;
    }



    /**
     * Return the normal vector of a polygon, with the area of the polygon as
     * its length. Seen from its tip, the vertices are counterclockwise.
     */
    template <int dim>
    Tensor<1, 3>
    get_area_vector(const Polygon                 &polygon,
                    const std::vector<Point<dim>> &vertices)
    {
      Tensor<1, 3> area;
      for (unsigned int i = 2; i < polygon.size(); ++i)
        {
          // Two edges of the triangle {0, i - 1, i}, with z = 0 in 2D.
          Tensor<1, 3> a, b;
          for (unsigned int d = 0; d < dim; ++d)
            {
              a[d] = vertices[polygon[i - 1]][d] - vertices[polygon[0]][d];
              b[d] = vertices[polygon[i]][d] - vertices[polygon[0]][d];
            }
          area += 0.5 * cross_product_3d(a, b);
        }
      return area;
    }



    /**
     * Merge polygons of the same plane and orientation. The result is one
     * polygon for each part that is connected through edges. A polygon of VTK
     * cannot have holes: if there is one, the polygons are returned as they
     * are.
     */
    template <int dim>
    std::vector<Polygon>
    merge_polygons(const std::vector<Polygon>    &polygons,
                   const std::vector<Point<dim>> &vertices)
    {
      // For each edge, store the one that follows it in the same polygon.
      using Edge = std::pair<unsigned int, unsigned int>;
      std::map<Edge, Edge> next_edge;
      for (const Polygon &p : polygons)
        for (unsigned int i = 0, n = p.size(); i < n; ++i)
          {
            const Edge edge(p[i], p[(i + 1) % n]);
            const Edge next(p[(i + 1) % n], p[(i + 2) % n]);
            if (next_edge.insert({edge, next}).second == false)
              return polygons; // they overlap, or their orientation differs
          }

      // Two neighbors go along their common edge in opposite directions. The
      // edges without a counterpart are those of the boundary.
      std::set<Edge> boundary_edges;
      for (const auto &[edge, next] : next_edge)
        if (next_edge.count({edge.second, edge.first}) == 0)
          boundary_edges.insert(edge);

      // Follow the boundary of each part until it is closed. At each vertex,
      // turn around it from neighbor to neighbor until the boundary is reached
      // again.
      std::vector<Polygon> merged_polygons;
      while (!boundary_edges.empty())
        {
          Polygon boundary;
          Edge    edge = *boundary_edges.begin();
          while (boundary_edges.erase(edge) > 0)
            {
              boundary.push_back(edge.first);
              edge = next_edge.at(edge);
              while (next_edge.count({edge.second, edge.first}) > 0)
                edge = next_edge.at({edge.second, edge.first});
            }

          // The boundary of a hole has the opposite orientation.
          if (get_area_vector(boundary, vertices) *
                get_area_vector(polygons[0], vertices) <
              0)
            return polygons;
          merged_polygons.push_back(boundary);
        }
      return merged_polygons;
    }



    /**
     * Return the faces that a polyhedron has in common with one of its
     * neighbors (or with the boundary of the domain). The interface is given by
     * cells of the polyhedron and the numbers of their faces. Those in the same
     * plane become one polygon, which is counterclockwise if seen from outside.
     */
    inline std::vector<Polygon>
    merge_faces(
      const std::vector<std::pair<Triangulation<3>::active_cell_iterator,
                                  unsigned int>> &interface,
      const std::vector<Point<3>>                &vertices)
    {
      // Neighbors with the same normal vector are in the same plane.
      std::vector<std::pair<Tensor<1, 3>, std::vector<Polygon>>> planes;
      for (const auto &[cell, f] : interface)
        {
          const auto   face    = cell->face(f);
          Polygon      polygon = get_polygon(face);
          Tensor<1, 3> normal  = get_area_vector(polygon, vertices);
          normal /= normal.norm();
          if (normal * (face->center() - cell->center()) < 0)
            {
              normal *= -1;
              std::reverse(polygon.begin(), polygon.end());
            }

          const auto plane =
            std::find_if(planes.begin(),
                         planes.end(),
                         [&normal](const auto &plane) {
                           return (plane.first - normal).norm() < 1e-3;
                         });
          if (plane == planes.end())
            planes.push_back({normal, {polygon}});
          else
            plane->second.push_back(polygon);
        }

      std::vector<Polygon> faces;
      for (const auto &[normal, polygons] : planes)
        for (const Polygon &polygon : merge_polygons(polygons, vertices))
          faces.push_back(polygon);
      return faces;
    }
  } // namespace internal



  /**
   * Write the polytopes and a solution on them to a VTK file, for example to
   * look at them in ParaView. This is DataOut::write_vtk() for polytopes: each
   * one becomes a single cell of the type VTK_POLYGON in 2D or VTK_POLYHEDRON
   * in 3D, without the background cells it consists of.
   *
   * The @p solution is evaluated at the vertices of each polytope. Neighbors do
   * not share these points, so that one can see the jumps between them. The
   * vector @p names has the name of each component of the solution. The index of
   * the polytope is stored as "polytope_id". In parallel, each process writes
   * the polytopes it owns, with its own indices, and needs a @p filename of its
   * own.
   *
   * What one sees in ParaView:
   * - The values are interpolated linearly between the vertices, which is exact
   *   for linear polynomials. For higher degrees, use
   *   interpolate_to_fine_grid() and DataOut to see the solution inside of
   *   large polytopes.
   * - Only convex polygons are drawn correctly by default. For other ones,
   *   switch on "Triangulate" in the advanced display properties.
   * - A polytope in 2D that consists of several parts without a common edge
   *   becomes one polygon for each part. VTK has no polygons with holes: the
   *   background cells of such a polytope are written instead.
   *
   * @note The @p filename should end in .vtk, since this function uses the
   * legacy format of VTK. The format of .vtu files with polyhedra has changed
   * in VTK 9.4, and older versions of ParaView show nothing if they open one.
   */
  template <int dim, typename VectorType>
  void
  write_vtk(const AgglomerationHandler<dim> &agglomeration_handler,
            const VectorType                &solution,
            const std::vector<std::string>  &names,
            const std::string               &filename)
  {
    static_assert(dim == 2 || dim == 3);

    vtkNew<vtkUnstructuredGrid> grid;
    vtkNew<vtkPoints>           points;
    points->SetDataTypeToDouble();
    grid->SetPoints(points);
    for (const std::string &name : names)
      {
        vtkNew<vtkDoubleArray> values;
        values->SetName(name.c_str());
        grid->GetPointData()->AddArray(values);
      }
    vtkNew<vtkIntArray> polytope_ids;
    polytope_ids->SetName("polytope_id");
    grid->GetCellData()->AddArray(polytope_ids);

    const std::vector<Point<dim>> &vertices =
      agglomeration_handler.get_triangulation().get_vertices();
    const auto interfaces = agglomeration_handler.get_interface();
    for (const auto &polytope : agglomeration_handler.polytope_iterators())
      if (polytope->is_locally_owned())
        {
          // The polytope itself in 2D, and its faces in 3D.
          std::vector<internal::Polygon> polygons;
          if constexpr (dim == 2)
            {
              for (const auto &cell : polytope->get_agglomerate())
                polygons.push_back(internal::get_polygon(cell));
              polygons = internal::merge_polygons(polygons, vertices);
            }
          else
            for (unsigned int f = 0; f < polytope->n_faces(); ++f)
              {
                // The boundary of the domain is stored as the interface of a
                // polytope with itself.
                const CellId neighbor = polytope->at_boundary(f) ?
                                          polytope->id() :
                                          polytope->neighbor(f)->id();
                for (const auto &face : internal::merge_faces(
                       interfaces.at({polytope->id(), neighbor}), vertices))
                  polygons.push_back(face);
              }

          // Add the vertices and the values of the solution there.
          const FiniteElement<dim> &fe = polytope->get_fe();
          AssertDimension(names.size(), fe.n_components());
          std::vector<types::global_dof_index> dof_indices(
            fe.n_dofs_per_cell());
          polytope->get_dof_indices(dof_indices);
          std::map<unsigned int, vtkIdType> point_ids;
          for (const auto &polygon : polygons)
            for (const unsigned int v : polygon)
              if (point_ids.count(v) == 0)
                {
                  const Point<dim> &vertex = vertices[v];
                  point_ids[v] =
                    points->InsertNextPoint(vertex[0],
                                            vertex[1],
                                            dim == 3 ? vertex[dim - 1] : 0.);

                  const Point<dim> unit_point =
                    polytope->get_bounding_box().real_to_unit(vertex);
                  for (unsigned int c = 0; c < names.size(); ++c)
                    {
                      double value = 0.;
                      for (unsigned int i = 0; i < dof_indices.size(); ++i)
                        value += solution(dof_indices[i]) *
                                 fe.shape_value_component(i, unit_point, c);
                      grid->GetPointData()->GetArray(c)->InsertNextTuple1(
                        value);
                    }
                }

          // Add the cell. VTK describes a polygon by its points, and a
          // polyhedron by the number of its faces, followed by the number of
          // points and the points of each face.
          vtkNew<vtkIdList> cell;
          if constexpr (dim == 2)
            for (const auto &polygon : polygons)
              {
                cell->Reset();
                for (const unsigned int v : polygon)
                  cell->InsertNextId(point_ids.at(v));
                grid->InsertNextCell(VTK_POLYGON, cell);
                polytope_ids->InsertNextValue(polytope->index());
              }
          else
            {
              cell->InsertNextId(polygons.size());
              for (const auto &polygon : polygons)
                {
                  cell->InsertNextId(polygon.size());
                  for (const unsigned int v : polygon)
                    cell->InsertNextId(point_ids.at(v));
                }
              grid->InsertNextCell(VTK_POLYHEDRON, cell);
              polytope_ids->InsertNextValue(polytope->index());
            }
        }

    vtkNew<vtkUnstructuredGridWriter> writer;
    writer->SetFileName(filename.c_str());
    writer->SetInputData(grid);
    writer->SetFileTypeToBinary();
    AssertThrow(writer->Write() == 1, ExcFileNotOpen(filename));
  }
} // namespace dealii::PolyUtils

#endif

#endif
