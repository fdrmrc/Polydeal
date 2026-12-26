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
     * Return the vertices of a cell or a face of deal.II in the order of VTK.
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
     * Merge the faces of a polyhedron that are in the same plane. They must be
     * counterclockwise if seen from outside. Only the corners remain: with
     * vertices in the middle of its edges, VTK can fail to slice a polyhedron.
     */
    inline std::vector<Polygon>
    merge_faces(const std::vector<Polygon>  &faces,
                const std::vector<Point<3>> &vertices)
    {
      // Neighboring faces with the same normal vector are in the same plane.
      std::vector<std::pair<Tensor<1, 3>, std::vector<Polygon>>> planes;
      for (const Polygon &face : faces)
        {
          Tensor<1, 3> normal = get_area_vector(face, vertices);
          normal /= normal.norm();
          const auto plane =
            std::find_if(planes.begin(),
                         planes.end(),
                         [&normal](const auto &plane) {
                           return (plane.first - normal).norm() < 1e-3;
                         });
          if (plane == planes.end())
            planes.push_back({normal, {face}});
          else
            plane->second.push_back(face);
        }

      std::vector<Polygon> merged_faces;
      for (const auto &[normal, polygons] : planes)
        for (const Polygon &polygon : merge_polygons(polygons, vertices))
          merged_faces.push_back(polygon);

      // At a corner, the boundary of at least one face changes its direction.
      std::set<unsigned int> corners;
      for (const Polygon &face : merged_faces)
        for (unsigned int i = 0, n = face.size(); i < n; ++i)
          {
            const unsigned int v = face[(i + 1) % n];
            const Tensor<1, 3> a = vertices[v] - vertices[face[i]];
            const Tensor<1, 3> b = vertices[face[(i + 2) % n]] - vertices[v];
            if ((a / a.norm() - b / b.norm()).norm() > 1e-3)
              corners.insert(v);
          }
      for (Polygon &face : merged_faces)
        face.erase(std::remove_if(face.begin(),
                                  face.end(),
                                  [&corners](const unsigned int v) {
                                    return corners.count(v) == 0;
                                  }),
                   face.end());
      return merged_faces;
    }



    /**
     * Return whether these faces form a single closed shell without tunnels, as
     * VTK expects it from a polyhedron: each edge belongs to exactly two faces,
     * Euler's formula V - E + F = 2 holds, and all faces are connected through
     * edges. Without the last condition, two shells that touch at two vertices
     * would be accepted, since V - E + F = 2 + 2 - 2 for them.
     */
    inline bool
    is_single_closed_shell(const std::vector<Polygon> &faces)
    {
      std::set<unsigned int> vertices;
      std::map<std::pair<unsigned int, unsigned int>, std::vector<unsigned int>>
        edges; // with the faces they belong to
      for (unsigned int f = 0; f < faces.size(); ++f)
        for (unsigned int i = 0, n = faces[f].size(); i < n; ++i)
          {
            vertices.insert(faces[f][i]);
            edges[std::minmax(faces[f][i], faces[f][(i + 1) % n])].push_back(f);
          }

      for (const auto &[edge, f] : edges)
        if (f.size() != 2)
          return false;
      if (vertices.size() + faces.size() != edges.size() + 2)
        return false;

      // Start at the first face, and go across the edges until there is no new
      // face.
      std::vector<bool> reached(faces.size(), false);
      reached[0] = true;
      for (bool found_new_face = true; found_new_face;)
        {
          found_new_face = false;
          for (const auto &[edge, f] : edges)
            if (reached[f[0]] != reached[f[1]])
              {
                reached[f[0]]  = true;
                reached[f[1]]  = true;
                found_new_face = true;
              }
        }
      return std::find(reached.begin(), reached.end(), false) == reached.end();
    }



    /**
     * Return whether these faces form a convex polyhedron: there are at least
     * four of them, and no vertex is outside of the plane of a face, up to the
     * tolerance of merge_faces(). They must be counterclockwise if seen from
     * outside.
     */
    inline bool
    is_convex(const std::vector<Polygon>  &faces,
              const std::vector<Point<3>> &vertices)
    {
      for (const Polygon &face : faces)
        {
          const Tensor<1, 3> normal = get_area_vector(face, vertices);
          for (const Polygon &other_face : faces)
            for (const unsigned int v : other_face)
              {
                const Tensor<1, 3> x = vertices[v] - vertices[face[0]];
                if (x * normal > 1e-3 * x.norm() * normal.norm())
                  return false;
              }
        }
      return faces.size() >= 4;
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
   * vector @p names has the name of each component of the solution. Components
   * with the same name are written as one vector: {"u", "u", "p"} gives a
   * vector "u" and a scalar "p". The index of the polytope is stored as
   * "polytope_id". In parallel, each process writes the polytopes it owns, with
   * its own indices, and needs a @p filename of its own.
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
   * - VTK expects a polyhedron to be a single closed shell without tunnels, in
   *   which each edge belongs to two faces. If a polytope in 3D is not like
   *   this, its background cells are written instead. Hanging nodes on its
   *   edges also trigger this, which is safe.
   * - A convex polytope in 3D is written with its real faces and corners. For
   *   other ones, "Surface With Edges" shows the faces of the background cells,
   *   since VTK would fail to slice many of them after merging these faces.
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
    // Components with the same name are those of one vector. VTK wants three
    // components for it, also in 2D.
    std::map<std::string, std::vector<unsigned int>> fields;
    for (unsigned int c = 0; c < names.size(); ++c)
      fields[names[c]].push_back(c);
    for (const auto &[name, components] : fields)
      {
        vtkNew<vtkDoubleArray> values;
        values->SetName(name.c_str());
        values->SetNumberOfComponents(
          components.size() == 2 ? 3 : components.size());
        grid->GetPointData()->AddArray(values);
      }
    vtkNew<vtkIntArray> polytope_ids;
    polytope_ids->SetName("polytope_id");
    grid->GetCellData()->AddArray(polytope_ids);

    const std::vector<Point<dim>> &vertices =
      agglomeration_handler.get_triangulation().get_vertices();
    const auto &interfaces = agglomeration_handler.get_interface();
    for (const auto &polytope : agglomeration_handler.polytope_iterators())
      if (polytope->is_locally_owned())
        {
          // The polytope itself in 2D, and its faces in 3D.
          std::vector<internal::Polygon> polygons;
          // The types of the VTK cells with these vertices. Without types, the
          // polygons are the faces of a single polyhedron.
          std::vector<int> cell_types;
          if constexpr (dim == 2)
            {
              for (const auto &cell : polytope->get_agglomerate())
                polygons.push_back(internal::get_polygon(cell));
              polygons = internal::merge_polygons(polygons, vertices);
              cell_types.assign(polygons.size(), VTK_POLYGON);
            }
          else
            {
              for (unsigned int f = 0; f < polytope->n_faces(); ++f)
                {
                  // The boundary of the domain is stored as the interface of a
                  // polytope with itself.
                  const CellId neighbor = polytope->at_boundary(f) ?
                                            polytope->id() :
                                            polytope->neighbor(f)->id();
                  for (const auto &[cell, i] :
                       interfaces.at({polytope->id(), neighbor}))
                    {
                      // Make it counterclockwise if seen from outside. Keep the
                      // first vertex: both neighbors then draw a warped face
                      // with the same diagonal.
                      const auto        face    = cell->face(i);
                      internal::Polygon polygon = internal::get_polygon(face);
                      if (internal::get_area_vector(polygon, vertices) *
                            (face->center() - cell->center()) <
                          0)
                        std::reverse(polygon.begin() + 1, polygon.end());
                      polygons.push_back(polygon);
                    }
                }

              // If VTK cannot treat it as a polyhedron, write the background
              // cells. Check the faces before merging, which can hide an edge
              // where the polytope touches itself.
              if (!internal::is_single_closed_shell(polygons))
                {
                  polygons.clear();
                  for (const auto &cell : polytope->get_agglomerate())
                    {
                      polygons.push_back(internal::get_polygon(cell));
                      cell_types.push_back(
                        cell->reference_cell().vtk_linear_type());
                    }
                }
              else
                {
                  // VTK triangulates the faces, and fails to slice a polyhedron
                  // if two of them get the same diagonal. After merging, this
                  // cannot happen if it is convex.
                  const std::vector<internal::Polygon> merged_faces =
                    internal::merge_faces(polygons, vertices);
                  if (internal::is_convex(merged_faces, vertices))
                    polygons = merged_faces;
                }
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
                  for (const auto &[name, components] : fields)
                    {
                      vtkDataArray *values =
                        grid->GetPointData()->GetArray(name.c_str());
                      std::vector<double> value(
                        values->GetNumberOfComponents());
                      for (unsigned int c = 0; c < components.size(); ++c)
                        for (unsigned int i = 0; i < dof_indices.size(); ++i)
                          value[c] += solution(dof_indices[i]) *
                                      fe.shape_value_component(i,
                                                               unit_point,
                                                               components[c]);
                      values->InsertNextTuple(value.data());
                    }
                }

          // Add the cells. VTK describes a polyhedron by the number of its
          // faces, followed by the number of points and the points of each
          // face, and any other cell by its points.
          vtkNew<vtkIdList> cell;
          for (unsigned int i = 0; i < cell_types.size(); ++i)
            {
              cell->Reset();
              for (const unsigned int v : polygons[i])
                cell->InsertNextId(point_ids.at(v));
              grid->InsertNextCell(cell_types[i], cell);
              polytope_ids->InsertNextValue(polytope->index());
            }
          if (cell_types.empty())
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
