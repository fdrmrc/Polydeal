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
#  include <deal.II/base/mpi.h>
#  include <deal.II/base/point.h>
#  include <deal.II/base/tensor.h>
#  include <deal.II/base/types.h>
#  include <deal.II/base/utilities.h>

#  include <deal.II/fe/fe.h>

#  include <deal.II/grid/tria.h>

#  include <agglomeration_handler.h>
#  include <vtkAppendFilter.h>
#  include <vtkCellData.h>
#  include <vtkDoubleArray.h>
#  include <vtkIdList.h>
#  include <vtkIntArray.h>
#  include <vtkNew.h>
#  include <vtkPointData.h>
#  include <vtkPoints.h>
#  include <vtkSmartPointer.h>
#  include <vtkUnstructuredGrid.h>
#  include <vtkUnstructuredGridWriter.h>
#  include <vtkXMLUnstructuredGridReader.h>
#  include <vtkXMLUnstructuredGridWriter.h>

#  include <algorithm>
#  include <cstdint>
#  include <fstream>
#  include <map>
#  include <ostream>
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



    /**
     * Return the polytopes owned by this process and the solution on them as a
     * grid of VTK, without writing it. See write_vtk() for the cells and arrays
     * of this grid. The array "subdomain" has the rank of this process in the
     * communicator @p comm.
     */
    template <int dim, typename VectorType>
    vtkSmartPointer<vtkUnstructuredGrid>
    build_grid(const AgglomerationHandler<dim> &agglomeration_handler,
               const VectorType                &solution,
               const std::vector<std::string>  &names,
               const MPI_Comm                   comm)
    {
      static_assert(dim == 2 || dim == 3);

      const auto        grid = vtkSmartPointer<vtkUnstructuredGrid>::New();
      vtkNew<vtkPoints> points;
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
      vtkNew<vtkIntArray> polytope_ids, subdomains;
      polytope_ids->SetName("polytope_id");
      subdomains->SetName("subdomain");
      grid->GetCellData()->AddArray(polytope_ids);
      grid->GetCellData()->AddArray(subdomains);
      // One cannot iterate over the polytopes if this process has none.
      if (agglomeration_handler.n_agglomerates() == 0)
        return grid;

      const std::vector<Point<dim>> &vertices =
        agglomeration_handler.get_triangulation().get_vertices();
      const auto &interfaces = agglomeration_handler.get_interface();
      for (const auto &polytope : agglomeration_handler.polytope_iterators())
        if (polytope->is_locally_owned())
          {
            // The polytope itself in 2D, and its faces in 3D.
            std::vector<Polygon> polygons;
            // The types of the VTK cells with these vertices. Without types,
            // the polygons are the faces of a single polyhedron.
            std::vector<int> cell_types;
            if constexpr (dim == 2)
              {
                for (const auto &cell : polytope->get_agglomerate())
                  polygons.push_back(get_polygon(cell));
                polygons = merge_polygons(polygons, vertices);
                cell_types.assign(polygons.size(), VTK_POLYGON);
              }
            else
              {
                for (unsigned int f = 0; f < polytope->n_faces(); ++f)
                  {
                    // The boundary of the domain is stored as the interface of
                    // a polytope with itself.
                    const CellId neighbor = polytope->at_boundary(f) ?
                                              polytope->id() :
                                              polytope->neighbor(f)->id();
                    for (const auto &[cell, i] :
                         interfaces.at({polytope->id(), neighbor}))
                      {
                        // Make it counterclockwise if seen from outside. Keep
                        // the first vertex: both neighbors then draw a warped
                        // face with the same diagonal.
                        const auto face    = cell->face(i);
                        Polygon    polygon = get_polygon(face);
                        if (get_area_vector(polygon, vertices) *
                              (face->center() - cell->center()) <
                            0)
                          std::reverse(polygon.begin() + 1, polygon.end());
                        polygons.push_back(polygon);
                      }
                  }

                // If VTK cannot treat it as a polyhedron, write the background
                // cells. Check the faces before merging, which can hide an edge
                // where the polytope touches itself.
                if (!is_single_closed_shell(polygons))
                  {
                    polygons.clear();
                    for (const auto &cell : polytope->get_agglomerate())
                      {
                        polygons.push_back(get_polygon(cell));
                        cell_types.push_back(
                          cell->reference_cell().vtk_linear_type());
                      }
                  }
                else
                  {
                    // VTK triangulates the faces, and fails to slice a
                    // polyhedron if two of them get the same diagonal. After
                    // merging, this cannot happen if it is convex.
                    const std::vector<Polygon> merged_faces =
                      merge_faces(polygons, vertices);
                    if (is_convex(merged_faces, vertices))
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

      subdomains->SetNumberOfValues(grid->GetNumberOfCells());
      subdomains->FillValue(Utilities::MPI::this_mpi_process(comm));

      return grid;
    }



    /**
     * Return a writer that writes this grid in the .vtu format, as binary data
     * that is compressed with ZLib unless @p compression_level is zero.
     *
     * The data is stored inside of the XML elements, like in DataOut. Appended
     * data would need a bit less space, but many installations of VTK 9.1 and
     * older cannot read it, for example ParaView 5.10 in Ubuntu 22.04: they do
     * not support recent versions of the library expat.
     */
    inline vtkSmartPointer<vtkXMLUnstructuredGridWriter>
    get_vtu_writer(vtkUnstructuredGrid *grid, const int compression_level)
    {
      const auto writer = vtkSmartPointer<vtkXMLUnstructuredGridWriter>::New();
      writer->SetInputData(grid);
      writer->SetDataModeToBinary();
      if (compression_level == 0)
        writer->SetCompressorTypeToNone();
      else
        {
          writer->SetCompressorTypeToZLib();
          writer->SetCompressionLevel(compression_level);
        }
      return writer;
    }



    /**
     * Collect the grids of all processes in @p comm on the first one, and
     * return them there as a single grid. The other processes get a null
     * pointer.
     */
    inline vtkSmartPointer<vtkUnstructuredGrid>
    gather_grids(vtkUnstructuredGrid *grid,
                 const MPI_Comm       comm,
                 const int            compression_level)
    {
      const auto writer = get_vtu_writer(grid, compression_level);
      writer->WriteToOutputStringOn();
      writer->Write();
      const std::string vtu = writer->GetOutputString();
      AssertThrow(Utilities::MPI::sum<double>(vtu.size(), comm) < 2e9,
                  ExcMessage("MPI cannot gather more than 2 GB on one process. "
                             "Write more files by increasing n_groups."));

      // Do not merge the points: the solution jumps between the polytopes.
      vtkNew<vtkAppendFilter> append_filter;
      append_filter->MergePointsOff();
      for (const std::string &received_vtu : Utilities::MPI::gather(comm, vtu))
        {
          vtkNew<vtkXMLUnstructuredGridReader> reader;
          reader->ReadFromInputStringOn();
          reader->SetInputString(received_vtu);
          reader->Update();
          append_filter->AddInputData(reader->GetOutput());
        }
      if (Utilities::MPI::this_mpi_process(comm) != 0)
        return nullptr;

      // The filter drops the arrays if there are no polytopes at all.
      append_filter->Update();
      return append_filter->GetOutput()->GetNumberOfCells() > 0 ?
               append_filter->GetOutput() :
               grid;
    }



    /**
     * Write a .pvtu record for the files @p piece_names, which have the same
     * arrays as @p grid. DataOutBase::write_pvtu_record() cannot be used, since
     * it does not know cell data.
     */
    inline void
    write_pvtu_record(std::ostream                   &out,
                      vtkUnstructuredGrid            *grid,
                      const std::vector<std::string> &piece_names)
    {
      const auto declare_arrays = [&out](vtkFieldData *data) {
        for (int i = 0; i < data->GetNumberOfArrays(); ++i)
          {
            vtkDataArray *array = data->GetArray(i);
            Assert(array->GetDataType() == VTK_DOUBLE ||
                     array->GetDataType() == VTK_INT,
                   ExcNotImplemented());
            out << "      <PDataArray type=\""
                << (array->GetDataType() == VTK_DOUBLE ? "Float64" : "Int32")
                << "\" Name=\"" << array->GetName()
                << "\" NumberOfComponents=\"" << array->GetNumberOfComponents()
                << "\"/>\n";
          }
      };

      out << "<?xml version=\"1.0\"?>\n"
          << "<VTKFile type=\"PUnstructuredGrid\" version=\"0.1\" "
          << "byte_order=\"LittleEndian\">\n"
          << "  <PUnstructuredGrid GhostLevel=\"0\">\n"
          << "    <PPointData>\n";
      declare_arrays(grid->GetPointData());
      out << "    </PPointData>\n"
          << "    <PCellData>\n";
      declare_arrays(grid->GetCellData());
      out << "    </PCellData>\n"
          << "    <PPoints>\n"
          << "      <PDataArray type=\"Float64\" NumberOfComponents=\"3\"/>\n"
          << "    </PPoints>\n";
      for (const std::string &piece_name : piece_names)
        out << "    <Piece Source=\"" << piece_name << "\"/>\n";
      out << "  </PUnstructuredGrid>\n"
          << "</VTKFile>\n";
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
   * "polytope_id", and the rank of the process that owns it as "subdomain". In
   * parallel, each process writes the polytopes it owns, with its own indices,
   * and needs a @p filename of its own. To see the polytopes of all processes
   * together, use write_vtu_with_pvtu_record() instead.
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
    vtkNew<vtkUnstructuredGridWriter> writer;
    writer->SetFileName(filename.c_str());
    writer->SetInputData(internal::build_grid(
      agglomeration_handler,
      solution,
      names,
      agglomeration_handler.get_triangulation().get_mpi_communicator()));
    writer->SetFileTypeToBinary();
    AssertThrow(writer->Write() == 1, ExcFileNotOpen(filename));
  }



  /**
   * Write the polytopes and a solution on them in parallel, so that ParaView
   * opens them as one dataset. This is
   * DataOutInterface::write_vtu_with_pvtu_record() for polytopes: it writes
   * several .vtu files and one .pvtu record that lists them. See write_vtk()
   * for the cells and arrays in these files, and for the meaning of
   * @p solution and @p names. The arrays "subdomain" and "polytope_id" together
   * identify a polytope.
   *
   * For example, the call
   * @code
   * write_vtu_with_pvtu_record(
   *   handler, solution, {"u"}, "output/", "solution", 3, comm, 4, 2);
   * @endcode
   * on 10 processes returns "solution_0003.pvtu" and writes the files
   * @code
   * output/solution_0003.0.vtu
   * output/solution_0003.1.vtu
   * output/solution_0003.pvtu
   * @endcode
   * where the first file has the polytopes of the first five processes.
   *
   * @param[in] agglomeration_handler The polytopes.
   * @param[in] solution The solution, which is evaluated at the vertices of the
   *   locally owned polytopes.
   * @param[in] names The name of each component of the solution.
   * @param[in] directory The folder for the files, which has to exist. It is
   *   simply put in front of the names, so it has to end with "/". Use an empty
   *   string for the current folder.
   * @param[in] filename_without_extension The first part of all file names.
   * @param[in] counter The number of the time step or refinement cycle.
   * @param[in] comm The communicator. All of its processes have to call this
   *   function.
   * @param[in] n_digits_for_counter The number of digits of the @p counter in
   *   the file names. By default, there are no leading zeros.
   * @param[in] n_groups The number of .vtu files. The processes are divided
   *   into this number of groups, and the first process of each group collects
   *   and writes the polytopes of its group. It needs enough memory for all of
   *   them, and they can have at most 2 GB in the .vtu format. By default, or
   *   if there are fewer processes than groups, each process writes one file,
   *   also if it owns no polytopes.
   * @param[in] compression_level From 1 (fastest) to 9 (smallest files), or 0
   *   for no compression.
   * @return The name of the .pvtu record without the @p directory. With these
   *   names, ParaView can show a time series:
   * @code
   * times_and_names.emplace_back(time, write_vtu_with_pvtu_record(...));
   * std::ofstream output(directory + "solution.pvd");
   * DataOutBase::write_pvd_record(output, times_and_names);
   * @endcode
   *
   * @note In 2D, all versions of ParaView can open the files. In 3D, VTK 9.4 and
   * later always write polyhedra in a new format. If deal.II uses such a
   * version, the files need a version of ParaView that is based on VTK 9.4 or
   * later, too: the "About" dialog of ParaView shows its version of VTK. For
   * older ones, use write_vtk(), which writes one file per process and no
   * record.
   */
  template <int dim, typename VectorType>
  std::string
  write_vtu_with_pvtu_record(
    const AgglomerationHandler<dim> &agglomeration_handler,
    const VectorType                &solution,
    const std::vector<std::string>  &names,
    const std::string               &directory,
    const std::string               &filename_without_extension,
    const unsigned int               counter,
    const MPI_Comm                   comm,
    const unsigned int n_digits_for_counter = numbers::invalid_unsigned_int,
    const unsigned int n_groups             = 0,
    const int          compression_level    = 1)
  {
    const unsigned int rank    = Utilities::MPI::this_mpi_process(comm);
    const unsigned int n_ranks = Utilities::MPI::n_mpi_processes(comm);
    const unsigned int n_files =
      n_groups == 0 ? n_ranks : std::min(n_groups, n_ranks);

    // The same names as in DataOutInterface::write_vtu_with_pvtu_record().
    const std::string basename =
      filename_without_extension + "_" +
      Utilities::int_to_string(counter, n_digits_for_counter);
    std::vector<std::string> piece_names;
    for (unsigned int i = 0; i < n_files; ++i)
      piece_names.push_back(
        basename + "." +
        Utilities::int_to_string(i, Utilities::needed_digits(n_files - 1)) +
        ".vtu");

    const vtkSmartPointer<vtkUnstructuredGrid> grid =
      internal::build_grid(agglomeration_handler, solution, names, comm);

    // Each group consists of consecutive processes. The first one has the
    // polytopes of all others afterwards and writes the file.
    vtkSmartPointer<vtkUnstructuredGrid> piece = grid;
    const unsigned int group = std::uint64_t(rank) * n_files / n_ranks;
    if (n_files < n_ranks)
      {
        MPI_Comm  comm_group;
        const int ierr = MPI_Comm_split(comm, group, rank, &comm_group);
        AssertThrowMPI(ierr);
        piece = internal::gather_grids(grid, comm_group, compression_level);
        Utilities::MPI::free_communicator(comm_group);
      }
    if (piece != nullptr)
      {
        const std::string filename = directory + piece_names[group];
        const auto writer = internal::get_vtu_writer(piece, compression_level);
        writer->SetFileName(filename.c_str());
        writer->Write();
        AssertThrow(writer->GetErrorCode() == 0, ExcFileNotOpen(filename));
      }

    // VTK (up to version 9.7 at least) finds wrong faces for the polyhedra of a
    // file if the record lists a file with cells, but without polyhedra, before
    // it. List such files last.
    std::vector<int> has_polyhedra(n_files);
    for (vtkIdType c = 0; c < grid->GetNumberOfCells(); ++c)
      if (grid->GetCellType(c) == VTK_POLYHEDRON)
        has_polyhedra[group] = 1;
    Utilities::MPI::max(has_polyhedra, comm, has_polyhedra);
    std::vector<std::string> sorted_piece_names;
    for (const int value : {1, 0})
      for (unsigned int i = 0; i < n_files; ++i)
        if (has_polyhedra[i] == value)
          sorted_piece_names.push_back(piece_names[i]);

    const std::string record_name = basename + ".pvtu";
    if (rank == 0)
      {
        std::ofstream output(directory + record_name);
        AssertThrow(output, ExcFileNotOpen(directory + record_name));
        internal::write_pvtu_record(output, grid, sorted_piece_names);
        output.flush();
        AssertThrow(output, ExcIO());
      }
    return record_name;
  }
} // namespace dealii::PolyUtils

#endif

#endif
