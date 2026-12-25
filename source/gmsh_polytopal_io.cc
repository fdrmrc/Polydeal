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

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/point.h>

#include <deal.II/boost_adaptors/bounding_box.h>
#include <deal.II/boost_adaptors/point.h>

#include <deal.II/grid/cell_data.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/numerics/rtree.h>

#include <gmsh.h>
#include <gmsh_polytopal_io.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

#if !defined(GMSH_API_VERSION_MAJOR) || GMSH_API_VERSION_MAJOR < 5
#  error "polyDEAL needs Gmsh 5 or newer: older versions have no polytopes."
#endif

namespace dealii::GmshPolytopalIO
{
  namespace
  {
    // Numbers that Gmsh gives to its element types.
    constexpr int gmsh_line       = 1;
    constexpr int gmsh_triangle   = 2;
    constexpr int gmsh_quadrangle = 3;
    constexpr int gmsh_polygon    = 34;

    /**
     * A line, triangle or quadrilateral of Gmsh.
     */
    struct Element
    {
      std::size_t              tag;
      int                      type;
      std::vector<std::size_t> node_tags;
    };

    /**
     * A 2D element of Gmsh and the triangles that fill it. Nodes are given by
     * their positions in the list of nodes, not by their tags.
     */
    struct Polygon
    {
      std::size_t                              tag;
      int                                      type;
      unsigned int                             physical_id;
      bool                                     has_computed_triangles;
      std::vector<unsigned int>                boundary;
      std::vector<std::array<unsigned int, 3>> triangles;
    };

    /**
     * The nodes of the mesh, projected to the plane.
     */
    struct Nodes
    {
      std::vector<Point<2>>                         points;
      std::vector<double>                           z;
      std::vector<std::size_t>                      tags;
      std::unordered_map<std::size_t, unsigned int> tag_to_index;
    };

    using Edge = std::pair<unsigned int, unsigned int>;



    /**
     * The same edge for both directions.
     */
    Edge
    undirected(const unsigned int a, const unsigned int b)
    {
      return {std::min(a, b), std::max(a, b)};
    }



    /**
     * Put a message together from strings and numbers.
     */
    template <typename... Args>
    std::string
    message(const Args &...args)
    {
      std::ostringstream out;
      (out << ... << args);
      return out.str();
    }



    /**
     * An empty model of Gmsh, removed again by the destructor. Gmsh is started
     * and stopped, unless the calling program is using it already. In this
     * case, the model, the views and the options of the program are restored.
     */
    class TemporaryGmshModel
    {
    public:
      TemporaryGmshModel()
        : gmsh_was_running(gmsh::isInitialized())
      {
        if (gmsh_was_running)
          {
            gmsh::model::getCurrent(old_model);

            // If the file has views, Gmsh adds their data to views of the
            // program with the same name, so change these names for now. Names
            // in MSH files cannot have a line break.
            std::vector<int> views;
            gmsh::view::getTags(views);
            for (const int view : views)
              gmsh::view::option::getString(view, "Name", old_view_names[view]);
            for (const auto &[view, name] : old_view_names)
              gmsh::view::option::setString(view, "Name", "\n" + name);
          }
        else
          gmsh::initialize(0, nullptr, false); // ignore the user's option files

        // Throw an exception for each error, and record warnings instead of
        // printing them.
        const std::map<std::string, double> options = {
          {"General.AbortOnError", 3},
          {"General.Terminal", 0},
          {"General.Verbosity", 2}};
        for (const auto &[name, value] : options)
          {
            gmsh::option::getNumber(name, old_options[name]);
            gmsh::option::setNumber(name, value);
          }

        // If the program has started the logger already, this adds a warning to
        // its messages. So there are old messages, and the destructor knows
        // that it must not stop the logger.
        gmsh::logger::start();
        n_old_messages = get_messages().size();

        gmsh::model::add("polydeal");
      }

      ~TemporaryGmshModel()
      {
        if (gmsh_was_running)
          {
            // The views of the file cannot be used without the model.
            std::vector<int> views;
            gmsh::view::getTags(views);
            for (const int view : views)
              if (old_view_names.count(view) == 0)
                gmsh::view::remove(view);
              else
                gmsh::view::option::setString(view,
                                              "Name",
                                              old_view_names[view]);
          }
        gmsh::model::remove();
        if (n_old_messages == 0)
          gmsh::logger::stop();
        for (const auto &[name, value] : old_options)
          gmsh::option::setNumber(name, value);
        if (gmsh_was_running)
          gmsh::model::setCurrent(old_model);
        else
          gmsh::finalize();
      }

      TemporaryGmshModel(const TemporaryGmshModel &) = delete;
      TemporaryGmshModel &
      operator=(const TemporaryGmshModel &) = delete;

      /**
       * Load a MSH file. Gmsh only gives a warning if it leaves out some of the
       * elements, so treat warnings like errors.
       */
      void
      load(const std::string &file_name) const
      {
        // Gmsh would also read other types of files, and run scripts. If the
        // file cannot be opened, the error comes from Gmsh below.
        std::ifstream file(file_name);
        std::string   first_line;
        if (std::getline(file, first_line))
          AssertThrow(first_line.rfind("$MeshFormat", 0) == 0 ||
                        first_line.rfind("$Comments", 0) == 0,
                      ExcMessage(message(file_name, " is not a MSH file.")));

        // With exceptions, Gmsh would not close the file after an error.
        gmsh::option::setNumber("General.AbortOnError", 0);
        gmsh::merge(file_name);
        gmsh::option::setNumber("General.AbortOnError", 3);

        const std::vector<std::string> messages = get_messages();
        for (std::size_t i = n_old_messages; i < messages.size(); ++i)
          AssertThrow(messages[i].rfind("Warning", 0) != 0 &&
                        messages[i].rfind("Error", 0) != 0,
                      ExcMessage(message("Gmsh reports a problem with ",
                                         file_name,
                                         ". ",
                                         messages[i])));
      }

    private:
      static std::vector<std::string>
      get_messages()
      {
        std::vector<std::string> messages;
        gmsh::logger::get(messages);
        return messages;
      }

      const bool                    gmsh_was_running;
      std::string                   old_model;
      std::map<int, std::string>    old_view_names;
      std::map<std::string, double> old_options;
      std::size_t                   n_old_messages;
    };



    /**
     * Determinant of the Jacobian of the affine map from the reference triangle
     * to the triangle abc: twice its area, positive if it is counterclockwise.
     */
    double
    jacobian(const Point<2> &a, const Point<2> &b, const Point<2> &c)
    {
      return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    }



    double
    jacobian(const std::array<unsigned int, 3> &triangle, const Nodes &nodes)
    {
      return jacobian(nodes.points[triangle[0]],
                      nodes.points[triangle[1]],
                      nodes.points[triangle[2]]);
    }



    double
    distance_to_segment(const Point<2> &p, const Point<2> &a, const Point<2> &b)
    {
      const Tensor<1, 2> ab = b - a;
      const double t = std::clamp((p - a) * ab / ab.norm_square(), 0., 1.);
      return p.distance(a + t * ab);
    }



    /**
     * Area enclosed by a closed polygonal line. The area is negative if the
     * line is clockwise.
     */
    double
    enclosed_area(const std::vector<Edge> &edges, const Nodes &nodes)
    {
      double area = 0;
      for (const auto &[a, b] : edges)
        area += 0.5 * jacobian(nodes.points[edges[0].first],
                               nodes.points[a],
                               nodes.points[b]);
      return area;
    }



    std::vector<Edge>
    get_edges(const Polygon &polygon)
    {
      const auto       &boundary = polygon.boundary;
      std::vector<Edge> edges;
      for (unsigned int v = 0; v < boundary.size(); ++v)
        edges.emplace_back(boundary[v], boundary[(v + 1) % boundary.size()]);
      return edges;
    }



    Nodes
    get_nodes()
    {
      Nodes               nodes;
      std::vector<double> coordinates, parametric_coordinates;
      gmsh::model::mesh::getNodes(
        nodes.tags, coordinates, parametric_coordinates, -1, -1, false, false);
      for (unsigned int i = 0; i < nodes.tags.size(); ++i)
        {
          nodes.points.emplace_back(coordinates[3 * i], coordinates[3 * i + 1]);
          nodes.z.push_back(coordinates[3 * i + 2]);
          nodes.tag_to_index[nodes.tags[i]] = i;
        }
      return nodes;
    }



    /**
     * Tag of the only physical group of an entity, or 0 if it has none. Gmsh
     * gives a negative tag if the group has the entity with reversed
     * orientation.
     */
    unsigned int
    get_physical_id(const int entity_dim, const int entity_tag)
    {
      std::vector<int> physical_tags;
      gmsh::model::getPhysicalGroupsForEntity(entity_dim,
                                              entity_tag,
                                              physical_tags);
      AssertThrow(physical_tags.size() <= 1,
                  ExcMessage(message(entity_dim == 1 ? "Curve " : "Surface ",
                                     entity_tag,
                                     " belongs to several physical groups, so "
                                     "that its id is ambiguous.")));
      return physical_tags.empty() ? 0 : std::abs(physical_tags[0]);
    }



    /**
     * Get the elements of a curve or surface, except for polygons. Throw an
     * exception if there are others than lines, triangles and quadrilaterals of
     * first order.
     */
    std::vector<Element>
    get_elements(const int entity_dim, const int entity_tag)
    {
      std::vector<Element> elements;
      std::vector<int>     types;
      gmsh::model::mesh::getElementTypes(types, entity_dim, entity_tag);
      for (const int type : types)
        {
          if (type == gmsh_polygon)
            continue;

          // This is the type of the first element with this shape, but the
          // others may have another order. Then getElementsByType() would write
          // behind the end of the list of nodes, so only get the tags from it.
          std::vector<std::size_t> tags, no_node_tags;
          gmsh::model::mesh::preallocateElementsByType(
            type, true, false, tags, no_node_tags, entity_tag);
          gmsh::model::mesh::getElementsByType(type,
                                               tags,
                                               no_node_tags,
                                               entity_tag);
          for (const std::size_t tag : tags)
            {
              Element element{tag, 0, {}};
              int     dim, entity;
              gmsh::model::mesh::getElement(
                tag, element.type, element.node_tags, dim, entity);
              if (element.type != gmsh_line && element.type != gmsh_triangle &&
                  element.type != gmsh_quadrangle)
                {
                  std::string         name;
                  int                 order, n_nodes, n_primary_nodes;
                  std::vector<double> reference_nodes;
                  gmsh::model::mesh::getElementProperties(element.type,
                                                          name,
                                                          dim,
                                                          order,
                                                          n_nodes,
                                                          reference_nodes,
                                                          n_primary_nodes);
                  AssertThrow(false,
                              ExcMessage(message(
                                "Element ",
                                tag,
                                " has the type ",
                                name,
                                ". Only polygons and lines, triangles and "
                                "quadrilaterals of first order are "
                                "supported.")));
                }
              elements.push_back(element);
            }
        }
      return elements;
    }



    /**
     * Get the 2D elements of the current Gmsh model, sorted by tag. The
     * triangles of a polygon are those stored in the file or, if there are
     * none, those that Gmsh computes. Quadrilaterals come without triangles.
     */
    std::vector<Polygon>
    get_polygons(const Nodes &nodes)
    {
      const auto index = [&nodes](const std::size_t tag) {
        return nodes.tag_to_index.at(tag);
      };

      std::vector<Polygon> polygons;
      gmsh::vectorpair     surfaces;
      gmsh::model::getEntities(surfaces, 2);
      for (const auto &dim_and_tag : surfaces)
        {
          const int          surface     = dim_and_tag.second;
          const unsigned int physical_id = get_physical_id(2, surface);

          for (const Element &element : get_elements(2, surface))
            {
              Polygon polygon{
                element.tag, element.type, physical_id, false, {}, {}};
              for (const std::size_t tag : element.node_tags)
                polygon.boundary.push_back(index(tag));
              if (element.type == gmsh_triangle)
                polygon.triangles.push_back({{polygon.boundary[0],
                                              polygon.boundary[1],
                                              polygon.boundary[2]}});
              polygons.push_back(polygon);
            }

          std::vector<std::size_t> tags, same_tags;
          std::vector<std::size_t> node_tags, triangle_node_tags;
          std::vector<int>         n_nodes, n_triangles, is_stored;
          gmsh::model::mesh::getPolygons(tags, node_tags, n_nodes, surface);
          gmsh::model::mesh::getPolytopeSimplices(gmsh_polygon,
                                                  same_tags,
                                                  n_triangles,
                                                  triangle_node_tags,
                                                  is_stored,
                                                  surface);
          AssertThrow(tags == same_tags, ExcInternalError());

          auto node          = node_tags.begin();
          auto triangle_node = triangle_node_tags.begin();
          for (std::size_t i = 0; i < tags.size(); ++i)
            {
              Polygon polygon{
                tags[i], gmsh_polygon, physical_id, is_stored[i] == 0, {}, {}};
              for (int v = 0; v < n_nodes[i]; ++v)
                polygon.boundary.push_back(index(*node++));
              for (int t = 0; t < n_triangles[i]; ++t)
                {
                  std::array<unsigned int, 3> triangle;
                  for (unsigned int &v : triangle)
                    v = index(*triangle_node++);
                  polygon.triangles.push_back(triangle);
                }
              polygons.push_back(polygon);
            }
        }

      std::sort(polygons.begin(),
                polygons.end(),
                [](const Polygon &a, const Polygon &b) {
                  return a.tag < b.tag;
                });
      return polygons;
    }



    /**
     * Elements are oriented like the surface they belong to, whose normal may
     * point downwards. Make the polygon and its triangles counterclockwise.
     */
    void
    make_counterclockwise(Polygon &polygon, const Nodes &nodes)
    {
      if (enclosed_area(get_edges(polygon), nodes) < 0)
        {
          std::reverse(polygon.boundary.begin(), polygon.boundary.end());
          for (auto &triangle : polygon.triangles)
            std::swap(triangle[1], triangle[2]);
        }
    }



    /**
     * Cut a counterclockwise quadrilateral into two triangles, along the
     * diagonal for which the smaller triangle is larger. This is the only one
     * that works if the quadrilateral is not convex.
     */
    void
    cut_quadrilateral(Polygon &polygon, const Nodes &nodes)
    {
      const auto &q       = polygon.boundary;
      using Cut           = std::vector<std::array<unsigned int, 3>>;
      const Cut  cut_02   = {{{q[0], q[1], q[2]}}, {{q[0], q[2], q[3]}}};
      const Cut  cut_13   = {{{q[1], q[2], q[3]}}, {{q[1], q[3], q[0]}}};
      const auto smallest = [&nodes](const Cut &cut) {
        return std::min(jacobian(cut[0], nodes), jacobian(cut[1], nodes));
      };
      polygon.triangles =
        (smallest(cut_02) >= smallest(cut_13)) ? cut_02 : cut_13;
    }



    /**
     * Throw an exception unless all the triangles of a counterclockwise polygon
     * are counterclockwise too, and fill it exactly.
     */
    void
    check_triangles(const Polygon &polygon, const Nodes &nodes)
    {
      AssertThrow(polygon.triangles.size() > 0,
                  ExcMessage(
                    message("Element ", polygon.tag, " has no area.")));

      // Count the edges of all the triangles, and subtract those of the
      // polygon. Edges in opposite directions cancel.
      std::map<Edge, int> n_edges;
      const auto add_edge = [&n_edges](const Edge &edge, const int weight) {
        const auto &[a, b] = edge;
        n_edges[undirected(a, b)] += (a < b) ? weight : -weight;
      };
      for (const auto &triangle : polygon.triangles)
        {
          double diameter_square = 0;
          for (unsigned int v = 0; v < 3; ++v)
            {
              const unsigned int a = triangle[v], b = triangle[(v + 1) % 3];
              add_edge({a, b}, 1);
              diameter_square =
                std::max(diameter_square,
                         nodes.points[a].distance_square(nodes.points[b]));
            }

          // The limit is larger than the round-off error of the determinant.
          AssertThrow(jacobian(triangle, nodes) > 1e-15 * diameter_square,
                      ExcMessage(message("Element ",
                                         polygon.tag,
                                         " has an inverted or degenerate "
                                         "triangle: nodes ",
                                         nodes.tags[triangle[0]],
                                         ", ",
                                         nodes.tags[triangle[1]],
                                         ", ",
                                         nodes.tags[triangle[2]],
                                         ", determinant of the Jacobian ",
                                         jacobian(triangle, nodes),
                                         ".")));
        }
      for (const Edge &edge : get_edges(polygon))
        add_edge(edge, -1);

      // If nothing is left, the triangles have the same boundary as the
      // polygon. As all of them are counterclockwise, they fill it without
      // overlaps, unless the polygon overlaps itself: check_overlaps() finds
      // this. The edges also reveal triangles that are inverted in the file.
      // Their Jacobian is positive, since Gmsh turns them around when it reads
      // the file.
      for (const auto &[edge, n] : n_edges)
        AssertThrow(n == 0,
                    ExcMessage(
                      message("The triangles ",
                              polygon.has_computed_triangles ?
                                "that Gmsh has computed for" :
                                "of",
                              " element ",
                              polygon.tag,
                              " do not have the same boundary edges as the "
                              "element, see the edge between the nodes ",
                              nodes.tags[edge.first],
                              " and ",
                              nodes.tags[edge.second],
                              ".")));
    }



    /**
     * Return the edges that belong to one polygon only, with the polygon on
     * their left. All polygons must be counterclockwise. Throw an exception if
     * two of them are on the same side of an edge.
     */
    std::vector<Edge>
    get_boundary_edges(const std::vector<Polygon> &polygons, const Nodes &nodes)
    {
      std::set<Edge> edges;
      for (const Polygon &polygon : polygons)
        for (const auto &[a, b] : get_edges(polygon))
          AssertThrow(edges.emplace(a, b).second,
                      ExcMessage(
                        message("Element ",
                                polygon.tag,
                                " overlaps with another one at the edge "
                                "between the nodes ",
                                nodes.tags[a],
                                " and ",
                                nodes.tags[b],
                                ".")));

      std::vector<Edge> boundary_edges;
      for (const auto &[a, b] : edges)
        if (edges.count({b, a}) == 0)
          boundary_edges.emplace_back(a, b);
      return boundary_edges;
    }



    /**
     * Throw an exception if polygons touch without sharing an edge.
     *
     * In this case, their edges look like boundary edges, and at least one of
     * these edges has a node on it which is not one of its end points: either a
     * hanging node that is missing in the polygon with the longer edge, or a
     * second node at the same position. It is enough to look for nodes that
     * belong to boundary edges themselves.
     */
    void
    check_conformity(const std::vector<Edge> &boundary_edges,
                     const Nodes             &nodes,
                     const double             round_off)
    {
      std::vector<std::pair<Point<2>, unsigned int>> boundary_nodes;
      for (const auto &edge : boundary_edges)
        boundary_nodes.emplace_back(nodes.points[edge.first], edge.first);
      const auto tree = pack_rtree(boundary_nodes);

      for (const auto &[a, b] : boundary_edges)
        {
          const Point<2> &point_a = nodes.points[a];
          const Point<2> &point_b = nodes.points[b];

          // The coordinates in the file may have fewer digits than a double, so
          // allow for more than the round-off error. But this must not depend
          // on the size of the mesh, as there may be much shorter edges.
          const double tolerance = 1e-8 * point_a.distance(point_b) + round_off;

          BoundingBox<2> box(std::vector<Point<2>>{point_a, point_b});
          box.extend(tolerance);
          for (const auto &[point, node] :
               tree | boost::geometry::index::adaptors::queried(
                        boost::geometry::index::intersects(box)))
            AssertThrow(
              node == a || node == b ||
                distance_to_segment(point, point_a, point_b) > tolerance,
              ExcMessage(
                message("The mesh is not conforming: node ",
                        nodes.tags[node],
                        " at (",
                        point,
                        ") lies on the edge between the nodes ",
                        nodes.tags[a],
                        " at (",
                        point_a,
                        ") and ",
                        nodes.tags[b],
                        " at (",
                        point_b,
                        "), but it is not an end point of this edge.")));
        }
    }



    /**
     * Throw an exception if polygons overlap without sharing an edge.
     *
     * Edges that are not at the boundary have as many polygons on one side as
     * on the other, so the region with more than one polygon is enclosed by
     * boundary edges. It is enough to compare the triangles at these edges with
     * all the others. Two triangles do not overlap if a side of one of them
     * separates them. Overlaps that are thinner than the round-off error are
     * ignored.
     */
    void
    check_overlaps(const std::vector<Edge>        &boundary_edges,
                   const std::vector<CellData<2>> &cells,
                   const std::vector<Polygon>     &polygons,
                   const Nodes                    &nodes,
                   const double                    round_off)
    {
      // This type depends on the version of deal.II.
      using Triangle = decltype(CellData<2>::vertices);

      std::vector<std::pair<BoundingBox<2>, unsigned int>> boxes;
      for (const auto &cell : cells)
        {
          std::vector<Point<2>> points;
          for (const unsigned int v : cell.vertices)
            points.push_back(nodes.points[v]);
          boxes.emplace_back(BoundingBox<2>(points), boxes.size());
        }
      const auto tree = pack_rtree(boxes);

      const auto has_separating_side = [&](const Triangle &triangle,
                                           const Triangle &other) {
        for (unsigned int v = 0; v < 3; ++v)
          {
            const Point<2> &a          = nodes.points[triangle[v]];
            const Point<2> &b          = nodes.points[triangle[(v + 1) % 3]];
            const auto      is_outside = [&](const unsigned int node) {
              return jacobian(a, b, nodes.points[node]) <=
                     round_off * a.distance(b);
            };
            if (std::all_of(other.begin(), other.end(), is_outside))
              return true;
          }
        return false;
      };

      const std::set<Edge> edges(boundary_edges.begin(), boundary_edges.end());
      for (const auto &[box, i] : boxes)
        {
          const Triangle &triangle = cells[i].vertices;
          if (edges.count({triangle[0], triangle[1]}) == 0 &&
              edges.count({triangle[1], triangle[2]}) == 0 &&
              edges.count({triangle[2], triangle[0]}) == 0)
            continue;
          for (const auto &[other_box, j] :
               tree | boost::geometry::index::adaptors::queried(
                        boost::geometry::index::intersects(box)))
            {
              const Triangle &other = cells[j].vertices;
              AssertThrow(i == j || has_separating_side(triangle, other) ||
                            has_separating_side(other, triangle),
                          ExcMessage(message("Element ",
                                             polygons[cells[i].material_id].tag,
                                             " overlaps with element ",
                                             polygons[cells[j].material_id].tag,
                                             ".")));
            }
        }
    }



    /**
     * Get the physical curve of each line element. Throw an exception if a line
     * is not an edge of a polygon, since its id would be lost.
     */
    std::map<Edge, types::boundary_id>
    get_physical_curves(const std::vector<Polygon> &polygons,
                        const Nodes                &nodes)
    {
      std::set<Edge> edges;
      for (const Polygon &polygon : polygons)
        for (const auto &[a, b] : get_edges(polygon))
          edges.insert(undirected(a, b));

      std::map<Edge, types::boundary_id> physical_curves;
      gmsh::vectorpair                   curves;
      gmsh::model::getEntities(curves, 1);
      for (const auto &dim_and_tag : curves)
        {
          const int                curve = dim_and_tag.second;
          const types::boundary_id id    = get_physical_id(1, curve);
          if (id == 0)
            continue;

          for (const Element &line : get_elements(1, curve))
            {
              const Edge edge =
                undirected(nodes.tag_to_index.at(line.node_tags[0]),
                           nodes.tag_to_index.at(line.node_tags[1]));
              AssertThrow(edges.count(edge) == 1,
                          ExcMessage(
                            message("Line ",
                                    line.tag,
                                    " of the physical curve ",
                                    id,
                                    " is not an edge of a 2D element.")));
              const auto [entry, is_new] = physical_curves.emplace(edge, id);
              AssertThrow(is_new || entry->second == id,
                          ExcMessage(message("Line ",
                                             line.tag,
                                             " belongs to the physical curves ",
                                             entry->second,
                                             " and ",
                                             id,
                                             ".")));
            }
        }
      return physical_curves;
    }



    PolytopeData
    read_polygons(const std::string &file_name, Triangulation<2> &triangulation)
    {
      const TemporaryGmshModel model;
      model.load(file_name);

      std::vector<int> types_of_3d_elements;
      gmsh::model::mesh::getElementTypes(types_of_3d_elements, 3);
      AssertThrow(types_of_3d_elements.empty(),
                  ExcMessage(message("There are 3D elements in ", file_name)));

      const Nodes          nodes    = get_nodes();
      std::vector<Polygon> polygons = get_polygons(nodes);
      AssertThrow(polygons.size() > 0,
                  ExcMessage(
                    message("There are no 2D elements in ",
                            file_name,
                            ". If a mesh has physical groups, Gmsh only saves "
                            "the elements in these groups.")));

      // The file may have nodes that do not belong to a polygon. Leave them out
      // when computing the size of the mesh.
      std::vector<Point<3>> used_points;
      const auto            add_point = [&](const unsigned int v) {
        const Point<2> &p = nodes.points[v];
        used_points.emplace_back(p[0], p[1], nodes.z[v]);
      };
      for (const Polygon &polygon : polygons)
        {
          for (const unsigned int v : polygon.boundary)
            add_point(v);
          for (const auto &triangle : polygon.triangles)
            for (const unsigned int v : triangle)
              add_point(v);
        }
      const BoundingBox<3> box(used_points);
      const auto &[lower, upper] = box.get_boundary_points();

      // Largest round-off error of a distance that is computed from the
      // coordinates.
      const double round_off = 1e-15 * (lower.norm() + upper.norm());
      AssertThrow(upper[2] - lower[2] <=
                    1e-10 * lower.distance(upper) + round_off,
                  ExcMessage("The mesh is not in a plane z = constant."));

      PolytopeData             data;
      std::vector<CellData<2>> cells;
      data.min_jacobian = std::numeric_limits<double>::max();
      for (Polygon &polygon : polygons)
        {
          make_counterclockwise(polygon, nodes);
          if (polygon.type == gmsh_quadrangle)
            cut_quadrilateral(polygon, nodes);
          check_triangles(polygon, nodes);

          for (const auto &triangle : polygon.triangles)
            {
              CellData<2> cell(3);
              std::copy(triangle.begin(),
                        triangle.end(),
                        cell.vertices.begin());
              cell.material_id = data.n_polytopes();
              cells.push_back(cell);
              data.min_jacobian =
                std::min(data.min_jacobian, jacobian(triangle, nodes));
            }

          data.element_tags.push_back(polygon.tag);
          data.physical_ids.push_back(polygon.physical_id);
          data.measures.push_back(enclosed_area(get_edges(polygon), nodes));
          if (polygon.has_computed_triangles)
            ++data.n_computed_decompositions;
        }

      const std::vector<Edge> boundary_edges =
        get_boundary_edges(polygons, nodes);
      check_conformity(boundary_edges, nodes, round_off);
      check_overlaps(boundary_edges, cells, polygons, nodes, round_off);
      data.domain_measure = enclosed_area(boundary_edges, nodes);

      // Physical curves inside the domain have no counterpart in deal.II.
      const auto  physical_curves = get_physical_curves(polygons, nodes);
      SubCellData boundary_data;
      for (const auto &[a, b] : boundary_edges)
        {
          const auto curve = physical_curves.find(undirected(a, b));
          if (curve == physical_curves.end())
            {
              ++data.n_boundary_faces_without_id;
              continue;
            }
          CellData<1> line(2);
          line.vertices[0] = a;
          line.vertices[1] = b;
          line.boundary_id = curve->second;
          boundary_data.boundary_lines.push_back(line);
        }

      std::vector<Point<2>> vertices = nodes.points;
      GridTools::delete_unused_vertices(vertices, cells, boundary_data);
      triangulation.create_triangulation(vertices, cells, boundary_data);

      // Make sure that deal.II has found the same boundary.
      unsigned int n_boundary_faces = 0;
      for (const auto &face : triangulation.active_face_iterators())
        if (face->at_boundary())
          ++n_boundary_faces;
      AssertThrow(n_boundary_faces == boundary_edges.size(),
                  ExcInternalError());

      return data;
    }
  } // namespace



  template <int dim>
  PolytopeData
  read_msh(const std::string &file_name, Triangulation<dim> &triangulation)
  {
    if constexpr (dim == 2)
      return read_polygons(file_name, triangulation);
    else
      {
        (void)file_name;
        (void)triangulation;
        AssertThrow(false, ExcMessage("Polyhedra cannot be read yet."));
        return {};
      }
  }



#ifndef DOXYGEN
  template PolytopeData
  read_msh(const std::string &, Triangulation<2> &);
  template PolytopeData
  read_msh(const std::string &, Triangulation<3> &);
#endif
} // namespace dealii::GmshPolytopalIO
