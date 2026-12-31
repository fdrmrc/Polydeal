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

// Compare FEPolytopeValues and FEPolytopeInterfaceValues with the functions
// reinit() and reinit_interface() of AgglomerationHandler, on all the
// polytopes, faces and interfaces of balls agglomerated with METIS and with an
// R-tree. The weights must also add up to the volume of each polytope and to
// the area of each face.

#include <deal.II/base/bounding_box.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_simplex_p.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria_description.h>

#include <deal.II/numerics/rtree.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>
#include <poly_utils.h>

#include <algorithm>
#include <iostream>
#include <vector>

using namespace dealii;

constexpr double tolerance = 1e-12;

// Compares a quantity at all points, relative to its largest value.
class Comparison
{
public:
  template <int rank, int dim>
  void
  add(const Tensor<rank, dim> &value, const Tensor<rank, dim> &expected)
  {
    const double new_difference = (value - expected).norm();
    // std::max() ignores NaN.
    AssertThrow(numbers::is_finite(new_difference), ExcInternalError());
    difference = std::max(difference, new_difference);
    largest    = std::max(largest, expected.norm());
  }

  void
  check() const
  {
    AssertThrow(difference <= tolerance * largest, ExcInternalError());
  }

private:
  double difference = 0.;
  double largest    = 0.;
};



template <int dim>
void
compare(const FEPolytopeValues<dim> &fe_values,
        const FEValuesBase<dim>     &expected)
{
  AssertThrow(fe_values.n_quadrature_points() == expected.n_quadrature_points,
              ExcInternalError());

  Comparison values, gradients, hessians, points, JxWs, normals;
  for (const unsigned int q : fe_values.quadrature_point_indices())
    {
      for (const unsigned int i : fe_values.dof_indices())
        {
          values.add(Tensor<0, dim>(fe_values.shape_value(i, q)),
                     Tensor<0, dim>(expected.shape_value(i, q)));
          gradients.add(fe_values.shape_grad(i, q), expected.shape_grad(i, q));
          hessians.add(fe_values.shape_hessian(i, q),
                       expected.shape_hessian(i, q));
        }
      points.add(fe_values.quadrature_point(q), expected.quadrature_point(q));
      JxWs.add(Tensor<0, dim>(fe_values.JxW(q)),
               Tensor<0, dim>(expected.JxW(q)));
      if (expected.get_update_flags() & update_normal_vectors)
        normals.add(fe_values.normal_vector(q), expected.normal_vector(q));
    }

  for (const auto &quantity :
       {values, gradients, hessians, points, JxWs, normals})
    quantity.check();
}



// The neighbor of a ghosted interface has no FEValues object. Compare with what
// its process has sent. There, the quadrature points can have another order.
template <int dim>
void
compare_ghosted(const FEPolytopeValues<dim>      &fe_values,
                const AgglomerationHandler<dim>  &ah,
                const AgglomerationIterator<dim> &neighbor,
                const unsigned int                face_of_neighbor)
{
  const types::subdomain_id             rank = neighbor->subdomain_id();
  const std::pair<CellId, unsigned int> face(neighbor->id(), face_of_neighbor);
  const std::vector<Point<dim>>        &recv_points =
    ah.recv_qpoints.at(rank).at(face);
  AssertThrow(fe_values.n_quadrature_points() == recv_points.size(),
              ExcInternalError());

  Comparison values, gradients, points, JxWs, normals;
  for (const unsigned int q : fe_values.quadrature_point_indices())
    {
      const Point<dim> &point = fe_values.quadrature_point(q);
      const auto        same_point =
        std::min_element(recv_points.begin(),
                         recv_points.end(),
                         [&](const Point<dim> &a, const Point<dim> &b) {
                           return a.distance(point) < b.distance(point);
                         });
      const unsigned int r = same_point - recv_points.begin();

      for (const unsigned int i : fe_values.dof_indices())
        {
          values.add(Tensor<0, dim>(fe_values.shape_value(i, q)),
                     Tensor<0, dim>(ah.recv_values.at(rank).at(face)[i][r]));
          gradients.add(fe_values.shape_grad(i, q),
                        ah.recv_gradients.at(rank).at(face)[i][r]);
        }
      points.add(point, recv_points[r]);
      JxWs.add(Tensor<0, dim>(fe_values.JxW(q)),
               Tensor<0, dim>(ah.recv_jxws.at(rank).at(face)[r]));
      normals.add(fe_values.normal_vector(q),
                  ah.recv_normals.at(rank).at(face)[r]);
    }

  for (const auto &quantity : {values, gradients, points, JxWs, normals})
    quantity.check();
}



template <int dim>
void
check_measure(const FEPolytopeValues<dim> &fe_values, const double measure)
{
  double sum = 0.;
  for (const double JxW : fe_values.get_JxW_values())
    sum += JxW;
  AssertThrow(std::abs(sum - measure) <= tolerance * measure,
              ExcInternalError());
}



template <int dim>
void
test(Triangulation<dim>       &tria,
     const FiniteElement<dim> &fe,
     const bool                use_metis)
{
  Quadrature<dim> quadrature = QGauss<dim>(2);
  // The faces of the hexahedra are not planar. This is the formula with which
  // deal.II computes their area.
  Quadrature<dim - 1> face_quadrature = QGauss<dim - 1>(4);
  if (tria.all_reference_cells_are_simplex())
    {
      quadrature      = QGaussSimplex<dim>(2);
      face_quadrature = QGaussSimplex<dim - 1>(2);
    }

  const GridTools::Cache<dim> cached_tria(tria);
  AgglomerationHandler<dim>   ah(cached_tria);
  if (use_metis)
    PolyUtils::partition_locally_owned_regions(
      ah, 4, tria, SparsityTools::Partitioner::metis);
  else
    {
      std::vector<std::pair<BoundingBox<dim>,
                            typename Triangulation<dim>::active_cell_iterator>>
        boxes;
      for (const auto &cell : tria.active_cell_iterators())
        if (cell->is_locally_owned())
          boxes.emplace_back(cell->bounding_box(), cell);
      auto tree = pack_rtree<boost::geometry::index::rstar<4>>(boxes);
      CellsAgglomerator<dim, decltype(tree)> agglomerator{tree, n_levels(tree)};
      for (const auto &cells : agglomerator.extract_agglomerates())
        ah.define_agglomerate(cells);
    }

  const UpdateFlags cell_flags = update_values | update_gradients |
                                 update_hessians | update_quadrature_points |
                                 update_JxW_values;
  const UpdateFlags face_flags = cell_flags | update_normal_vectors;
  ah.distribute_agglomerated_dofs(fe);
  ah.initialize_fe_values(quadrature, cell_flags, face_quadrature, face_flags);

  FEPolytopeValues<dim> fe_values(ah.get_mapping(), fe, quadrature, cell_flags);
  FEPolytopeInterfaceValues<dim> fe_interface_values(ah.get_mapping(),
                                                     fe,
                                                     face_quadrature,
                                                     face_flags);

  unsigned int n_ghosted_interfaces = 0;
  for (const auto &polytope : ah.polytope_iterators())
    if (polytope->is_locally_owned())
      {
        fe_values.reinit(polytope);
        compare(fe_values, ah.reinit(polytope));

        double volume = 0.;
        for (const auto &cell : polytope->get_agglomerate())
          volume += cell->measure();
        check_measure(fe_values, volume);

        for (unsigned int f = 0; f < polytope->n_faces(); ++f)
          {
            fe_interface_values.reinit(polytope, f);
            compare(fe_interface_values.get_fe_face_values(0),
                    ah.reinit(polytope, f));

            double area = 0.;
            for (const auto &[cell, face_no] : polytope->background_faces(f))
              area += cell->face(face_no)->measure();
            check_measure(fe_interface_values.get_fe_face_values(0), area);

            if (polytope->at_boundary(f))
              continue;

            const auto         neighbor = polytope->neighbor(f);
            const unsigned int face_of_neighbor =
              polytope->neighbor_of_agglomerated_neighbor(f);
            if (neighbor->is_locally_owned())
              compare(
                fe_interface_values.get_fe_face_values(1),
                ah.reinit_interface(polytope, neighbor, f, face_of_neighbor)
                  .second);
            else
              {
                compare_ghosted(fe_interface_values.get_fe_face_values(1),
                                ah,
                                neighbor,
                                face_of_neighbor);
                ++n_ghosted_interfaces;
              }
          }
      }

  const MPI_Comm communicator = tria.get_mpi_communicator();
  AssertThrow(Utilities::MPI::n_mpi_processes(communicator) == 1 ||
                Utilities::MPI::min(n_ghosted_interfaces, communicator) > 0,
              ExcInternalError());
  if (Utilities::MPI::this_mpi_process(communicator) == 0)
    std::cout << fe.get_name() << (use_metis ? ", METIS" : ", R-tree") << ": Ok"
              << std::endl;
}



template <int dim>
void
test(const bool simplices)
{
  Triangulation<dim> ball, serial_tria;
  GridGenerator::hyper_ball(ball);
  if (simplices)
    GridGenerator::convert_hypercube_to_simplex_mesh(ball, serial_tria);
  else
    {
      ball.refine_global(dim == 2 ? 2 : 1);
      GridGenerator::flatten_triangulation(ball, serial_tria);
    }
  serial_tria.set_all_manifold_ids(numbers::flat_manifold_id);

  const MPI_Comm communicator = MPI_COMM_WORLD;
  GridTools::partition_triangulation(
    Utilities::MPI::n_mpi_processes(communicator), serial_tria);
  parallel::fullydistributed::Triangulation<dim> tria(communicator);
  tria.create_triangulation(
    TriangulationDescription::Utilities::create_description_from_triangulation(
      serial_tria, communicator));

  for (unsigned int degree = 1; degree <= 3; ++degree)
    for (const bool use_metis : {true, false})
      if (simplices)
        test(tria, FE_SimplexDGP<dim>(degree), use_metis);
      else
        {
          test(tria, FE_DGQ<dim>(degree), use_metis);
          test(tria, FE_DGP<dim>(degree), use_metis);
        }

  // A single process can also use a serial triangulation.
  if (!simplices && Utilities::MPI::n_mpi_processes(communicator) == 1)
    test(serial_tria, FE_DGQ<dim>(1), false);
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  for (const bool simplices : {false, true})
    {
      test<2>(simplices);
      test<3>(simplices);
    }
}
