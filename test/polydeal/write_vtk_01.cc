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

// Write polytopes with PolyUtils::write_vtk() and read the file again:
//
//   2 2 2 2      Polytope 0 has a hole, which is filled by polytope 1.
//   0 0 0 2      Therefore, its background cells are written. The others are a
//   0 1 0 2      single polygon or polyhedron. In 3D, the top layer is polytope
//   0 0 0 2      3. Only its faces are merged, since polytope 2 is not convex.

#include <deal.II/base/mpi.h>
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/grid/tria.h>

#include <deal.II/lac/vector.h>

#include <agglomeration_handler.h>
#include <poly_data_out.h>
#include <vtkUnstructuredGridReader.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

using namespace dealii;

// A function that the finite element space contains.
double
linear_function(const double x, const double y, const double z)
{
  return 1. + 2. * x + 3. * y + 4. * z;
}



template <int dim>
void
test()
{
  Triangulation<dim> tria;
  GridGenerator::subdivided_hyper_cube(tria, 4, 0., 4.);
  const MappingQ1<dim>        mapping;
  const GridTools::Cache<dim> cached_tria(tria, mapping);
  AgglomerationHandler<dim>   ah(cached_tria);

  std::vector<std::vector<typename Triangulation<dim>::active_cell_iterator>>
    agglomerates(dim + 1);
  for (const auto &cell : tria.active_cell_iterators())
    {
      Point<dim> center_of_hole;
      double     largest_coordinate = 0.;
      for (unsigned int d = 0; d < dim; ++d)
        {
          center_of_hole[d]  = 1.5;
          largest_coordinate = std::max(largest_coordinate, cell->center()[d]);
        }
      if (dim == 3 && cell->center()[dim - 1] > 3.)
        agglomerates[dim].push_back(cell);
      else if (largest_coordinate > 3.)
        agglomerates[2].push_back(cell);
      else if (cell->center().distance(center_of_hole) < 0.1)
        agglomerates[1].push_back(cell);
      else
        agglomerates[0].push_back(cell);
    }
  for (const auto &cells : agglomerates)
    ah.define_agglomerate(cells);

  const FE_DGQ<dim> fe(1);
  ah.distribute_agglomerated_dofs(fe);
  Vector<double>                       solution(ah.n_dofs());
  std::vector<types::global_dof_index> dof_indices(fe.n_dofs_per_cell());
  for (const auto &polytope : ah.polytope_iterators())
    {
      polytope->get_dof_indices(dof_indices);
      for (unsigned int i = 0; i < dof_indices.size(); ++i)
        {
          const Point<dim> p =
            polytope->get_bounding_box().unit_to_real(fe.unit_support_point(i));
          solution(dof_indices[i]) =
            linear_function(p[0], p[1], dim == 3 ? p[dim - 1] : 0.);
        }
    }

  const std::string filename = "polytopes_" + std::to_string(dim) + "d.vtk";
  PolyUtils::write_vtk(ah, solution, {"u"}, filename);

  vtkNew<vtkUnstructuredGridReader> reader;
  reader->SetFileName(filename.c_str());
  reader->ReadAllScalarsOn();
  reader->ReadAllFieldsOn();
  reader->Update();
  vtkUnstructuredGrid *grid = reader->GetOutput();

  const auto get_point = [grid](const vtkIdType i) {
    const double *x = grid->GetPoint(i);
    return Tensor<1, 3>({x[0], x[1], x[2]});
  };

  std::cout << dim << "D" << std::endl;
  for (vtkIdType c = 0; c < grid->GetNumberOfCells(); ++c)
    {
      // Get the points of the polygon, or of all faces in 3D.
      std::vector<std::vector<vtkIdType>> polygons;
      vtkCell                            *cell = grid->GetCell(c);
      for (int f = 0; f < (dim == 2 ? 1 : cell->GetNumberOfFaces()); ++f)
        {
          vtkIdList *ids = (dim == 2 ? cell : cell->GetFace(f))->GetPointIds();
          polygons.emplace_back(ids->begin(), ids->end());
        }

      // With the divergence theorem, the volume of a polyhedron is only right
      // if its faces are closed and seen counterclockwise from outside.
      double measure = 0.;
      for (const auto &polygon : polygons)
        for (unsigned int i = 2; i < polygon.size(); ++i)
          {
            const Tensor<1, 3> p = get_point(polygon[0]);
            const Tensor<1, 3> area =
              0.5 * cross_product_3d(get_point(polygon[i - 1]) - p,
                                     get_point(polygon[i]) - p);
            measure += (dim == 2 ? area[2] : area * p / 3.);
          }

      std::cout << "    polytope "
                << grid->GetCellData()->GetArray("polytope_id")->GetTuple1(c)
                << ": " << cell->GetClassName() << " with "
                << cell->GetNumberOfPoints() << " points, "
                << cell->GetNumberOfFaces() << " faces and measure " << measure
                << std::endl;
    }

  double largest_error = 0.;
  for (vtkIdType i = 0; i < grid->GetNumberOfPoints(); ++i)
    {
      const Tensor<1, 3> p = get_point(i);
      largest_error =
        std::max(largest_error,
                 std::abs(grid->GetPointData()->GetArray("u")->GetTuple1(i) -
                          linear_function(p[0], p[1], p[2])));
    }
  std::cout << "    " << grid->GetNumberOfPoints() << " points, values "
            << (largest_error < 1e-12 ? "correct" : "wrong") << std::endl;
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  test<2>();
  test<3>();

  return 0;
}
