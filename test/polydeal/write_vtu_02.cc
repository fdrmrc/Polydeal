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

// Write a time series with PolyUtils::write_vtu_with_pvtu_record() and
// DataOutBase::write_pvd_record(), with a different compression in each step.

#include <deal.II/base/data_out_base.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/lac/la_parallel_vector.h>

#include <agglomeration_handler.h>
#include <poly_data_out.h>
#include <vtkXMLPUnstructuredGridReader.h>

#include <fstream>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace dealii;

int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  const MPI_Comm                   comm = MPI_COMM_WORLD;

  // Each process has one polytope.
  parallel::distributed::Triangulation<2> tria(comm);
  GridGenerator::hyper_cube(tria);
  tria.refine_global(3);
  const MappingQ1<2>        mapping;
  const GridTools::Cache<2> cached_tria(tria, mapping);
  AgglomerationHandler<2>   ah(cached_tria);
  std::vector<typename Triangulation<2>::active_cell_iterator> cells;
  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      cells.push_back(cell);
  ah.define_agglomerate(cells);
  ah.initialize_fe_values(QGauss<2>(2));
  ah.distribute_agglomerated_dofs(FE_DGQ<2>(1));

  // The solution is equal to the time.
  LinearAlgebra::distributed::Vector<double> solution(
    ah.agglo_dh.locally_owned_dofs(), comm);
  std::vector<std::pair<double, std::string>> times_and_names;
  for (unsigned int step = 0; step < 3; ++step)
    {
      const double time = 0.25 * step;
      solution          = time;
      times_and_names.emplace_back(
        time,
        PolyUtils::write_vtu_with_pvtu_record(
          ah, solution, {"u"}, "./", "solution", step, comm, 4, 2, step));
    }
  MPI_Barrier(comm);
  if (Utilities::MPI::this_mpi_process(comm) != 0)
    return 0;

  std::ofstream output("solution.pvd");
  DataOutBase::write_pvd_record(output, times_and_names);
  output.close();
  std::ifstream pvd("solution.pvd");
  for (std::string line; std::getline(pvd, line);)
    if (line.find("DataSet") != std::string::npos)
      std::cout << line << std::endl;

  for (const auto &[time, name] : times_and_names)
    {
      std::ifstream     vtu(name.substr(0, name.rfind('.')) + ".0.vtu");
      std::string       line;
      const std::string compressor = "compressor=\"vtkZLibDataCompressor\"";
      while (line.find("<VTKFile") == std::string::npos &&
             std::getline(vtu, line))
        ;
      vtkNew<vtkXMLPUnstructuredGridReader> reader;
      reader->SetFileName(name.c_str());
      reader->Update();
      const double *range =
        reader->GetOutput()->GetPointData()->GetArray("u")->GetRange();
      std::cout << name << ": compressed with ZLib: "
                << (line.find(compressor) != std::string::npos ? "yes" : "no")
                << ", u from " << range[0] << " to " << range[1] << std::endl;
    }

  std::cout << std::ifstream(times_and_names.back().second).rdbuf();

  return 0;
}
