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

// Read meshes in a program that uses Gmsh itself. The files have a view, that
// is, data for post-processing. Its name is the same as that of a view of the
// program, and its time step is one that the view of the program does not have,
// so that Gmsh would put both into one view. The models, the view and the
// options of the program must stay as they are, also if the mesh is rejected.

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

#include <deal.II/grid/tria.h>

#include <gmsh.h>
#include <gmsh_polytopal_io.h>

#include <iostream>
#include <string>
#include <vector>

using namespace dealii;

// Create a mesh with one or several polygons that have the same five nodes, and
// a view with the values 1 to 5 at the nodes.
int
create_mesh_and_view(const std::string &name_of_model,
                     const unsigned int n_polygons,
                     const std::string &name_of_view,
                     const int          time_step)
{
  gmsh::model::add(name_of_model);
  gmsh::model::addDiscreteEntity(2, 1);
  gmsh::model::mesh::addNodes(2,
                              1,
                              {1, 2, 3, 4, 5},
                              {0, 0, 0, 2, 0, 0, 2, 1, 0, 1, 2, 0, 0, 1, 0});
  for (unsigned int i = 1; i <= n_polygons; ++i)
    gmsh::model::mesh::addPolygons(1, {i}, {1, 2, 3, 4, 5}, {5});

  const int view = gmsh::view::add(name_of_view);
  gmsh::view::addModelData(view,
                           time_step,
                           name_of_model,
                           "NodeData",
                           {1, 2, 3, 4, 5},
                           {{1}, {2}, {3}, {4}, {5}});
  return view;
}



// Write a mesh and a view to a file and remove them from Gmsh.
void
write_msh(const unsigned int n_polygons, const std::string &file_name)
{
  const int view = create_mesh_and_view("file", n_polygons, "solution", 1);
  gmsh::view::write(view, file_name);
  gmsh::view::remove(view);
  gmsh::model::remove();
}



void
print_state_of_gmsh(const int view)
{
  std::string name_of_model, name_of_view;
  gmsh::model::getCurrent(name_of_model);
  gmsh::view::option::getString(view, "Name", name_of_view);

  std::vector<std::string> models;
  gmsh::model::list(models);
  std::vector<int> views;
  gmsh::view::getTags(views);
  double n_time_steps = 0, maximum = 0;
  gmsh::view::option::getNumber(view, "NbTimeStep", n_time_steps);
  gmsh::view::option::getNumber(view, "Max", maximum);

  std::cout << "  model " << name_of_model << " of " << models.size()
            << ", view " << name_of_view << " of " << views.size() << " with "
            << n_time_steps << " time step and maximum " << maximum
            << std::endl;
  for (const std::string option :
       {"General.AbortOnError", "General.Terminal", "General.Verbosity"})
    {
      double value = 0;
      gmsh::option::getNumber(option, value);
      std::cout << "  " << option << " = " << value << std::endl;
    }
}



int
main(int argc, char *argv[])
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  deal_II_exceptions::disable_abort_on_exception();

  gmsh::initialize(0, nullptr, false);

  // read_msh() sets these options to other values while it runs.
  gmsh::option::setNumber("General.AbortOnError", 2);
  gmsh::option::setNumber("General.Terminal", 1);
  gmsh::option::setNumber("General.Verbosity", 1);

  write_msh(1, "mesh.msh");
  write_msh(2, "overlapping.msh");

  const int view = create_mesh_and_view("program", 1, "solution", 0);
  gmsh::model::add("other");
  gmsh::model::setCurrent("program");
  std::cout << "At the beginning" << std::endl;
  print_state_of_gmsh(view);

  for (const std::string file_name : {"mesh.msh", "overlapping.msh"})
    {
      std::cout << file_name << std::endl;
      try
        {
          Triangulation<2> tria;
          const auto polytopes = GmshPolytopalIO::read_msh(file_name, tria);
          std::cout << "  area " << polytopes.domain_measure << std::endl;
        }
      catch (const ExceptionBase &exception)
        {
          exception.print_info(std::cout);
        }
      print_state_of_gmsh(view);
    }

  // Use the view.
  gmsh::view::write(view, "view.msh");
  gmsh::finalize();
  std::cout << "End" << std::endl;
}
