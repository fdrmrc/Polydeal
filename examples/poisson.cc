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


#include <deal.II/fe/fe_dgp.h>
#include <deal.II/fe/mapping_fe.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>

#include <deal.II/numerics/data_out.h>

#include <agglomeration_handler.h>
#include <fe_polytope_interface_values.h>
#include <fe_polytope_values.h>
#include <poly_utils.h>

#include <algorithm>
#include <chrono>

#define HEX TRUE

struct ConvergenceInfo
{
  ConvergenceInfo() = default;
  void
  add(const std::pair<types::global_dof_index, std::pair<double, double>>
        &dofs_and_errs)
  {
    vec_data.push_back(dofs_and_errs);
  }



  void
  print()
  {
    Assert(vec_data.size() > 0, ExcInternalError());
    for (const auto &dof_and_errs : vec_data)
      std::cout << std::left << std::setw(24) << std::scientific
                << "N DoFs: " << dof_and_errs.first << std::endl;

    for (const auto &dof_and_errs : vec_data)
      std::cout << std::left << std::setw(24) << std::scientific
                << "L2 error: " << dof_and_errs.second.first << std::endl;
    for (const auto &dof_and_errs : vec_data)
      std::cout << std::left << std::setw(24) << std::scientific
                << "H1 error: " << dof_and_errs.second.second << std::endl;
  }



  std::vector<std::pair<types::global_dof_index, std::pair<double, double>>>
    vec_data;
};



enum class GridType
{
  grid_generator, // hyper_cube or hyper_ball
  unstructured    // square generated with gmsh, unstructured
};



enum class PartitionerType
{
  metis,
  rtree,
  no_partition
};



enum SolutionType
{
  linear,      // x+y-1
  quadratic,   // x^2+y^2-1
  product,     // xy(x-1)(y-1)
  product_sine // sin(pi*x)*sin(pi*y)
};



template <int dim>
class RightHandSide : public Function<dim>
{
public:
  RightHandSide(const SolutionType &sol_type = SolutionType::linear)
    : Function<dim>()
  {
    solution_type = sol_type;
  }

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/) const override;

private:
  SolutionType solution_type;
};



template <int dim>
void
RightHandSide<dim>::value_list(const std::vector<Point<dim>> &points,
                               std::vector<double>           &values,
                               const unsigned int /*component*/) const
{
  if (solution_type == SolutionType::linear)
    {
      for (unsigned int i = 0; i < values.size(); ++i)
        values[i] = 0.; // Laplacian of linear function
    }
  else if (solution_type == SolutionType::quadratic)
    {
      for (unsigned int i = 0; i < values.size(); ++i)
        values[i] = -4.; // quadratic (radial) solution
    }
  else if (solution_type == SolutionType::product)
    {
      for (unsigned int i = 0; i < values.size(); ++i)
        values[i] = -2. * points[i][0] * (points[i][0] - 1.) -
                    2. * points[i][1] * (points[i][1] - 1.);
    }
  else if (solution_type == SolutionType::product_sine)
    {
      // 2pi^2*sin(pi*x)*sin(pi*y)
      for (unsigned int i = 0; i < values.size(); ++i)
        values[i] = 2. * numbers::PI * numbers::PI *
                    std::sin(numbers::PI * points[i][0]) *
                    std::sin(numbers::PI * points[i][1]);
    }
  else
    {
      Assert(false, ExcNotImplemented());
    }
}



template <int dim>
class SolutionLinear : public Function<dim>
{
public:
  SolutionLinear()
    : Function<dim>()
  {}

  virtual double
  value(const Point<dim> &p, const unsigned int component = 0) const override;

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/) const override;

  virtual Tensor<1, dim>
  gradient(const Point<dim>  &p,
           const unsigned int component = 0) const override;
};

template <int dim>
double
SolutionLinear<dim>::value(const Point<dim> &p, const unsigned int) const
{
  double sum = 0;
  for (unsigned int d = 0; d < dim; ++d)
    sum += p[d];

  return sum - 1; // p[0]+p[1]+p[2]-1
}

template <int dim>
Tensor<1, dim>
SolutionLinear<dim>::gradient(const Point<dim> &p, const unsigned int) const
{
  (void)p;
  Tensor<1, dim> return_value;
  for (unsigned int d = 0; d < dim; ++d)
    return_value[d] = 0.;
  return return_value;
}


template <int dim>
void
SolutionLinear<dim>::value_list(const std::vector<Point<dim>> &points,
                                std::vector<double>           &values,
                                const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = this->value(points[i]);
}



template <int dim>
class SolutionQuadratic : public Function<dim>
{
public:
  SolutionQuadratic()
    : Function<dim>()
  {
    Assert(dim == 2, ExcNotImplemented());
  }

  virtual double
  value(const Point<dim> &p, const unsigned int component = 0) const override;

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/) const override;

  virtual Tensor<1, dim>
  gradient(const Point<dim>  &p,
           const unsigned int component = 0) const override;
};

template <int dim>
double
SolutionQuadratic<dim>::value(const Point<dim> &p, const unsigned int) const
{
  return p[0] * p[0] + p[1] * p[1] - 1; // ball, radial solution
}

template <int dim>
Tensor<1, dim>
SolutionQuadratic<dim>::gradient(const Point<dim> &p, const unsigned int) const
{
  Tensor<1, dim> return_value;
  return_value[0] = 2. * p[0];
  return_value[1] = 2. * p[1];
  return return_value;
}


template <int dim>
void
SolutionQuadratic<dim>::value_list(const std::vector<Point<dim>> &points,
                                   std::vector<double>           &values,
                                   const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = this->value(points[i]);
}



template <int dim>
class SolutionProduct : public Function<dim>
{
public:
  SolutionProduct()
    : Function<dim>()
  {
    Assert(dim == 2, ExcNotImplemented());
  }

  virtual double
  value(const Point<dim> &p, const unsigned int component = 0) const override;

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/) const override;

  virtual Tensor<1, dim>
  gradient(const Point<dim>  &p,
           const unsigned int component = 0) const override;

  virtual void
  gradient_list(const std::vector<Point<dim>> &points,
                std::vector<Tensor<1, dim>>   &gradients,
                const unsigned int /*component*/) const override;
};

template <int dim>
double
SolutionProduct<dim>::value(const Point<dim> &p, const unsigned int) const
{
  return p[0] * (p[0] - 1.) * p[1] * (p[1] - 1.); // square
}

template <int dim>
Tensor<1, dim>
SolutionProduct<dim>::gradient(const Point<dim> &p, const unsigned int) const
{
  Tensor<1, dim> return_value;
  return_value[0] = (-1 + 2 * p[0]) * (-1 + p[1]) * p[1];
  return_value[1] = (-1 + 2 * p[1]) * (-1 + p[0]) * p[0];
  return return_value;
}


template <int dim>
void
SolutionProduct<dim>::value_list(const std::vector<Point<dim>> &points,
                                 std::vector<double>           &values,
                                 const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = this->value(points[i]);
}



template <int dim>
void
SolutionProduct<dim>::gradient_list(const std::vector<Point<dim>> &points,
                                    std::vector<Tensor<1, dim>>   &gradients,
                                    const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < gradients.size(); ++i)
    gradients[i] = this->gradient(points[i]);
}



template <int dim>
class SolutionProductSine : public Function<dim>
{
public:
  SolutionProductSine()
    : Function<dim>()
  {
    Assert(dim == 2, ExcNotImplemented());
  }

  virtual double
  value(const Point<dim> &p, const unsigned int component = 0) const override;

  virtual void
  value_list(const std::vector<Point<dim>> &points,
             std::vector<double>           &values,
             const unsigned int /*component*/) const override;

  virtual Tensor<1, dim>
  gradient(const Point<dim>  &p,
           const unsigned int component = 0) const override;
};

template <int dim>
double
SolutionProductSine<dim>::value(const Point<dim> &p, const unsigned int) const
{
  return std::sin(numbers::PI * p[0]) * std::sin(numbers::PI * p[1]);
}

template <int dim>
Tensor<1, dim>
SolutionProductSine<dim>::gradient(const Point<dim> &p,
                                   const unsigned int) const
{
  Tensor<1, dim> return_value;
  return_value[0] =
    numbers::PI * std::cos(numbers::PI * p[0]) * std::sin(numbers::PI * p[1]);
  return_value[1] =
    numbers::PI * std::cos(numbers::PI * p[1]) * std::sin(numbers::PI * p[0]);
  return return_value;
}


template <int dim>
void
SolutionProductSine<dim>::value_list(const std::vector<Point<dim>> &points,
                                     std::vector<double>           &values,
                                     const unsigned int /*component*/) const
{
  for (unsigned int i = 0; i < values.size(); ++i)
    values[i] = this->value(points[i]);
}



template <int dim>
class Poisson
{
private:
  void
  make_grid();
  void
  setup_agglomeration();
  void
  assemble_system();
  void
  solve();
  void
  output_results();


  Triangulation<dim> tria;
#ifdef HEX
  MappingQ1<dim>  mapping;
  FE_DGP<dim>     dg_fe;
  QGauss<dim>     quadrature;
  QGauss<dim - 1> face_quadrature;
#else
  MappingFE<dim>         mapping;
  FE_SimplexDGP<dim>     dg_fe;
  QGaussSimplex<dim>     quadrature;
  QGaussSimplex<dim - 1> face_quadrature;
#endif
  std::unique_ptr<AgglomerationHandler<dim>> ah;
  AffineConstraints<double>                  constraints;
  SparsityPattern                            sparsity;
  DynamicSparsityPattern                     dsp;
  SparseMatrix<double>                       system_matrix;
  Vector<double>                             solution;
  Vector<double>                             system_rhs;
  std::unique_ptr<GridTools::Cache<dim>>     cached_tria;
  std::unique_ptr<const Function<dim>>       rhs_function;
  std::unique_ptr<const Function<dim>>       analytical_solution;

public:
  Poisson(const GridType        &grid_type        = GridType::grid_generator,
          const PartitionerType &partitioner_type = PartitionerType::rtree,
          const SolutionType    &solution_type    = SolutionType::linear,
          const unsigned int                      = 0,
          const unsigned int                      = 0,
          const unsigned int fe_degree            = 1);
  void
  run();

  types::global_dof_index
  get_n_dofs() const;

  std::pair<double, double>
  get_error() const;

  GridType        grid_type;
  PartitionerType partitioner_type;
  SolutionType    solution_type;
  unsigned int    extraction_level;
  unsigned int    n_subdomains;
  double penalty_constant = 60.; // 10*(p+1)(p+d) for p = 1 and d = 2 => 60
  double l2_err;
  double semih1_err;
};



template <int dim>
Poisson<dim>::Poisson(const GridType        &grid_type,
                      const PartitionerType &partitioner_type,
                      const SolutionType    &solution_type,
                      const unsigned int     extraction_level,
                      const unsigned int     n_subdomains,
                      const unsigned int     fe_degree)
  :
#ifdef HEX
  mapping()
#else
  mapping(FE_SimplexP<dim>{1})
#endif
  , dg_fe(fe_degree)
  , quadrature(fe_degree + 1)
  , face_quadrature(fe_degree + 1)
  , grid_type(grid_type)
  , partitioner_type(partitioner_type)
  , solution_type(solution_type)
  , extraction_level(extraction_level)
  , n_subdomains(n_subdomains)
  , penalty_constant(10. * (fe_degree + 1) * (fe_degree + dim))
{
  // Initialize manufactured solution
  if (solution_type == SolutionType::linear)
    analytical_solution = std::make_unique<SolutionLinear<dim>>();
  else if (solution_type == SolutionType::quadratic)
    analytical_solution = std::make_unique<SolutionQuadratic<dim>>();
  else if (solution_type == SolutionType::product)
    analytical_solution = std::make_unique<SolutionProduct<dim>>();
  else if (solution_type == SolutionType::product_sine)
    analytical_solution = std::make_unique<SolutionProductSine<dim>>();

  rhs_function = std::make_unique<const RightHandSide<dim>>(solution_type);
  constraints.close();
}

template <int dim>
void
Poisson<dim>::make_grid()
{
  GridIn<dim> grid_in;
  if (grid_type == GridType::unstructured)
    {
      if constexpr (dim == 2)
        {
          grid_in.attach_triangulation(tria);
#ifdef HEX
          std::ifstream gmsh_file(
            "../../meshes/t3.msh"); // unstructured square made by triangles
#else
          std::ifstream gmsh_file(
            "../../meshes/square_simplex_coarser.msh"); // unstructured square
                                                        // made by triangles
#endif
          grid_in.read_msh(gmsh_file);
          tria.refine_global(2); // 4
        }
      else if constexpr (dim == 3)
        {
          grid_in.attach_triangulation(tria);
#ifdef HEX
          std::ifstream filename("../../meshes/piston_3.inp"); // piston mesh
          grid_in.read_abaqus(filename);
#else
          std::ifstream filename(
            "../../meshes/gray_level_image1.vtk"); // liver or brain domain
          grid_in.read_vtk(filename);

#endif
        }
    }
  else
    {
#ifdef HEX
      GridGenerator::hyper_cube(tria, 0., 1.);
      tria.refine_global(4);
#else
      Triangulation<dim> tria_hex;
      GridGenerator::hyper_cube(tria_hex, 0., 1.);
      tria_hex.refine_global(4);
      GridGenerator::convert_hypercube_to_simplex_mesh(tria_hex, tria);
#endif
    }
  std::cout << "Size of tria: " << tria.n_active_cells() << std::endl;
  cached_tria = std::make_unique<GridTools::Cache<dim>>(tria, mapping);
  ah          = std::make_unique<AgglomerationHandler<dim>>(*cached_tria);

  if (partitioner_type == PartitionerType::metis)
    {
      // Partition the triangulation with graph partitioner.
      auto start = std::chrono::system_clock::now();
      GridTools::partition_triangulation(n_subdomains,
                                         tria,
                                         SparsityTools::Partitioner::metis);

      std::vector<
        std::vector<typename Triangulation<dim>::active_cell_iterator>>
        cells_per_subdomain(n_subdomains);
      for (const auto &cell : tria.active_cell_iterators())
        cells_per_subdomain[cell->subdomain_id()].push_back(cell);

      // For every subdomain, agglomerate elements together
      for (std::size_t i = 0; i < n_subdomains; ++i)
        ah->define_agglomerate(cells_per_subdomain[i]);


      std::chrono::duration<double> wctduration =
        (std::chrono::system_clock::now() - start);
      std::cout << "METIS built in " << wctduration.count()
                << " seconds [Wall Clock]" << std::endl;
    }
  else if (partitioner_type == PartitionerType::rtree)
    {
      // Partition with Rtree

      namespace bgi = boost::geometry::index;
      static constexpr unsigned int max_elem_per_node =
        PolyUtils::constexpr_pow(2, dim); // 2^dim
      std::vector<std::pair<BoundingBox<dim>,
                            typename Triangulation<dim>::active_cell_iterator>>
                   boxes(tria.n_active_cells());
      unsigned int i = 0;
      for (const auto &cell : tria.active_cell_iterators())
        boxes[i++] = std::make_pair(mapping.get_bounding_box(cell), cell);

      auto start = std::chrono::system_clock::now();
      auto tree  = pack_rtree<bgi::rstar<max_elem_per_node>>(boxes);
      std::cout << "Total number of available levels: " << n_levels(tree)
                << std::endl;

#ifdef AGGLO_DEBUG
      // boost::geometry::index::detail::rtree::utilities::print(std::cout,
      // tree);
      Assert(n_levels(tree) >= 2,
             ExcMessage("At least two levels are needed."));
#endif

      CellsAgglomerator<dim, decltype(tree)> agglomerator{tree,
                                                          extraction_level};
      const auto vec_agglomerates = agglomerator.extract_agglomerates();
      // ah->connect_hierarchy(agglomerator);

      // Flag elements for agglomeration
      for (const auto &agglo : vec_agglomerates)
        ah->define_agglomerate(agglo);

      std::chrono::duration<double> wctduration =
        (std::chrono::system_clock::now() - start);
      std::cout << "R-tree agglomerates built in " << wctduration.count()
                << " seconds [Wall Clock]" << std::endl;

      // Check number of agglomerates
      if constexpr (dim == 2)
        {
#ifdef AGGLO_DEBUG
          for (unsigned int j = 0; j < n_subdomains; ++j)
            std::cout << GridTools::count_cells_with_subdomain_association(tria,
                                                                           j)
                      << " cells have subdomain " + std::to_string(j)
                      << std::endl;
#endif
          GridOut           grid_out_svg;
          GridOutFlags::Svg svg_flags;
          svg_flags.background     = GridOutFlags::Svg::Background::transparent;
          svg_flags.line_thickness = 1;
          svg_flags.boundary_line_thickness = 1;
          svg_flags.label_subdomain_id      = true;
          svg_flags.coloring =
            GridOutFlags::Svg::subdomain_id; // GridOutFlags::Svg::none
          grid_out_svg.set_flags(svg_flags);
          std::string   grid_type = "agglomerated_grid";
          std::ofstream out(grid_type + ".svg");
          grid_out_svg.write_svg(tria, out);
        }
    }
  else if (partitioner_type == PartitionerType::no_partition)
    {
    }
  else
    {
      Assert(false, ExcMessage("Wrong partitioning."));
    }
  n_subdomains = ah->n_agglomerates();
  std::cout << "N subdomains = " << n_subdomains << std::endl;
}

template <int dim>
void
Poisson<dim>::setup_agglomeration()
{
  if (partitioner_type == PartitionerType::no_partition)
    {
      // No partitioning means that each cell is a master cell
      for (const auto &cell : tria.active_cell_iterators())
        ah->define_agglomerate({cell});
    }

  ah->distribute_agglomerated_dofs(dg_fe);
  ah->create_agglomeration_sparsity_pattern(dsp);
  sparsity.copy_from(dsp);

  {
    std::string partitioner;
    if (partitioner_type == PartitionerType::metis)
      partitioner = "metis";
    else if (partitioner_type == PartitionerType::rtree)
      partitioner = "rtree";
    else
      partitioner = "no_partitioning";

    const std::string filename =
      "grid" + partitioner + "_" + std::to_string(n_subdomains) + ".vtu";
    std::ofstream output(filename);

    DataOut<dim> data_out;
    data_out.attach_dof_handler(ah->agglo_dh);

    Vector<float> agglomerated(tria.n_active_cells());
    Vector<float> agglo_idx(tria.n_active_cells());
    for (const auto &cell : tria.active_cell_iterators())
      {
        agglomerated[cell->active_cell_index()] =
          ah->get_relationships()[cell->active_cell_index()];
        agglo_idx[cell->active_cell_index()] = cell->subdomain_id();
      }
    data_out.add_data_vector(agglomerated,
                             "agglo_relationships",
                             DataOut<dim>::type_cell_data);
    data_out.add_data_vector(agglo_idx,
                             "agglomerated_idx",
                             DataOut<dim>::type_cell_data);
    data_out.build_patches(mapping);
    data_out.write_vtu(output);
  }
}



template <int dim>
void
Poisson<dim>::assemble_system()
{
  system_matrix.reinit(sparsity);
  solution.reinit(ah->n_dofs());
  system_rhs.reinit(ah->n_dofs());

  // As in deal.II, the mapping and the quadratures are those of the cells. The
  // polytopes are made of these cells.
  FEPolytopeValues<dim>          fe_values(mapping,
                                           dg_fe,
                                           quadrature,
                                           update_values | update_gradients |
                                             update_quadrature_points |
                                             update_JxW_values);
  FEPolytopeInterfaceValues<dim> fe_iv(mapping,
                                       dg_fe,
                                       face_quadrature,
                                       update_values | update_gradients |
                                         update_quadrature_points |
                                         update_normal_vectors |
                                         update_JxW_values);

  const unsigned int dofs_per_cell = ah->n_dofs_per_cell();
  std::cout << "DoFs per cell: " << dofs_per_cell << std::endl;

  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double>     cell_rhs(dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  // A face has the degrees of freedom of one or two polytopes. These objects
  // get their size below.
  FullMatrix<double> face_matrix;
  Vector<double>     face_rhs;

  for (const auto &polytope : ah->polytope_iterators())
    {
#ifdef AGGLO_DEBUG
      std::cout << "Polytope with idx: " << polytope->index() << std::endl;
#endif
      cell_matrix = 0;
      cell_rhs    = 0;
      fe_values.reinit(polytope);

      std::vector<double> rhs(fe_values.n_quadrature_points());
      rhs_function->value_list(fe_values.get_quadrature_points(), rhs);

      for (const unsigned int q_index : fe_values.quadrature_point_indices())
        for (const unsigned int i : fe_values.dof_indices())
          {
            for (const unsigned int j : fe_values.dof_indices())
              cell_matrix(i, j) += fe_values.shape_grad(i, q_index) *
                                   fe_values.shape_grad(j, q_index) *
                                   fe_values.JxW(q_index);
            cell_rhs(i) += fe_values.shape_value(i, q_index) * rhs[q_index] *
                           fe_values.JxW(q_index);
          }

      polytope->get_dof_indices(local_dof_indices);
      constraints.distribute_local_to_global(
        cell_matrix, cell_rhs, local_dof_indices, system_matrix, system_rhs);

      // Face terms
      const unsigned int n_faces = polytope->n_faces();
      AssertThrow(n_faces > 0,
                  ExcMessage(
                    "Invalid element: at least 4 faces are required."));

#ifdef AGGLO_DEBUG
      std::cout << "Face loop for " << polytope->index() << std::endl;
      std::cout << "n faces = " << n_faces << std::endl;
#endif

      const double penalty = penalty_constant / polytope->diameter();
      for (unsigned int f = 0; f < n_faces; ++f)
        {
          // This is necessary to loop over internal faces only once.
          if (!polytope->at_boundary(f) &&
              polytope->neighbor(f)->index() < polytope->index())
            continue;

          fe_iv.reinit(polytope, f);
          const unsigned int n_face_dofs = fe_iv.n_current_interface_dofs();
          face_matrix.reinit(n_face_dofs, n_face_dofs);
          face_rhs.reinit(n_face_dofs);

          // At the boundary, the jump and the average are the value itself. The
          // terms are then those of Nitsche's method.
          for (const unsigned int q_index : fe_iv.quadrature_point_indices())
            {
              const Tensor<1, dim> &normal = fe_iv.normal_vector(q_index);
              for (const unsigned int i : fe_iv.dof_indices())
                for (const unsigned int j : fe_iv.dof_indices())
                  face_matrix(i, j) +=
                    (-fe_iv.jump_in_shape_values(i, q_index) *
                       fe_iv.average_of_shape_gradients(j, q_index) * normal -
                     fe_iv.average_of_shape_gradients(i, q_index) * normal *
                       fe_iv.jump_in_shape_values(j, q_index) +
                     penalty * fe_iv.jump_in_shape_values(i, q_index) *
                       fe_iv.jump_in_shape_values(j, q_index)) *
                    fe_iv.JxW(q_index);
            }

          if (fe_iv.at_boundary())
            {
              std::vector<double> boundary_values(fe_iv.n_quadrature_points());
              analytical_solution->value_list(fe_iv.get_quadrature_points(),
                                              boundary_values);

              for (const unsigned int q_index :
                   fe_iv.quadrature_point_indices())
                for (const unsigned int i : fe_iv.dof_indices())
                  face_rhs(i) +=
                    (penalty * fe_iv.jump_in_shape_values(i, q_index) -
                     fe_iv.average_of_shape_gradients(i, q_index) *
                       fe_iv.normal_vector(q_index)) *
                    boundary_values[q_index] * fe_iv.JxW(q_index);
            }

          constraints.distribute_local_to_global(
            face_matrix,
            face_rhs,
            fe_iv.get_interface_dof_indices(),
            system_matrix,
            system_rhs);
        } // Loop over faces of current cell
    } // Loop over cells
}



template <int dim>
void
Poisson<dim>::solve()
{
  SparseDirectUMFPACK A_direct;
  A_direct.initialize(system_matrix);
  A_direct.vmult(solution, system_rhs);
}



template <int dim>
void
Poisson<dim>::output_results()
{
  {
    std::string partitioner;
    if (partitioner_type == PartitionerType::metis)
      partitioner = "metis";
    else if (partitioner_type == PartitionerType::rtree)
      partitioner = "rtree";
    else
      partitioner = "no_partitioning";

    const std::string filename = "interpolated_solution" + partitioner + "_" +
                                 std::to_string(n_subdomains) + ".vtu";
    std::ofstream     output(filename);

    DataOut<dim>   data_out;
    Vector<double> interpolated_solution;
    PolyUtils::interpolate_to_fine_grid(*ah,
                                        interpolated_solution,
                                        solution,
                                        true /*on_the_fly*/);
    data_out.attach_dof_handler(ah->output_dh);
    data_out.add_data_vector(interpolated_solution,
                             "u",
                             DataOut<dim>::type_dof_data);

    Vector<float> agglo_idx(tria.n_active_cells());

    // Mark fine cells belonging to the same agglomerate.
    for (const auto &polytope : ah->polytope_iterators())
      {
        const types::global_cell_index polytope_index = polytope->index();
        const auto &patch_of_cells = polytope->get_agglomerate(); // fine cells
        // Flag them
        for (const auto &cell : patch_of_cells)
          agglo_idx[cell->active_cell_index()] = polytope_index;
      }

    // Old way, here just for completeness
    // for (const auto &cell : tria.active_cell_iterators())
    // {
    //   agglomerated[cell->active_cell_index()] =
    //     ah->get_relationships()[cell->active_cell_index()];
    //   agglo_idx[cell->active_cell_index()] = cell->subdomain_id();
    // }

    data_out.add_data_vector(agglo_idx,
                             "agglo_idx",
                             DataOut<dim>::type_cell_data);

    data_out.build_patches(mapping);
    data_out.write_vtu(output);

    // Compute L2 and semiH1 norm of error
    std::vector<double> errors;
    PolyUtils::compute_global_error(*ah,
                                    solution,
                                    *analytical_solution,
                                    quadrature,
                                    {VectorTools::L2_norm,
                                     VectorTools::H1_seminorm},
                                    errors);
    l2_err     = errors[0];
    semih1_err = errors[1];
    std::cout << "Error (L2): " << l2_err << std::endl;
    std::cout << "Error (H1): " << semih1_err << std::endl;
  }
}



template <int dim>
inline types::global_dof_index
Poisson<dim>::get_n_dofs() const
{
  return ah->n_dofs();
}



template <int dim>
inline std::pair<double, double>
Poisson<dim>::get_error() const
{
  return std::make_pair(l2_err, semih1_err);
}



template <int dim>
void
Poisson<dim>::run()
{
  make_grid();
  setup_agglomeration();
  auto start = std::chrono::high_resolution_clock::now();
  assemble_system();
  auto stop = std::chrono::high_resolution_clock::now();
  auto duration =
    std::chrono::duration_cast<std::chrono::microseconds>(stop - start);

  std::cout << "Time taken by assemble_system(): " << duration.count() / 1e6
            << " seconds" << std::endl;
  solve();
  output_results();
}



int
main()
{
  // Testing p-convergence
  ConvergenceInfo convergence_info;
  std::cout << "Testing p-convergence" << std::endl;
  {
#ifdef HEX
    for (unsigned int fe_degree : {1, 2, 3, 4})
#else
    for (unsigned int fe_degree : {1, 2, 3})
#endif
      {
        std::cout << "Fe degree: " << fe_degree << std::endl;
        Poisson<2> poisson_problem{GridType::unstructured,
                                   PartitionerType::metis,
                                   SolutionType::product_sine,
                                   0 /*extraction_level*/,
                                   364,
                                   fe_degree};
        poisson_problem.run();
        convergence_info.add(
          std::make_pair<types::global_dof_index, std::pair<double, double>>(
            poisson_problem.get_n_dofs(), poisson_problem.get_error()));
      }
  }
  convergence_info.print();


  std::cout << std::endl;
  return 0;
}
