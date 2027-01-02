# polyDEAL (Polytopal Discontinuous Galerkin in deal.II)

[![GitHub CI](https://github.com/fdrmrc/Polydeal/actions/workflows/tests.yml/badge.svg)](https://github.com/fdrmrc/Polydeal/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/fdrmrc/Polydeal/branch/development/graph/badge.svg)](https://codecov.io/gh/fdrmrc/Polydeal)
[![Indent](https://github.com/fdrmrc/Polydeal/actions/workflows/indentation.yml/badge.svg)](https://github.com/fdrmrc/Polydeal/actions/workflows/indentation.yml)
[![Doxygen](https://github.com/fdrmrc/Polydeal/actions/workflows/doxygen.yml/badge.svg)](https://github.com/fdrmrc/Polydeal/actions/workflows/doxygen.yml)
<img align="right" width="150" height="150" src="doc/logo.svg">
[![DOI](https://zenodo.org/badge/550271242.svg)](https://zenodo.org/doi/10.5281/zenodo.11065519)



***PolyDEAL*** is an open source library which provides building blocks for the developement of parallel Polytopal Discontinuous Galerkin methods, using the Finite Element library [**deal.II**](https://dealii.org).



## Getting started and prerequisites

### Toolchain & libraries

| Dependency | Requirement |
| :--- | :--- |
| **CMake** | `>= 3.13.4` |
| **C++17 compiler(s)** | GCC `>= 9.4.0`, Clang `>= 15`, Intel oneAPI `>=2024.0` |
| **OpenMPI** | `>= 4.0.3` |
| **deal.II** | `>= 9.7.0` |
| **Required deal.II libraries** | METIS, p4est, and Trilinos `< 17` with its Epetra packages |

> [!NOTE]
> Build deal.II and its MPI-enabled dependencies with the same MPI implementation.
> See the [deal.II download page](https://www.dealii.org/download.html) and [installation guide](https://www.dealii.org/developer/readme.html).

<details>
<summary><strong>Required deal.II configuration</strong></summary>

Enable **all** of the following options when configuring deal.II:

```text
DEAL_II_WITH_MPI=ON
DEAL_II_WITH_METIS=ON
DEAL_II_WITH_P4EST=ON
DEAL_II_WITH_TRILINOS=ON
```

polyDEAL uses **METIS** to group fine-grid cells into polytopal elements and (with **p4est**) to distribute meshes across MPI processes, while **Trilinos** is used as parallel linear algebra backend. The library also supports novel agglomeration strategies based on [R-trees](https://doi.org/10.1016/j.jcp.2025.113773).

</details>

### Optional libraries

| Dependency | Feature |
| :--- | :--- |
| **Gmsh** `>= 5` | Read [polygonal meshes from Gmsh 5](#polygonal-meshes-from-gmsh-5). |
| **PETSc** | Use PETSc instead of Trilinos as [parallel linear algebra backend](#choosing-the-linear-algebra-backend). |
| **VTK** `>= 9.0` | Write solutions directly on polygons and polyhedra for visualization in ParaView using [`PolyUtils::write_vtk()`](include/poly_data_out.h). |

> [!NOTE]
> Enable Gmsh when configuring **polyDEAL**, and PETSc and VTK when configuring **deal.II**. You can use each feature independently.

<details>
<summary><strong>Optional CMake configuration</strong></summary>

**Gmsh:** Pass these options to CMake when configuring polyDEAL. Set `GMSH_DIR` to the root of the Gmsh SDK.

```text
-DPOLYDEAL_WITH_GMSH=ON
-DGMSH_DIR=/path/to/gmsh-sdk
```

**PETSc:** polyDEAL automatically detects and reports PETSc support in deal.II. To enable it, pass this option when configuring deal.II:

```text
-DDEAL_II_WITH_PETSC=ON
```

**VTK:** polyDEAL automatically detects and reports VTK support in deal.II. If it is absent, polyDEAL still builds without native polytopal export. To enable it, pass this option when configuring deal.II:

```text
-DDEAL_II_WITH_VTK=ON
```

</details>

## Features

| Currently supported |
| :--- |
| Unified interface for 2D and 3D problems |
| Distributed-memory implementation through MPI |
| Parallel agglomerated multigrid support |
| Discontinuous Galerkin spaces of order $p$ |
| Different agglomeration strategies, based on METIS and [R-trees](https://doi.org/10.1016/j.jcp.2025.113773) |
| Integration with [Gmsh](https://gmsh.info) to read polyhedral meshes |

## Building polyDEAL

If deal.II was built with `DebugRelease`, you can build both variants of polyDEAL in one directory.

```bash
git clone git@github.com:fdrmrc/Polydeal.git
cd Polydeal
cmake -S . -B build -DDEAL_II_DIR=/path/to/deal.II -DCMAKE_BUILD_TYPE=DebugRelease
cmake --build build --parallel 4
```

Use `-DCMAKE_BUILD_TYPE=Debug` or `-DCMAKE_BUILD_TYPE=Release` to build a single variant.
On a fresh configuration, omitting `CMAKE_BUILD_TYPE` selects Debug when available and Release otherwise.

| Variant | Library target | Poisson example | CTest suffix |
| :--- | :--- | :--- | :--- |
| Debug | `polydeal.g` | `build/examples/poisson.g` | `.debug` |
| Release | `polydeal` | `build/examples/poisson` | `.release` |

You can build either variant without reconfiguring a `DebugRelease` build.
For example, `cmake --build build --target poisson.g` builds the Debug example and its library.

<details>
<summary><strong>Running the testsuite</strong></summary>

Run the regression tests for all configured variants from the build directory.

```bash
cd build
ctest --output-on-failure
```

In a `DebugRelease` build, use `ctest -R '\.debug$'` or `ctest -R '\.release$'` to select one variant.

The regression tests require `numdiff` on `PATH`, or its installation prefix passed to CMake
as `-DNUMDIFF_DIR=/path/to/numdiff`.

</details>

### VS Code Dev Container
Alternatively, you can install Docker and the [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers), then run **Dev Containers: Reopen in Container** in VS Code. The [container](.devcontainer/devcontainer.json) includes **deal.II 9.8.0**. Once CMake finishes configuring, run:

```bash
cmake --build build-container
ctest --test-dir build-container --output-on-failure
```

### Examples
Example applications are shown in the ```examples/``` directory. To build and run one of the examples, say ```diffusion_reaction.cc```, it is sufficient the following:
```bash
cmake --build build --target diffusion_reaction
cd build/examples
mpirun -np 2 ./diffusion_reaction
```

For Debug, use `diffusion_reaction.g` as both the target and executable name.

### Choosing the linear algebra backend
Trilinos is always required to build polyDEAL, while PETSc is optional. To use PETSc instead, define the macro ```#define FORCE_USE_OF_PETSC``` at the top of the file, similar to [step-40](https://dealii.org/current/doxygen/deal.II/step_40.html) of deal.II.


## About grids and post-processing
Polygonal or polyhedral grids can be generated through agglomeration. To give an example in 2D, below (on the left) a polygonal grid associated to the unit ball on which you can define a Discontinous Galerkin space. The 3D case is completely analogous. On the right, a polygonal grid made by Voronoi polygons.

<p align="center">
  <a href="meshes/polygonmetis_80.png"><img src="meshes/polygonmetis_80_preview.png" width="48%" alt="METIS polygonal grid"></a>
  <a href="meshes/polygon_voronoi_143.pdf"><img src="meshes/polygon_voronoi_143.png" width="48%" alt="Voronoi polygonal grid"></a>
</p>

The (discontinuous) Finite Element space is defined on the bounding box of each agglomerate (or polytope). In order to visualize the solution, carry out convergence tests, and other post-processing issues, the solution computed on the polytopal grid can be interpolated onto the underlying fine mesh composed of standard shapes such as quadrilaterals, hexahedra, or simplices. 

Alternatively, with [VTK support](#optional-libraries) enabled, you can export the solution directly on the native polytopal grid and visualize it in ParaView without interpolating it onto the underlying fine mesh.





### Polygonal meshes from Gmsh 5
Starting with version 5, [Gmsh](https://gmsh.info) generates meshes with polygons, for example Voronoi meshes, and stores them in MSH 4.2 files. With the optional Gmsh support enabled, polyDEAL reads these files. To build the library with Gmsh:
<!-- : the triangles that Gmsh stores for each polygon become the underlying fine mesh, and each polygon becomes one agglomerate. -->
<!-- 
**1. Get Gmsh.** Download the Software Development Kit (SDK), which has the library, the C++ header and the Python module, and unpack it anywhere. This does not replace other versions of Gmsh on your machine:
```bash
wget https://gmsh.info/bin/Linux/gmsh-5.0.0-Linux64-sdk.tgz
tar -xzf gmsh-5.0.0-Linux64-sdk.tgz
export GMSH_DIR=$PWD/gmsh-5.0.0-Linux64-sdk
```
Versions for other systems are on the [download page](https://gmsh.info/#Download). The library needs some graphics libraries, which servers and containers may not have. On Ubuntu, they are in the packages `libgl1 libglu1-mesa libxft2 libxinerama1 libxcursor1 libxfixes3 libfontconfig1`. -->
```bash
cmake -S . -B build -DDEAL_II_DIR=/path/to/deal.II -DPOLYDEAL_WITH_GMSH=ON -DGMSH_DIR="$GMSH_DIR"
cmake --build build --parallel 4
```
Without `POLYDEAL_WITH_GMSH`, which is off by default, Gmsh is not needed at all. If your **deal.II** library is linked to Gmsh, it must be the same version.

<!-- **3. Generate the meshes.** This script writes five Voronoi meshes of the unit square and two meshes with hanging nodes to the folder `meshes` of the build directory:
```bash
PYTHONPATH=$GMSH_DIR/lib python3 ../scripts/generate_gmsh_polytopal_meshes.py meshes
``` -->

<!-- 
To use such meshes in your own code, see `include/gmsh_polytopal_io.h`:
```cpp
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/grid/grid_tools_cache.h>

#include <agglomeration_handler.h>
#include <gmsh_polytopal_io.h>

using namespace dealii;

Triangulation<2> tria;
const auto       polytopes = GmshPolytopalIO::read_msh("mesh.msh", tria);

const MappingFE<2>      mapping(FE_SimplexP<2>(1));
GridTools::Cache<2>     cached_tria(tria, mapping);
AgglomerationHandler<2> ah(cached_tria);
GmshPolytopalIO::define_agglomerates(polytopes, ah);
```
- If your code does not use the CMake targets of **polyDEAL**, define the macro `POLYDEAL_WITH_GMSH`.
- The tags of the physical curves become boundary ids. If you define physical curves, define a physical surface as well: as soon as there is a physical group, Gmsh only saves the elements in such groups.
- An exception tells which element or node is wrong if the polygons do not fit together, for example because of a missing hanging node.
- Gmsh cannot partition meshes with polygons. For parallel computations, read the file on each process and create a `parallel::fullydistributed::Triangulation` from the result, in such a way that each polygon belongs to a single process.
- The SDK as a whole is licensed under the AGPL, version 3 or later. Keep this in mind if you distribute programs that are linked with it. -->


## Documentation
A Doxygen generated documentation is built and deployed at each merge to the main branch. You can find the latest documentation here: [https://fdrmrc.github.io/Polydeal/](https://fdrmrc.github.io/Polydeal/).

## Authors and Contact

This project is developed and maintained by:
- [Marco Feder](https://fdrmrc.github.io/) ([@fdrmrc](https://github.com/fdrmrc)), SISSA, IT

under the supervision of 
- [Prof. Andrea Cangiani](https://people.sissa.it/~acangian/) ([@andreacangiani](https://github.com/andreacangiani)), SISSA, IT
- [ Prof. Luca Heltai](https://luca-heltai.github.io/) ([@luca-heltai](https://github.com/luca-heltai)), SISSA, IT. (Now at University of Pisa, IT)



## Citations
Part of the algorithms have been described in the following publication: [*R3MG: R-tree based agglomeration of polytopal grids with applications to multilevel methods.*](https://www.sciencedirect.com/science/article/abs/pii/S0021999125000567)
```
@article{FEDER2025113773,
title = {R3MG: R-tree based agglomeration of polytopal grids with applications to multilevel methods},
journal = {Journal of Computational Physics},
volume = {526},
pages = {113773},
year = {2025},
issn = {0021-9991},
doi = {https://doi.org/10.1016/j.jcp.2025.113773},
author = {Marco Feder and Andrea Cangiani and Luca Heltai},
keywords = {Polytopal grids, Agglomeration, Discontinuous Galerkin, Multilevel methods, Spatial data structures}
}
```

If you use the multilevel method implemented in this library, please cite the paper: [An agglomeration-based multigrid solver for the discontinuous Galerkin discretization of cardiac electrophysiology](https://doi.org/10.1016/j.cma.2026.119298):

```
@article{FEDER2026119298,
title = {An agglomeration-based multigrid solver for the discontinuous Galerkin discretization of cardiac electrophysiology},
journal = {Computer Methods in Applied Mechanics and Engineering},
volume = {462},
pages = {119298},
year = {2026},
issn = {0045-7825},
doi = {https://doi.org/10.1016/j.cma.2026.119298},
author = {Marco Feder and Pasquale Claudio Africa},
keywords = {Agglomeration, Preconditioning, Iterative solvers, Multilevel methods, Discontinuous Galerkin methods, Monodomain model, Cardiac electrophysiology}
}
```


## Contributing

Contributors are welcome to start a [discussion](https://github.com/fdrmrc/Polydeal/discussions) to ask questions, exchange ideas, or seek guidance. For substantial contributions, we recommend reaching out early—either via a discussion or by contacting mfeder@sissa.it.
