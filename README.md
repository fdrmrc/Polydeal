# polyDEAL (Polytopal Discontinuous Galerkin in deal.II)

[![GitHub CI](https://github.com/fdrmrc/Polydeal/actions/workflows/tests.yml/badge.svg)](https://github.com/fdrmrc/Polydeal/actions/workflows/tests.yml)
[![Indent](https://github.com/fdrmrc/Polydeal/actions/workflows/indentation.yml/badge.svg)](https://github.com/fdrmrc/Polydeal/actions/workflows/indentation.yml)
[![Doxygen](https://github.com/fdrmrc/Polydeal/actions/workflows/doxygen.yml/badge.svg)](https://github.com/fdrmrc/Polydeal/actions/workflows/doxygen.yml)
<img align="right" width="150" height="150" src="doc/logo.svg">
[![DOI](https://zenodo.org/badge/550271242.svg)](https://zenodo.org/doi/10.5281/zenodo.11065519)



***PolyDEAL*** is an open source library which aims to provide building blocks for the developement of Polytopal Discontinuous Galerkin methods, using the Finite Element library [**deal.II**](https://dealii.org) in 2D and 3D. It is written in C++ using the C++17 standard. The parallel implementation builds on top of the Message Passing Interface (MPI) communication model.



## Getting started and prerequisites

We require:
- **cmake** > 2.8
- One of the following compilers:
    -  **gcc** version  >= 9.4.0
    -  **clang** version >= 15
    -  **icc** (Intel compiler) 2021.2
- **openMPI** version  >= 4.0.3
- **deal.II** version >= 9.7

The library polyDEAL employs **deal.II** as main third-party library. As **deal.II** itself depends on other external libraries for many functionalities, we strongly suggest to download and install deal.II following the instructions available at https://www.dealii.org/download.html and https://www.dealii.org/developer/readme.html. The minimal set of other external libraries that we require are:
- **METIS**,
- **p4est**,
- **Trilinos**.

All of them should be compiled against  MPI during the installation phase of deal.II.  While *METIS* is generally used to partition a triangulation among several processors, in the context of polytopal methods it is heavily employed as an agglomeration strategy to build polytopic elements out of fine grids composed by standard shapes. *Trilinos* (in particular its multilevel solvers and distributed matrices) is employed as main parallel linear algebra library. We also support novel agglomeration strategies based on the R-tree spatial data structure.

Optionally, **Gmsh** version >= 5 is used to read polygonal meshes, see [Polygonal meshes from Gmsh 5](#polygonal-meshes-from-gmsh-5).



We currently support the following features:
* Unified interface for 2D and 3D problems.
* Distributed-memory implementation through MPI.
* Parallel agglomerated multigrid support.
* Discontinuous Galerkin spaces of order $p$.
* Different agglomeration strategies.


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
url = {https://www.sciencedirect.com/science/article/pii/S0021999125000567},
author = {Marco Feder and Andrea Cangiani and Luca Heltai},
keywords = {Polytopal grids, Agglomeration, Discontinuous Galerkin, Multilevel methods, Spatial data structures}
}
```

## Building polyDEAL 
Assuming deal.II is installed on your machine and meets the requirements above, all is required to do is:

```bash
git clone git@github.com:fdrmrc/Polydeal.git
cd Polydeal/
mkdir build
cd build/
cmake -DDEAL_II_DIR=/path/to/deal.II ..
make -j<N>
```
being ```N``` is the number of jobs you want to use to compile.

To run the regression tests against a particular deal.II installation:

```bash
cd build
ctest --output-on-failure
```

The regression tests require `numdiff` on `PATH`, or its installation prefix passed to CMake
as `-DNUMDIFF_DIR=/path/to/numdiff`.

## Examples
Example applications are shown in the ```examples/``` directory. To build and run one of the examples, say ```diffusion_reaction.cc```, it is sufficient the following:
```bash
// assume you have a build generated as above
cd build/examples
make
mpirun -np<N> ./diffusion_reaction
```
where ```N``` is the number of processors you want to use.


## About grids and post-processing
Polygonal or polyhedral grids can be generated through agglomeration. To give an example in 2D, here's a polygonal grid associated to the unit ball on which you can define a Discontinous Galerkin space. The 3D case is completely analogous.

<p align="center">
  <a href="meshes/polygonmetis_80.png"><img src="meshes/polygonmetis_80_preview.png" width="48%" alt="METIS polygonal grid"></a>
  <a href="meshes/polygon_voronoi_143.pdf"><img src="meshes/polygon_voronoi_143.png" width="48%" alt="Voronoi polygonal grid"></a>
</p>

The (discontinuous) Finite Element space is defined on the bounding box of each agglomerate (or polytope). In order to visualize the solution, carry out convergence tests, and other post-processing issues, the solution computed on the polytopal grid is interpolated onto the underlying fine mesh composed of standard shapes such as quadrilaterals, hexahedra, or simplices.







## Polygonal meshes from Gmsh 5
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
cmake -DDEAL_II_DIR=/path/to/deal.II -DCMAKE_BUILD_TYPE=Release -DPOLYDEAL_WITH_GMSH=ON -DGMSH_DIR=$GMSH_DIR ..
make -j<N>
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




## Contributing

Contributors are welcome to start a [discussion](https://github.com/fdrmrc/Polydeal/discussions) to ask questions, exchange ideas, or seek guidance. For substantial contributions, we recommend reaching out early—either via a discussion or by contacting mfeder@sissa.it.
