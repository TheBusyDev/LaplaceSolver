# Matrix-free implementation for Laplace solver

This is one of my university projects! 🤓 \
I was asked to create a **matrix-free implementation for Laplace equation solver**, written in `C++` and supporting parallelization through `MPI` + `OpenMP`! 😯 \
Unfortunately, this project relies on many external libraries (such as `muParser` to parse mathematical expressions and `GetPot` to parse parameters from files)... So you should be able to download and install the `mk` modules (the official `C++` libraries of Polimi's [MOX department](https://mox.polimi.it/)) to compile this code. 🫤 \
The solution for the Laplace equation is also exported in `.vtk` format, so that you can open it e.g. with `ParaView` and analyze the results! 🌈 \
The full assignment for this university project is available [here](Challenge24-25-3.pdf).

> ⚠️ **NOTE:** Carefully read the [LICENSE](LICENSE) before modifying or redistributing any part of this code!


## Table of contents
- [How to compile](#how-to-compile)
- [How to use](#how-to-use)
- [Code base](#code-base)


## How to compile
### Dependencies & environment setup
**WARNING:** The entire code base has been tested and compiled using `mk` modules. Please, make sure you have `mk` modules enabled before proceeding:
```
source /u/sw/etc/bash.bashrc
module load gcc-glibc
```

Since `GetPot` and `muParser` external libraries have been used, it is mandatory to specify the `PACS_ROOT` location directly by calling:
```
export PACS_ROOT=/path/to/pacs-examples/Examples
```
Please, customize the path based on the current location of `pacs-examples` repository on your machine. If this environment variable is not declared, the [Makefile](Makefile) will assume that `PACS_ROOT` is located at `/home/pacs/pacs-examples/Examples`.

Moreover, to correctly enable the hybrid MPI+OpenMP parallelization, the user is required to specify the number of threads per physical core of their machine, by setting the following environment variable:
```
export OMP_NUM_THREADS=2
```

In addition, `vtk` module is required, which can be loaded through:
```
module load vtk
```

Finally, to reproduce the plots, a python environment is required. The procedure below has been tested successfully for the python version inside `mk` modules (i.e. it requires `Python 3.9.6`, compatibility with other python versions may not be guaranteed!!!). The virtual environment can be set up by executing at the top level of the repository:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
The last command will install `matplotlib==3.8.0` and `numpy==1.21.0`. If you encounter any issue, please refer to the [troubleshooting section](#troubleshooting) below. \
**NOTE:** This step is required only to reproduce the images reported in [test/data/](test/data/).


### Troubleshooting
If you encounter any compatibility issue across python versions, you may opt to install the pip packages without specifying any target version:
```
deactivate   # disable old venv
rm -rf .venv # ensure old venv is discarded
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_weak.txt
```
However, this is not suggested, since it does not specify any target version of `matplotlib` and `numpy`, so exact reproducibility may not be guaranteed.

Furthermore, based on the compiler you used to compile `libmuparser.so` shared library, you can get the following compilation error when calling `make all`:
```
/home/pacs/pacs-examples/Examples/lib/libmuparser.so: undefined reference to `std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >::_M_replace_cold(char*, unsigned long, char const*, unsigned long, unsigned long)@GLIBCXX_3.4.31'
```
This error occurs because the GCC version used to compile `libmuparser.so` is different from the one of `mk` modules. However `mk` modules are required to provide `vtk` toolkit. In order to overcome this issue, it is sufficient to:
- make sure you loaded `mk` modules correctly:
  ```
  gcc --version # it should be "gcc (mk-2022.0) 11.2.0"
  ```
- set `PACS_ROOT` environment variable correctly and recompile `muParser` library with GCC v11.2.0:
  ```
  cd $PACS_ROOT/../Extras/muparser
  ./install_PACS.sh
  cd -
  ```
  or, equivalently, for the root of this repository:
  ```
  make muparser
  ```
- try to compile again:
  ```
  make distclean
  make all
  ````


### Makefile
The code can be compiled through the usual [Makefile](Makefile), which generates the executable:
```
./main
```

The [Makefile](Makefile) supports the following phony targets:
- `make` / `make all` / `make optimized`: produces an optimized version of the program, which will optionally load the parameters from a `GetPot` file and solve the Laplace problem. `-march=native -O3` flags are used, and `NDEBUG` macro is declared, in order to get the maximum performance from Laplace solver;
- `make debug`: produces a debug build, with `-O0 -g --coverage` flags, which will also print the convergence status at each iteration (inefficient, but useful when debugging); 
- `make run` / `make run_seq`: start the executable in sequential mode (equivalent to: `./main`);
- `make run_par`: start the executable in parallel mode, with 2 cores and 2 threads (equivalent to: `OMP_NUM_THREADS=2 mpirun -n 2 ./main`);
- `make test`: launch a new test by calling the bash script [test/run.sh](test/run.sh);
- `make plot`: once the scalability test is complete, it generates the plots in [test/data/](test/data/) (equivalent to: `python3 ./test/plot.py`);
- `make clean`: cleans up `.o` files;
- `make distclean`: removes the executable and the `.csv`/`.vtk` files;
- `make doc`: creates `html` documentation at [doc/html/index.html](doc/html/index.html) using `doxygen`;
- `make muparser`: recompiles `muParser` from `PACS_ROOT` directory, useful for troubleshooting as explained [above](#troubleshooting).


## How to use
The program can be launched sequentially with default parameters by calling:
```
./main # or, equivalently: make run
```
If the user does not specify the `GetPot` file, the following default parameters will be kept:
| | |
| :-: | :-: |
| Left side of the square domain | $0.0$ |
| Right side of the square domain | $1.0$ |
| Number of points for each side of the square domain | $n=11$ (i.e. $h=0.1$) |
| Maximum iterations of Jacobi solver | $1000$ |
| Tolerance | $2.22045\cdot10^{-13}$ (for `double`) |
| Exact solution | $u_{\text{ex}} = \sin(2 \pi x) \sin(2 \pi y)$ |
| Boundary conditions | $g= 0.0$ |
| Forcing term | $f = 8 \pi^2 \sin(2 \pi x) \sin(2 \pi y)$ |
| Number of tests | $10$ |

The user can also decide to set up custom parameters by passing a `GetPot` to the executable:
```
./main -f /path/to/file.pot # or, equivalently: ./main --file /path/to/file.pot
```
A collection of `GetPot` file examples can be found at:
- [test/sinusoidal.pot](test/sinusoidal.pot): the default test, on a square domain $(0, 1)^2$, with exact solution $u_{\text{ex}} = \sin(2 \pi x) \sin(2 \pi y)$ and 11 points for each side of the square domain;
- [test/polynomial.pot](test/polynomial.pot): a test on a polynomial function, defined on a square domain $(-1, 1)^2$, with exact solution $u_{\text{ex}} = (x^2 - 1) (y^2 - 1)$ and 16 points for each side of the square domain;
- [test/exponential.pot](test/exponential.pot): a test on an exponential function, defined on a square domain $(-1, 1)^2$, with exact solution $u_{\text{ex}} = \exp(x + y)$ and 16 points for each side of the square domain.

The program can be clearly launched in parallel by invoking:
```
OMP_NUM_THREADS=<n_threads> mpirun -n <n_procs> ./main -f /path/to/file.pot
```
`OMP_NUM_THREADS=<n_threads>` can be omitted if it has been already exported as environment variable (as explained in the [previous section](#dependencies--environment-setup)):
```
mpirun -n <n_procs> ./main -f /path/to/file.pot
```


## Code base
The code structure is reported below.

### [src/main.cpp](src/main.cpp)
This source file contains just the main program, which initializes the MPI communicator, parses user-defined parameters through `GetPot` files and solve Laplace problem multiple times (in order to obtain consistent timings - the number of tests can be specificed manually through the `GetPot` file). Finally, the solution is saved in both `solution.csv` and `solution.vtk` files and performance information is printed out onto `performance.csv` (which is useful to analyze the scalability test, see [test/README.md](test/README.md) for further details).

### [include](include)
This folder contains all the header files, used to define the `LaplaceAbstract` class and its derived classes. This code can be indeed imported as a **header-only library**. The header files containing the core functionalities are listed below (note that functions/classes names are always relative to `laplace` namespace):

- [laplace_abstract.hpp](include/laplace_abstract.hpp): this header file contains the definition of `LaplaceParams` struct and `LaplaceAbstract` templated class. The former is just **a collection of parameters** to be passed to `LaplaceAbstract` constructor, while the latter is **an abstract class** used to set up and solve Laplace problem with Jacobi method. It is important to notice that `LaplaceAbstract` declares `solve` and `clone` methods as **purely virtual** (following a **polymorphism** pattern). Clearly, each solver will override `solve` to implement its own version of Jacobi method and `clone` to clone its unique pointer. \
  Moreover, the for-loops needed to initialize the global matrices are further parallelized using `#pragma omp parallel for` directive. As mentioned before, this class is also capable of computing the L2 error norm w.r.t. the exact solution and to save the solution in both `.csv` and `.vtk` formats.

- [laplace_factory.hpp](include/laplace_factory.hpp): contains the definition of the templated function `make_laplace`, which is used as a **factory of Laplace solvers**. \
  **NOTE:** If the `mpi_size` is equal to 1, this factory will always return a unique pointer to the **sequential solver**, which also enforces the number of OpenMP threads to be equal to 1, as prescribed by the `LaplaceSeq` class. On the other hand, when `mpi_size` is greater than 1, a unique pointer to `LaplacePar` class is returned, which implements a **hybrid MPI+OpenMP parallelization** (see below for further information).

- [laplace_par.hpp](include/laplace_par.hpp): `LaplacePar` class inherits from `LaplaceAbstract` and fully implements the `solve` and `clone` methods. The `solve` method is designed to work with **multiple MPI ranks** and to further parallelize on local threads with **OpenMP**. Since the global matrices have been already defined by `LaplaceAbstract` class, this method will scatter the matrices into their local counterparts, perform Jacobi iterations and then gather the local matrices from all ranks, following an `MPI_Scatterv`-`MPI_Gatherv` approach. During Jacobi iterations, each rank will compute its own L2 error norm and compare with the given tolerance - the method is supposed to converge when all the ranks satisfy their own convergence criterion.

- [laplace_seq.hpp](include/laplace_seq.hpp): `LaplaceSeq` class implements the **sequential execution** of the Laplace solver. \
  **WARNING:** When calling `solve` method, OpenMP threads are enforced to be 1 by invoking `omp_set_num_threads(1)`. This ensures that the execution is really sequential.

- [matrix_base.hpp](include/matrix_base.hpp): `MPI::MatrixBase` is a templated class which stores information in each point of the square domain in the form of a **row-major matrix**. It is indeed a wrapper to a plain `std::vector`. Among other methods, it implements :
  - the call operator (`operator()`) to access entries at i-th row and j-th column;
  - a `swap` method, which effienciently swaps the underlying vector with the one of another matrix; this method is used to update the old solution efficiently inside aforementioned Laplace solvers;
  - `frob_error` method, which computes the "Frobenius error norm" w.r.t. another matrix (i.e. the Frobenius norm of the difference of 2 matrices: $\sqrt{\sum_i \sum_j |A_{i,j} - B_{i,j}|^2}$); this value is useful to compute the L2 error norm in Laplace solvers;

- [matrix_global.hpp](include/matrix_global.hpp): `MPI::MatrixGlobal` class inherits from `MPI::MatrixBase` and represents **global matrices**, i.e. dense matrices which are supposed to be stored in the master rank only. This class implements `gather` and `scatter` methods, used to scatter/gather information from `MPI::MatrixLocal` objects. Furthermore, this class ensures that workload is **balanced** among all MPI ranks.

- [matrix_local.hpp](include/matrix_local.hpp): `MPI::MatrixLocal` inherits from `MPI::MatrixBase` class and represents **local matrices**. It also implements a method to exchange ghost entries with adjacent ranks.

- [type_traits.hpp](include/type_traits.hpp): `laplace::type_traits` namespace just collects some **type traits**, useful to make the aforementioned templated classes accept both `float` and `double` types, as well as to check input functions signature.

- [utils.hpp](include/utils.hpp): `laplace::utils` namespace presents a collection of **utilities**, to take timings, to define `mu::Parser` expressions as function objects, to parse `GetPot` files and to write out performance info onto a `.csv` file.


### [test](test)
This folder contains some `.pot` file examples (as mentioned in [usage section](#how-to-use)) and a bash script ([test/run.sh](test/run.sh)) to perform a **scalability test**. For further info and a detailed analysis on results, refer to [test/README.md](test/README.md).
