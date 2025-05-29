[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/bOfolMCC)

<!-- TODO:
export OMP_NUM_THREADS=2 to select the correct amount of threads per core.
explain how to set up python virtual env

create plot.py
create docs with doxygen

explain how tests are performed
tolerance is disabled if <= 0 -->

# Challenge 3 - Laplace solver


## Table of contents
- [How to compile](#how-to-compile)
- [Code base](#code-base)
- [Results analysis](#results-analysis)


## How to compile
### Dependencies & environment setup
**WARNING:** The entire code base has been tested and compiled using `mk` modules. Please, make sure you have `mk` modules enabled before proceeding!

Since `GetPot` and `muParser` external libraries have been used, it is mandatory to specify the `PACS_ROOT` location directly by calling:
```
export PACS_ROOT=/path/to/pacs-examples/Examples
```
Please, customize based on the current location of `pacs-examples` repository on your machine. If this environment variable is not declared, the [Makefile](Makefile) will assume that `PACS_ROOT` is located at `/home/pacs/pacs-examples/Examples`.

Moreover, to correctly enable the hybrid MPI+OpenMP parallelization, the user is required to specify the number of threads per physical core of their machine, by setting the following environment variable:
```
export OMP_NUM_THREADS=2
```

In addition, `vtk` module is required, which can be loaded through:
```
module load vtk
```

Finally, to reproduce the plots, a python environment is required. The procedure below has been tested successfully for the python version inside `mk` modules (i.e. it requires `Python 3.9.6`, or later). The virtual environment can be set up by executing at the top level of the repository:
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
The last command will install `matplotlib==3.8.0` and `numpy==1.21.0`. \
**NOTE:** This step is required only to reproduce the images reported in [test/data/](test/data/).



### Makefile
The code can be compiled through the usual [Makefile](Makefile), which generates the executable:
```
./main
```


The [Makefile](Makefile) supports the following phony targets:
- `make` / `make all` / `make optimized`: produces an optimized version of the program, which will optionally load the parameters from a `GetPot` file and solve the Laplace problem. `-march=native -O3` flags are used, and `NDEBUG` macro is declared, in order to ensure Laplace solver performance;
- `make debug`: produces a debug build, with `-O0 -g --coverage` flags, which will also print the convergence status at each iteration (inefficient, but useful when debugging); 
- `make run` / `make run_seq`: start the executable in sequential mode (equivalent to: `./main`);
- `make run_par`: start the executable in parallel mode, with 2 cores and 2 threads (equivalent to: `OMP_NUM_THREADS=2 mpirun -n 2 ./main`);
- `make test`: launch a new test by calling the bash script [test/run.sh](test/run.sh);
- `make plot`: once the scalability test is complete, it generates the plots in [test/data/](test/data/) (equivalent to: `python3 ./test/plot.py`);
- `make clean`: cleans up `.o` files;
- `make distclean`: removes the executable and the `.csv`/`.vtk` files;
- `make doc`: create `html` documentation at [doc/html/index.html](doc/html/index.html) using `doxygen`.


## Usage
The program can be launched sequentially with default parameters by calling:
```
./main # or, equivalently: make run
```
The user can also decide to set up custom parameters by passing a `GetPot` to the executable:
```
./main -f /path/to/file.pot # or, equivalently: ./main --file /path/to/file.pot
```
A collection of `GetPot` file example can be found at 
- [test/sinusoidal.pot](test/sinusoidal.pot): the default test, on a square domain $(0, 1)^2$, with exact solution $u_{\text{ex}} = \sin(2 \pi x) \sin(2 \pi y)$ and 11 points for each side of the square domain;
- [test/polynomial.pot](test/polynomial.pot): a test on a polynomial function, defined on a square domain $(-1, 1)^2$, with exact solution $u_{\text{ex}} = (x^2 - 1) (y^2 - 1)$ and 16 points for each side of the square domain;
- [test/exponential.pot](test/exponential.pot): a test on an exponential function, defined on a square domain $(-1, 1)^2$, with exact solution $u_{\text{ex}} = \exp(x + y)$ and 16 points for each side of the square domain.

The program can be clearly launched in parallel by invoking:
```
OMP_NUM_THREADS=<n_threads> mpirun -n <n_procs> ./main -f /path/to/file.pot
```
`OMP_NUM_THREADS=<n_threads>` can be omitted if has been already specified as explained in the previous [section](#dependencies--environment-setup):
```
mpirun -n <n_procs> ./main -f /path/to/file.pot
```
