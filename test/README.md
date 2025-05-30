# Laplace solver - Scalability test

## Table of contents
- [Test setup](#test-setup)
- [Results analysis](#results-analysis)


## Test setup
In order to perfom the scalability test, the following scripts have been created:

- [run.sh](run.sh): a bash script, which will launch the scalability test by taking [sinusoidal.pot](sinusoidal.pot) setup as reference. Summarizing, the test has the following specifications:

  | | |
  | :-: | :-: |
  | Left side of the square domain | $0.0$ |
  | Right side of the square domain | $1.0$ |
  | Number of points for each side of the square domain | $n=2^k$ with $k=\{4, 5, 6, 7, 8\}$ |
  | Maximum iterations of Jacobi solver | $10^5$ |
  | Tolerance | $0.0$ |
  | Exact solution | $u_{\text{ex}} = \sin(2 \pi x) \sin(2 \pi y)$ |
  | Boundary conditions | $g= 0.0$ |
  | Forcing term | $f = 8 \pi^2 \sin(2 \pi x) \sin(2 \pi y)$ |
  | Number of tests | $2500 / n$ |

  **NOTE:** The tolerance is set to $0.0$ on purpose, in order to let each solver perform $10^5$ Jacobi iterations and to fairly compare timings. The number of tests needed to get consistent timings is set to $2500 / n$ (it clearly decreases with the number of points, since each test will require a longer time as the mesh is refined).

  **NOTE:** Each test is launched with $\{1, 2, 4\}$ cores and $\{1, 2\}$ threads per core. The test with 1 core only is always perfomed using the sequential Laplace solver.

- [plot.py](plot.py): then, scalability test results can be plotted by invoking: `python3 ./plot.py`, which requires `numpy` and `matplotlib`. Python virtual environment setup has been already extensively explained in [README.md](../README.md). These plots are used to discuss relevant results in the [section below](#results-analysis).

All the results are stored in [test/data/](data/) folder. Some results have been uploaded in order to be reported below. However, `solution.csv` and `solution.vtk` from each simulation are not uploaded, but they can be easily recovered by running a new scalability test (i.e. launching [run.sh](run.sh) or invoking `make test` from the root of the repository).

The results below are obtained with an AMD Ryzen 5 4500H CPU (3GHz, 6 cores, 12 threads, as reported in [hw.info](hw.info)).


## Results analysis
### Grid convergence
![](data/grid_conv.png)

As expected, Jacobi iterations converge with a 2nd order in space. The error w.r.t. the exact solution is evaluated as:
$$
\begin{equation*}
e = \sqrt{h^2 \cdot \sum_i \sum_j (U_{i,j} - u_\text{ex}(x_i, y_j))^2}
\end{equation*}
$$
where $U_{i,j}$ is the numerical solution at point $\{i,j\}$ and $u_\text{ex}(x_i, y_j)$ is the analytical solution.

### Parallel speed-up & parallel efficiency
| | |
| :-: | :-: |
| ![](data/speedup.png) | ![](data/efficiency.png) |

#### Parallel speed-up

The **parallel speed-up** is defined as the ratio between sequential and parallel timings: $t_\text{seq} / t_\text{par}$. Its theoretical value is equal to the total number of threads used in the parallel execution.

We can clearly notice that, for $n=\{16, 32\}$, the overhead introduced by the parallelization exceeds its benefits. Thus, the parallelization starts to be convient for $n \ge 64$.

In particular, for $n=64$, 1.5x speed-up is reached for 2 cores x 2 threads, then, for higher numbers of cores, the overhead exceeds again.

For $n=128$, the maximum speed-up is equal to $\sim$ 2.5x with 4 cores x 2 threads.

Finally, a more ideal speed-up can be observed with $n=256$, 2 cores x 1 thread, which is very close to its ideal value (2x); on the other hand, when increasing the number of cores to 4 x 2 threads, the speed-up reaches the maximum value of $\sim$ 4.25x.

#### Parallel efficiency

Another useful parameter to assess the quality of the parallelization is the **parallel efficiency**, defined as the speed-up divided by the total number of threads - its maximum value is equal to 1.00.

We can notice that the parallel efficiency for 2 cores x 1 thread grows as the mesh is refined, approaching its theoretical value for $n=256$.

In general, for $n=\{16, 32, 64\}$, the overhead introduced by the parallelization keeps the efficiency under 0.70.

On the other hand, for $n=256$, we can notice that the efficiency is always lower in 2-thread tests (when compared with their 1-thread counterparts), i.e., when enabling multithreading through OpenMP, the efficiency sensibly decreases. As mentioned before, the best effieciency is obtained for the case $n=256$, 2 cores x 1 thread.

**WARNING:** The efficiency is computed by dividing the speed-up by the **total number of theads**, e.g. the speed-up obtained with 4 cores x 2 threads is divided by $4 \cdot 2 = 8$ total threads.

### Solution
![](data/solution.png)

Finally, the solution has been plotted for the case with $n=128$ and 4 cores x 2 threads using `matplotlib`. Note that, since also `.vtk` files are generated, the same result can be achieved with **ParaView**.
