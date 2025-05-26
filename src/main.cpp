#include <cmath>
#include <iostream>
#include <numbers>

#include <mpi.h>

#include "laplace_solver.hpp"

int
main(int argc, char **argv)
{
  using T             = double;
  using LaplaceSolver = laplace::LaplaceSolver<T>;
  using point_type    = laplace::LaplaceSolver<T>::point_type;
  using function_type = laplace::LaplaceSolver<T>::function_type;

  constexpr T pi = std::numbers::pi_v<T>;

  // initialize MPI and define the communicator
  MPI_Init(&argc, &argv);
  MPI_Comm mpi_comm = MPI_COMM_WORLD;

  int mpi_rank;
  MPI_Comm_rank(mpi_comm, &mpi_rank);

  // initialize data
  const T      left  = 0.0;
  const T      right = 1.0;
  const size_t n     = 11;
  const T      g     = 0; // boundary values

  const size_t max_iter = 1000;
  const T      tol      = 1e-16;

  // exact solution, boundary conditions and forcing term, as lambda functions
  function_type u_ex = [](const point_type &p) {
    return sin(2 * pi * p[0]) * sin(2 * pi * p[1]);
  };

  function_type f_ex = [](const point_type &p) {
    return 8 * pi * pi * sin(2 * pi * p[0]) * sin(2 * pi * p[1]);
  };

  LaplaceSolver ls(left, right, n, g, f_ex, max_iter, tol, mpi_comm);
  ls.solve();

  if (mpi_rank == 0)
    {
      const T l2_error = ls.compute_l2_error(u_ex);
      std::cout << "\nL2 error norm w.r.t. exact solution: " << l2_error
                << "\n\n";
    }

  // save results
  ls.write_csv("solution.csv");
  ls.write_vtk("solution.vtk");

  // finalize MPI
  MPI_Finalize();

  return 0;
}
