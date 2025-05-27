#include <iostream>
#include <string>

#include <mpi.h>

#include "laplace_solver.hpp"
#include "utils.hpp"

int
main(int argc, char **argv)
{
  using namespace laplace;
  using T = double;

  // initialize MPI and define the communicator
  MPI_Init(&argc, &argv);
  const MPI_Comm mpi_comm = MPI_COMM_WORLD;

  int mpi_rank;
  MPI_Comm_rank(mpi_comm, &mpi_rank);

  // parse parameters
  T      left, right; // square domain extrema
  size_t n;           // number of points
  size_t max_iter;    // maximum iterations
  T      tol;         // tolerance
  // exact solution, boundary conditions and forcing term, as a string
  std::string u_expr, g_expr, f_expr;

  utils::parse_params(argc,
                      argv,
                      left,
                      right,
                      n,
                      max_iter,
                      tol,
                      u_expr,
                      g_expr,
                      f_expr,
                      mpi_comm);

  // initialize muParser functions
  utils::MuParserFun u_fun(u_expr);
  utils::MuParserFun g_fun(g_expr);
  utils::MuParserFun f_fun(f_expr);

  // solve laplace problem and take timings
  LaplaceSolver<T> ls(left, right, n, max_iter, tol, g_fun, f_fun, mpi_comm);

  const double elapsed_time = utils::chrono([&ls]() { ls.solve(); });
  const T      l2_error     = ls.compute_l2_error(u_fun);

  if (mpi_rank == 0)
    {
      std::cout << "\nElapsed time: " << elapsed_time << " microsec"
                << "\nL2 error norm w.r.t. exact solution: " << l2_error << "\n"
                << std::endl;
    }

  // save results
  ls.write_csv("solution.csv");
  ls.write_vtk("solution.vtk");

  // save performance data
  utils::write_performance(
    "performance.csv", n, elapsed_time, l2_error, mpi_comm);

  // finalize MPI
  MPI_Finalize();

  return 0;
}
