#include <iostream>
#include <memory>
#include <string>

#include <mpi.h>

#include "laplace_abstract.hpp"
#include "laplace_factory.hpp"
#include "utils.hpp"

int
main(int argc, char **argv)
{
  using namespace laplace;
  using T = double;

  // initialize MPI and define the communicator
  MPI_Init(&argc, &argv);
  MPI_Comm mpi_comm = MPI_COMM_WORLD;

  int mpi_rank;
  MPI_Comm_rank(mpi_comm, &mpi_rank);

  // parse user-defined parameters
  LaplaceParams<T> params;
  utils::parse_params(argc, argv, params, mpi_comm);

  // solve laplace problem - perform the test multiple times to obtain
  // consistent timings
  std::unique_ptr<LaplaceAbstract<T>> laplace =
    laplace::make_laplace(params, mpi_comm);

  const unsigned n_tests      = 10;
  double         elapsed_time = 0;
  std::cout.setstate(std::ios::badbit); // suppress output

  for (unsigned i = 0; i < n_tests; ++i)
    {
      auto clone = laplace->clone();
      elapsed_time += utils::chrono([&clone]() { clone->solve(); });
    }

  std::cout.clear(); // restore output state
  elapsed_time /= n_tests;

  laplace->solve();
  const T l2_error = laplace->l2_error(params.u_fun);

  if (mpi_rank == 0)
    {
      std::cout << "\nElapsed time: " << elapsed_time << " microsec"
                << "\nL2 error norm w.r.t. exact solution: " << l2_error
                << "\n\n";
    }

  // save results
  laplace->write_csv("solution.csv");
  laplace->write_vtk("solution.vtk");

  // save performance data
  utils::write_performance(
    "performance.csv", params.n, elapsed_time, l2_error, mpi_comm);

  // finalize MPI
  MPI_Finalize();

  return 0;
}
