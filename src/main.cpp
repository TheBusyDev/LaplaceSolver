#include <iostream>
#include <memory>
#include <string>

#include <mpi.h>

#include "laplace_abstract.hpp"
#include "laplace_factory.hpp"
#include "type_traits.hpp"
#include "utils.hpp"

int
main(int argc, char **argv)
{
  using T = double;
  using namespace laplace;
  using point_function_t = laplace::type_traits::point_function_t<T>;
  using point_type       = laplace::type_traits::point_type<T>;
  constexpr T pi         = laplace::type_traits::pi<T>;

  // initialize MPI
  MPI_Init(&argc, &argv);
  MPI_Comm mpi_comm = MPI_COMM_WORLD;

  int mpi_rank;
  MPI_Comm_rank(mpi_comm, &mpi_rank);

  // parse user-defined parameters
  LaplaceParams<T> params;

  // exact solution.
  point_function_t u_ex = [](const point_type &p) {
    return std::sin(2 * pi * p[0]) * std::sin(2 * pi * p[1]);
  };

  // number of tests to be performed
  unsigned n_tests = 10;

  utils::parse_params(argc, argv, params, u_ex, n_tests, mpi_comm);

  // create laplace object from factory
  std::unique_ptr<LaplaceAbstract<T>> laplace =
    laplace::make_laplace(params, mpi_comm);

  // solve laplace problem multiple times to obtain consistent timings
  if (mpi_rank == 0)
    std::cout << "Starting " << n_tests << " tests on Laplace solver...\n";

  double elapsed_time = 0;
  std::cout.setstate(std::ios::badbit); // suppress output

  for (unsigned i = 0; i < n_tests - 1; ++i)
    {
      auto clone = laplace->clone();
      elapsed_time += utils::chrono([&clone]() { clone->solve(); });
    }

  std::cout.clear(); // restore output state

  // solve laplace problem one more time and compute L2 error norm
  elapsed_time += utils::chrono([&laplace]() { laplace->solve(); });

  elapsed_time /= n_tests;
  const T l2_error = laplace->l2_error(u_ex);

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
