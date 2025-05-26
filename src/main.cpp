#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <string>

#include <external/GetPot>

#include <mpi.h>

#include "laplace_solver.hpp"
#include "utils.hpp"

int
main(int argc, char **argv)
{
  using namespace laplace;
  using T             = double;
  using point_type    = LaplaceSolver<T>::point_type;
  using function_type = LaplaceSolver<T>::function_type;

  constexpr T pi = std::numbers::pi_v<T>;

  // initialize MPI and define the communicator
  MPI_Init(&argc, &argv);
  const MPI_Comm mpi_comm = MPI_COMM_WORLD;

  int mpi_size, mpi_rank;
  MPI_Comm_size(mpi_comm, &mpi_size);
  MPI_Comm_rank(mpi_comm, &mpi_rank);

  // initialize data
  T      left  = 0.0; // left side of square domain
  T      right = 1.0; // right side of square domain
  size_t n     = 11;  // number of points for each side of the domain
  T      g     = 0;   // boundary values

  size_t max_iter = 1000;  // maximum jacobi iterations
  T      tol      = 1e-16; // tolerance

  // exact solution, boundary conditions and forcing term, as lambda functions
  function_type u_ex = [](const point_type &p) {
    return sin(2 * pi * p[0]) * sin(2 * pi * p[1]);
  };

  function_type f_ex = [](const point_type &p) {
    return 8 * pi * pi * sin(2 * pi * p[0]) * sin(2 * pi * p[1]);
  };

  // parse data from file
  GetPot            command_line(argc, argv);
  const std::string filename = command_line.follow("", 2, "-f", "--file");

  if (std::filesystem::exists(filename))
    {
      GetPot datafile(filename);

      left     = datafile("left", left);
      right    = datafile("right", right);
      n        = datafile("n", n);
      max_iter = datafile("max_iter", max_iter);
      tol      = datafile("tol", tol);
    }

  // solve laplace problem and take timings
  LaplaceSolver<T> ls(left, right, n, g, f_ex, max_iter, tol, mpi_comm);

  const double elapsed_time = utils::chrono([&]() { ls.solve(); });
  const T      l2_error     = ls.compute_l2_error(u_ex);

  if (mpi_rank == 0)
    {
      std::cout << "\nL2 error norm w.r.t. exact solution: " << l2_error
                << "\n\n";
    }

  // save results
  ls.write_csv("solution.csv");
  ls.write_vtk("solution.vtk");

  // save timings and L2 error norm
  if (mpi_rank == 0)
    {
      const std::string filename    = "performance.csv";
      const bool        is_new_file = !std::filesystem::exists(filename);
      std::ofstream     ofs(filename, std::ios_base::app);

      if (!ofs)
        {
          std::cerr << "ERROR: cannot open " << filename << "!\n";
        }
      else
        {
          // print header
          if (is_new_file)
            ofs << "\"n_cores\", \"n_points\", \"time[microsec]\", "
                   "\"L2_error_norm\"\n";

          // print performance information
          ofs << mpi_size << ", " << n << ", " << elapsed_time << ", "
              << l2_error << "\n";

          ofs.close();
        }
    }

  // finalize MPI
  MPI_Finalize();

  return 0;
}
