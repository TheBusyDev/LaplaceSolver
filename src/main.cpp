#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <numbers>
#include <numeric>
#include <vector>


/// @brief MPI data to send data between ranks.
template <std::floating_point T>
struct mpi_data
{
  static inline const MPI_Datatype value = NULL;
};

/// @brief Specialization of the struct above for @c float .
template <>
struct mpi_data<float>
{
  static inline const MPI_Datatype value = MPI_FLOAT;
};

/// @brief Specialization of the struct above for @c double .
template <>
struct mpi_data<double>
{
  static inline const MPI_Datatype value = MPI_DOUBLE;
};

/// @brief Shorthand for mpi_data value.
template <typename T>
inline const MPI_Datatype mpi_data_v = mpi_data<T>::value;


int
main(int argc, char **argv)
{
  constexpr unsigned DIM = 2;

  using T             = double;
  using point_type    = std::array<T, DIM>;
  using function_type = std::function<T(const point_type &)>;

  constexpr T pi = std::numbers::pi_v<T>;

  // Initialize MPI and define the communicator.
  MPI_Init(&argc, &argv);
  MPI_Comm mpi_comm = MPI_COMM_WORLD;

  // Get the number of processes.
  int mpi_size;
  MPI_Comm_size(mpi_comm, &mpi_size);

  // Get the rank of current process.
  int mpi_rank;
  MPI_Comm_rank(mpi_comm, &mpi_rank);

  // Get the name of the processor.
  char proc_name[MPI_MAX_PROCESSOR_NAME];
  int  name_length;
  MPI_Get_processor_name(proc_name, &name_length);

  // initialize data
  const T        Lx = 1.0;
  const T        Ly = 1.0;
  const T        u0 = 1.0; // initial guess
  const unsigned Nx = 10;
  const unsigned Ny = 10;

  // exact solution and forcing term, as lambda functions
  function_type u_ex = [](const point_type &p) {
    return sin(2 * pi * p[0]) * sin(2 * pi * p[1]);
  };

  function_type f_ex = [](const point_type &p) {
    return 8 * pi * pi * sin(2 * pi * p[0]) * sin(2 * pi * p[1]);
  };

  std::vector<T> u;
  // Vectors to store the number of elements to send to each
  // processor and the offset index where to start reading them from.
  std::vector<int> counts;
  std::vector<int> displs;

  const unsigned count     = Nx / mpi_size;
  const unsigned remainder = Nx % mpi_size;

  // scatter among all the processors
  if (mpi_rank == 0)
    {
      u.resize(Nx * Ny, u0);

      counts.resize(mpi_size, 0);
      std::fill(counts.begin(), counts.begin() + remainder, (count + 1) * Ny);
      std::fill(counts.begin() + remainder, counts.end(), count * Ny);

      displs.resize(mpi_size, 0);
      std::partial_sum(counts.begin(), counts.end() - 1, displs.begin() + 1);
    }

  const unsigned Nx_local = (mpi_rank < remainder) ? (count + 1) : count;

  std::cout << "Number of rows on rank " << mpi_rank << ": " << Nx_local
            << std::endl;

  std::vector<T> u_local(Nx_local * Ny);

  MPI_Scatterv(u.data(),
               counts.data(),
               displs.data(),
               mpi_data_v<T>,
               u_local.data(),
               u_local.size(),
               mpi_data_v<T>,
               0,
               mpi_comm);

  // collect solution in one vector
  MPI_Gatherv(u_local.data(),
              u_local.size(),
              mpi_data_v<T>,
              u.data(),
              counts.data(),
              displs.data(),
              mpi_data_v<T>,
              0,
              mpi_comm);

  std::cout << "Hello world! This is rank " << mpi_rank << " out of "
            << mpi_size << " processors, on " << proc_name << "." << std::endl;

  // Finalize MPI.
  MPI_Finalize();

  return 0;
}
