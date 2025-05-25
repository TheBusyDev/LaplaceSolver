#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <numbers>
#include <numeric>
#include <vector>

#include "matrix.hpp"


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
  using namespace laplace;

  constexpr size_t DIM = 2;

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
  const T      left  = 0.0;
  const T      right = 1.0;
  const T      len   = right - left;
  const size_t n     = 11;
  const T      h     = len / (n - 1);
  const T      g     = 0; // boundary values

  // exact solution, boundary conditions and forcing term, as lambda functions
  function_type u_ex = [](const point_type &p) {
    return sin(2 * pi * p[0]) * sin(2 * pi * p[1]);
  };

  function_type f_ex = [](const point_type &p) {
    return 8 * pi * pi * sin(2 * pi * p[0]) * sin(2 * pi * p[1]);
  };

  // solution vector
  Matrix<T> u;
  // forcing term vector
  Matrix<T> f;
  // points vector
  Matrix<point_type> p;

  // Vectors to store the number of elements to send to each
  // processor and the offset index where to start reading them from.
  std::vector<int> counts;
  std::vector<int> displs;

  // exlude boundary rows from scattering among ranks
  const size_t count     = (n - 2) / mpi_size;
  const int    remainder = (n - 2) % mpi_size;

  // scatter among ranks
  if (mpi_rank == 0)
    {
      // initialize solution with boundary conditions
      u.resize(n, n);
      u.fill(g);

      // initialize points and forcing term vector at each node
      p.resize(n, n);
      f.resize(n, n);

#pragma omp parallel for shared(p, f)
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
          {
            p(i, j) = {left + i * h, left + j * h};
            f(i, j) = f_ex(p(i, j));
          }

      // enforce counters and displacements to scatter data among ranks
      counts.resize(mpi_size, 0);
      std::fill(counts.begin(), counts.begin() + remainder, (count + 1) * n);
      std::fill(counts.begin() + remainder, counts.end(), count * n);

      displs.resize(mpi_size, 0);
      std::partial_sum(counts.begin(), counts.end() - 1, displs.begin() + 1);
    }

  // local number of rows, without ghost nodes
  const size_t n_local_rows = (mpi_rank < remainder) ? (count + 1) : count;
  // local number of rows, with ghost nodes
  const size_t n_local_rows_ghost = n_local_rows + 2;
  // number of locally owned nodes, without ghost entries
  const size_t n_local_nodes = n_local_rows * n;
  // number of locally owned nodes, with ghost entries
  const size_t n_local_nodes_ghost = n_local_rows_ghost * n;

  std::cout << "Number of rows on rank " << mpi_rank << ": "
            << n_local_rows_ghost << std::endl;

  // initialize local solution vector
  Matrix<T> u_local;
  u_local.resize(n_local_rows_ghost, n);

  MPI_Scatterv(/*sendbuf=*/u.data() + n,
               /*sendcounts=*/counts.data(),
               /*displs=*/displs.data(),
               /*sendtype=*/mpi_data_v<T>,
               /*recvbuf=*/u_local.data() + n,
               /*recvcount=*/n_local_nodes,
               /*recvtype=*/mpi_data_v<T>,
               /*root=*/0,
               /*comm=*/mpi_comm);

  // initialize local forcing term vector
  // TODO: create function to initialize f_local and u_local, also sending ghost
  // entries
  Matrix<T> f_local;
  f_local.resize(n_local_rows_ghost, n);

  MPI_Scatterv(/*sendbuf=*/f.data() + n,
               /*sendcounts=*/counts.data(),
               /*displs=*/displs.data(),
               /*sendtype=*/mpi_data_v<T>,
               /*recvbuf=*/f_local.data() + n,
               /*recvcount=*/n_local_nodes,
               /*recvtype=*/mpi_data_v<T>,
               /*root=*/0,
               /*comm=*/mpi_comm);

  // exchange boundary data
  if (mpi_rank == 0)
    {
      std::copy(u.begin(), u.begin() + n, u_local.begin());

      MPI_Send(/*buf=*/u.data() + ((n - 1) * n),
               /*count=*/n,
               /*datatype=*/mpi_data_v<T>,
               /*dest=*/mpi_size - 1,
               /*tag=*/0,
               /*comm=*/mpi_comm);
    }
  else if (mpi_rank == mpi_size - 1)
    {
      MPI_Recv(/*buf=*/u_local.data() + (n_local_nodes_ghost - n),
               /*count=*/n,
               /*datatype=*/mpi_data_v<T>,
               /*source=*/0,
               /*tag=*/0,
               /*comm=*/mpi_comm,
               /*status=*/MPI_STATUS_IGNORE);
    }

  // exchange ghost cells with previous rank
  if (mpi_rank != 0)
    {
      MPI_Sendrecv(/*sendbuf=*/u_local.data() + n,
                   /*sendcount=*/n,
                   /*sendtype=*/mpi_data_v<T>,
                   /*dest=*/mpi_rank - 1,
                   /*sendtag=*/0,
                   /*recvbuf=*/u_local.data(),
                   /*recvcount=*/n,
                   /*recvtype=*/mpi_data_v<T>,
                   /*source=*/mpi_rank - 1,
                   /*recvtag=*/0,
                   /*comm=*/mpi_comm,
                   /*status=*/MPI_STATUS_IGNORE);
    }

  // exchange ghost cells with next rank
  if (mpi_rank != mpi_size - 1)
    {
      MPI_Sendrecv(/*sendbuf=*/u_local.data() + (n_local_nodes_ghost - 2 * n),
                   /*sendcount=*/n,
                   /*sendtype=*/mpi_data_v<T>,
                   /*dest=*/mpi_rank + 1,
                   /*sendtag=*/0,
                   /*recvbuf=*/u_local.data() + (n_local_nodes_ghost - n),
                   /*recvcount=*/n,
                   /*recvtype=*/mpi_data_v<T>,
                   /*source=*/mpi_rank + 1,
                   /*recvtag=*/0,
                   /*comm=*/mpi_comm,
                   /*status=*/MPI_STATUS_IGNORE);
    }

  // make sure all the ranks executed the previous operations before starting
  // the jacobi loop
  MPI_Barrier(mpi_comm);

  // jacobi loop
  const unsigned k_max     = 1000;
  const T        h_squared = h * h;
  Matrix<T>      u_old;

  for (unsigned k = 0; k < k_max; ++k)
    {
      u_old = u_local;

      // std::cout << k << " iteration...\n";
      // #pragma omp parallel for shared(u_local)
      for (size_t i = 1; i < n_local_rows_ghost - 1; ++i)
        for (size_t j = 1; j < n - 1; ++j)
          u_local(i, j) =
            0.25 * (u_old(i - 1, j) + u_old(i + 1, j) + u_old(i, j - 1) +
                    u_old(i, j + 1) + h_squared * f_local(i, j));

      // TODO: exchange ghost cells
    }

  // collect solution in one vector
  MPI_Gatherv(/*sendbuf=*/u_local.data() + n,
              /*sendcount=*/n_local_nodes,
              /*sendtype=*/mpi_data_v<T>,
              /*recvbuf=*/u.data() + n,
              /*recvcounts=*/counts.data(),
              /*displs=*/displs.data(),
              /*recvtype=*/mpi_data_v<T>,
              /*root=*/0,
              /*comm=*/mpi_comm);

  std::cout << "Hello world! This is rank " << mpi_rank << " out of "
            << mpi_size << " processors, on " << proc_name << "." << std::endl;

  // Finalize MPI.
  MPI_Finalize();

  return 0;
}
