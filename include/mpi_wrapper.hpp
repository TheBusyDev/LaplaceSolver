#ifndef LAPLACE_MPI_WRAPPER_HPP
#define LAPLACE_MPI_WRAPPER_HPP

#include <algorithm>
#include <mpi.h>
#include <numeric>

#include "type_traits.hpp"

namespace laplace
{
  template <std::floating_point T>
  class MPI_Wrapper
  {
  public:
    MPI_Wrapper(const size_t n_, const MPI_Comm &mpi_comm_)
      : n(n_)
      , mpi_comm(mpi_comm_)
    {
      MPI_Comm_size(mpi_comm, &mpi_size);
      MPI_Comm_rank(mpi_comm, &mpi_rank);

      // exlude boundary rows from scattering among ranks, since they are
      // inactive
      const size_t quotient  = (n - 2) / mpi_size;
      const int    remainder = (n - 2) % mpi_size;

      n_local = (mpi_rank < remainder) ? (quotient + 1) : quotient;

      // initialize counts and displs on master
      if (mpi_rank == 0)
        {
          counts.resize(mpi_size, 0);
          std::fill(counts.begin(),
                    counts.begin() + remainder,
                    (quotient + 1) * n);
          std::fill(counts.begin() + remainder, counts.end(), quotient * n);

          displs.resize(mpi_size, 0);
          std::partial_sum(counts.begin(),
                           counts.end() - 1,
                           displs.begin() + 1);
        }
    }

  private:
    /// Total number of rows.
    const size_t n;
    /// Number of locally owned rows.
    size_t n_local;

    /// MPI communicator.
    const MPI_Comm mpi_comm;
    /// Number of total processes.
    int mpi_size;
    /// Rank number of the current process.
    int mpi_rank;

    /// Vector containing the number of elements per rank.
    std::vector<int> counts;
    /// Vector containing the displacements to scatter data among ranks.
    std::vector<int> displs;

    /// MPI data type, selected from type traits.
    static inline const MPI_Datatype mpi_data_type =
      type_traits::mpi_data_type_t<T>;
  };
} // namespace laplace

#endif