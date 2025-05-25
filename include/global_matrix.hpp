#ifndef LAPLACE_GLOBAL_MATRIX_HPP
#define LAPLACE_GLOBAL_MATRIX_HPP

#include <algorithm>
#include <mpi.h>
#include <numeric>

#include "base_matrix.hpp"

namespace laplace::MPI
{
  template <typename T>
  class GlobalMatrix : public BaseMatrix<T>
  {
  public:
    /// Constructor.
    GlobalMatrix(const size_t   &n_rows_,
                 const size_t   &n_cols_,
                 const T        &fill_in_value,
                 const MPI_Comm &mpi_comm_)
      : BaseMatrix<T>(mpi_comm_)
    {
      // exlude boundary rows from scattering among ranks, since they are
      // inactive
      const size_t quotient  = (this->n_rows - 2) / this->mpi_size;
      const int    remainder = (this->n_rows - 2) % this->mpi_size;

      n_local_rows = (this->mpi_rank < remainder) ? (quotient + 1) : quotient;

      // initialize data on master rank only
      if (this->mpi_rank == 0)
        {
          // resize underlying vector
          this->n_rows = n_rows_;
          this->n_cols = n_cols_;
          this->values.resize(n_rows_ * n_cols_, fill_in_value);

          // fill counts and displacements to scatter data later
          counts.resize(this->mpi_size, 0);
          std::fill(counts.begin(),
                    counts.begin() + remainder,
                    (quotient + 1) * n_cols_);
          std::fill(counts.begin() + remainder,
                    counts.end(),
                    quotient * n_cols_);

          displs.resize(this->mpi_size, 0);
          std::partial_sum(counts.begin(),
                           counts.end() - 1,
                           displs.begin() + 1);
        }
    }

  protected:
    /// The number of locally owned rows.
    size_t n_local_rows;

    /// Vector containing the number of elements per rank.
    std::vector<int> counts;
    /// Vector containing the displacements to scatter data among ranks.
    std::vector<int> displs;
  };
} // namespace laplace::MPI

#endif