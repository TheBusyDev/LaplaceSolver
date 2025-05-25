#ifndef LAPLACE_BASE_MATRIX_HPP
#define LAPLACE_BASE_MATRIX_HPP

#include <cassert>
#include <mpi.h>
#include <vector>

namespace laplace::MPI
{
  /**
   * @brief Base matrix class.
   *
   * @tparam T The data type to be stored inside the matrix.
   *
   * This class stores data in a flat @c std::vector and offers a 2D matrix view
   * (with row-major ordering) through the @c operator() .
   */
  template <typename T>
  class BaseMatrix
  {
  public:
    /// Constructor.
    BaseMatrix(const size_t   &n_rows_,
               const size_t   &n_cols_,
               const T        &fill_in_value,
               const MPI_Comm &mpi_comm_)
      : n_rows(n_rows_)
      , n_cols(n_cols_)
      , mpi_comm(mpi_comm_)
    {
      /// initialize MPI variables
      MPI_Comm_size(mpi_comm, &mpi_size);
      MPI_Comm_rank(mpi_comm, &mpi_rank);

      // exlude boundary rows from scattering among ranks, since they are
      // inactive
      const size_t quotient  = (n_rows - 2) / mpi_size;
      const int    remainder = (n_rows - 2) % mpi_size;

      n_local_rows = (mpi_rank < remainder) ? (quotient + 1) : quotient;

      // initialize data on master rank only
      if (mpi_rank == 0)
        {
          values.resize(n_rows * n_cols, fill_in_value);

          counts.resize(mpi_size, 0);
          std::fill(counts.begin(),
                    counts.begin() + remainder,
                    (quotient + 1) * n_cols);
          std::fill(counts.begin() + remainder,
                    counts.end(),
                    quotient * n_cols);

          displs.resize(mpi_size, 0);
          std::partial_sum(counts.begin(),
                           counts.end() - 1,
                           displs.begin() + 1);
        }
    }

    /// Virtual destructor.
    virtual ~BaseMatrix() = default;

    /// Return the entry at position {i, j} (non-const version).
    T &
    operator()(const size_t &i, const size_t &j)
    {
      assert("Out-of-range indices!" && i < n_rows && j < n_cols);
      return values[i * n_cols + j];
    }

    /// Return the entry at position {i, j} (const version).
    T
    operator()(const size_t &i, const size_t &j) const
    {
      assert("Out-of-range indices!" && i < n_rows && j < n_cols);
      return values[i * n_cols + j];
    }

  protected:
    /// The number of rows.
    const size_t n_rows;
    /// The number of columns.
    const size_t n_cols;
    /// The number of locally owned rows.
    size_t n_local_rows;
    /// The matrix entries, stored in a @c std::vector .
    std::vector<T> values;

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
  };
} // namespace laplace::MPI

#endif