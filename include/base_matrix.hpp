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
    BaseMatrix(const MPI_Comm &mpi_comm_)
      : n_rows(0)
      , n_cols(0)
      , mpi_comm(mpi_comm_)
    {
      /// initialize MPI variables
      MPI_Comm_size(mpi_comm, &mpi_size);
      MPI_Comm_rank(mpi_comm, &mpi_rank);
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
    size_t n_rows;
    /// The number of columns.
    size_t n_cols;
    /// The matrix entries, stored in a @c std::vector .
    std::vector<T> values;

    /// MPI communicator.
    const MPI_Comm mpi_comm;
    /// Number of total processes.
    int mpi_size;
    /// Rank number of the current process.
    int mpi_rank;
  };
} // namespace laplace::MPI

#endif