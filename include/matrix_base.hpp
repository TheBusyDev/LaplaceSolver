#ifndef LAPLACE_MPI_MATRIX_BASE_HPP
#define LAPLACE_MPI_MATRIX_BASE_HPP

#include <cassert>
#include <type_traits>
#include <utility>
#include <vector>

#include <mpi.h>

#include "type_traits.hpp"

namespace laplace::MPI
{
  /**
   * @brief Matrix base class.
   *
   * @tparam T The data type to be stored inside the matrix.
   *
   * This class stores data in a @c std::vector and offers a 2D matrix view
   * (with row-major ordering) through the @c operator() .
   */
  template <typename T>
  class MatrixBase
  {
  public:
    /**
     * @brief Constructor.
     *
     * @param mpi_comm_ MPI communicator.
     */
    MatrixBase(const MPI_Comm &mpi_comm_)
      : n_rows(0)
      , n_cols(0)
      , mpi_comm(mpi_comm_)
    {
      // initialize MPI variables
      MPI_Comm_size(mpi_comm, &mpi_size);
      MPI_Comm_rank(mpi_comm, &mpi_rank);
    }

    /// Virtual destructor.
    virtual ~MatrixBase() = default;

    /// Return matrix size as a @c std::pair .
    std::pair<size_t, size_t>
    size() const
    {
      return {n_rows, n_cols};
    }

    /**
     * @brief Resize the matrix, filling the entries the specified value.
     *
     * @param n_rows_       The number of rows.
     * @param n_cols_       The number of columns.
     * @param fill_in_value The fill-in value (0 by default).
     *
     * @note @c shrink_to_fit is called inside this method to ensure that
     * the correct amount of memory is allocated for the underlying vector.
     */
    void
    resize(const size_t &n_rows_,
           const size_t &n_cols_,
           const T      &fill_in_value = T{0})
    {
      values.resize(n_rows_ * n_cols_, fill_in_value);
      values.shrink_to_fit();
      n_rows = n_rows_;
      n_cols = n_cols_;
    }

    /// Clear the underlying vector and free up memory.
    /// Equivalent to @c resize(0,0) .
    void
    clear()
    {
      resize(0, 0);
    }

    /**
     * @brief Swap underlying vector with @c other .
     *
     * @param other The other matrix.
     *
     * @warning Only matrices with the same size and defined in the same
     * MPI communicator can be swapped!
     */
    void
    swap(MatrixBase<T> &other)
    {
      assert(
        "Matrices must belong to the same MPI communicator to be swapped!" &&
        this->mpi_comm == other.mpi_comm);
      assert("Matrices must have the same size to be swapped!" &&
             this->size() == other.size());

      this->values.swap(other.values);
    }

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

    /**
     * @brief Return square of Frobenius error norm w.r.t. @c other
     * (i.e. Frobenius norm of the difference between this matrix
     * and @c other ).
     *
     * @param other The other function/matrix to be compared with.
     *
     * @c other argument must be a functor. It will be invoked with 2
     * indices {i,j} as input arguments (as prescribed by the concept
     * type_traits::is_index_function ).
     *
     * @note Trigger an @c assert if @c other size is different from the
     * size of the current matrix.
     */
    template <typename Function>
      requires type_traits::is_index_function<Function, T>
    T
    frob_error_squared(const Function &other) const;

    /// Return Frobenius norm error (i.e. square root of the method above).
    template <typename Function>
      requires type_traits::is_index_function<Function, T>
    T
    frob_error(const Function &other) const
    {
      return std::sqrt(frob_error_squared(other));
    }

  protected:
    /// The number of rows.
    size_t n_rows;
    /// The number of columns.
    size_t n_cols;
    /// The matrix entries, stored in a @c std::vector .
    std::vector<T> values;

    /// MPI communicator.
    MPI_Comm mpi_comm;
    /// Number of total processes.
    int mpi_size;
    /// Rank number of the current process.
    int mpi_rank;
  };


  /* --------------------------------------------------------------- *
   * --------------------------------------------------------------- *
   * ----------------------- IMPLEMENTATIONS ----------------------- *
   * --------------------------------------------------------------- *
   * --------------------------------------------------------------- */


  template <typename T>
  template <typename Function>
    requires type_traits::is_index_function<Function, T>
  T
  MatrixBase<T>::frob_error_squared(const Function &other) const
  {
    T diff;    // difference
    T acc = 0; // accumulator

    if constexpr (std::is_base_of_v<MatrixBase<T>, Function>)
      {
        assert("2 matrices must have the same size to compute L2 error norm" &&
               this->size() == other.size());
        // MatrixBase and derived classes are thread-safe,
        // so no private copy is needed
#pragma omp parallel for private(diff) reduction(+ : acc)
        for (size_t i = 0; i < n_rows; ++i)
          for (size_t j = 0; j < n_cols; ++j)
            {
              diff = other(i, j) - (*this)(i, j);
              acc += diff * diff;
            }
      }
    else
      {
        // make a private copy of other to ensure thread-safety
#pragma omp parallel for firstprivate(other) private(diff) reduction(+ : acc)
        for (size_t i = 0; i < n_rows; ++i)
          for (size_t j = 0; j < n_cols; ++j)
            {
              diff = other(i, j) - (*this)(i, j);
              acc += diff * diff;
            }
      }

    return acc;
  }
} // namespace laplace::MPI

#endif