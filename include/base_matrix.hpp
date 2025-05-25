#ifndef LAPLACE_BASE_MATRIX_HPP
#define LAPLACE_BASE_MATRIX_HPP

#include <cassert>
#include <vector>

namespace laplace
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
    BaseMatrix()
      : n_rows(0)
      , n_cols(0)
    {}

    /// Virtual destructor.
    virtual ~BaseMatrix() = default;

    /// Resize matrix, filling the entries with the specified value.
    /// By default, fill the matrix with zeros.
    void
    resize(const size_t &n_rows_,
           const size_t &n_cols_,
           const T      &fill_in_value = T{0})
    {
      values.resize(n_rows_ * n_cols_, fill_in_value);
      n_rows = n_rows_;
      n_cols = n_cols_;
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

  protected:
    /// The number of rows.
    size_t n_rows;
    /// The number of columns.
    size_t n_cols;
    /// The matrix entries, stored in a @c std::vector .
    std::vector<T> values;
  };
} // namespace laplace

#endif