#ifndef LAPLACE_MATRIX_HPP
#define LAPLACE_MATRIX_HPP

#include <algorithm>
#include <cassert>
#include <vector>

namespace laplace
{
  /**
   * @brief Matrix class.
   *
   * @tparam T The data type to be stored inside the matrix.
   *
   * This class stores data in a flat @c std::vector and offers a 2D matrix view
   * (with row-major ordering) through the @c operator() .
   */
  template <typename T>
  class Matrix
  {
  public:
    /// Constructor.
    Matrix()
      : n_rows(0)
      , n_cols(0)
    {}

    /// Resize matrix, filling the entries with zeros.
    void
    resize(const size_t &n_rows_, const size_t &n_cols_)
    {
      values.resize(n_rows_ * n_cols_, T{0});
      n_rows = n_rows_;
      n_cols = n_cols_;
    }

    /// Fill matrix entries with a given value.
    void
    fill(const T &value)
    {
      std::fill(values.begin(), values.end(), value);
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

    /// Return begin iterator.
    std::vector<T>::iterator
    begin()
    {
      return values.begin();
    }

    /// Return end iterator.
    std::vector<T>::iterator
    end()
    {
      return values.end();
    }

    /// Return raw data.
    T *
    data()
    {
      return values.data();
    }

  private:
    /// The number of rows.
    size_t n_rows;
    /// The number of columns.
    size_t n_cols;
    /// The matrix entries, stored in a @c std::vector .
    std::vector<T> values;
  };
} // namespace laplace

#endif