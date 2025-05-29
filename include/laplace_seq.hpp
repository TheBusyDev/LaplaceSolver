#ifndef LAPLACE_LAPLACE_SEQ_HPP
#define LAPLACE_LAPLACE_SEQ_HPP

#include <cmath>
#include <concepts>
#include <iostream>
#include <memory>

#include <omp.h>

#include "laplace_abstract.hpp"

namespace laplace
{
  /**
   * @brief This class inherits from laplace::LaplaceAbstract and overrides
   * LaplaceAbstract::solve method to solve Laplace problem sequentially.
   *
   * @note Number of threads is manually set to 1 to ensure sequential execution
   * by invoking: <tt>omp_set_num_threads(1)</tt>.
   */
  template <std::floating_point T>
  class LaplaceSeq : public LaplaceAbstract<T>
  {
  public:
    /// Use constructor from base class.
    using LaplaceAbstract<T>::LaplaceAbstract;

    /// Solve Laplace problem sequentially using Jacobi method (override of
    /// LaplaceAbstract::solve ).
    virtual void
    solve() override;

    /// Clone this object and return a @c std::unique_ptr .
    virtual std::unique_ptr<LaplaceAbstract<T>>
    clone() const override
    {
      return std::make_unique<LaplaceSeq<T>>(*this);
    }
  };


  /* --------------------------------------------------------------- *
   * --------------------------------------------------------------- *
   * ----------------------- IMPLEMENTATIONS ----------------------- *
   * --------------------------------------------------------------- *
   * --------------------------------------------------------------- */


  template <std::floating_point T>
  void
  LaplaceSeq<T>::solve()
  {
    std::cout << "\nSolving Laplace problem in sequential mode...\n";

    // get number of threads and set it to 1 to ensure sequential execution
    int old_num_threads;

#pragma omp parallel master
    old_num_threads = omp_get_num_threads();

    omp_set_num_threads(1);

    // perform jacobi iterations (check on tolerance is disabled if tol <= 0)
    const T h_squared   = this->h * this->h;
    const T tol_squared = (this->tol > 0) ? this->tol * this->tol : -1.0;

    T      l2_error_squared = tol_squared + 1;
    size_t k                = 0;

    MPI::MatrixGlobal<T> u_old = this->u; // old solution matrix

    while (k < this->max_iter && l2_error_squared > tol_squared)
      {
        // swap matrices for efficiency!
        this->u.swap(u_old);

        for (size_t i = 1; i < this->n - 1; ++i)
          for (size_t j = 1; j < this->n - 1; ++j)
            this->u(i, j) = this->jacobi_update(i, j, u_old, this->h_squared_f);

        l2_error_squared = h_squared * this->u.frob_error_squared(u_old);
#ifndef NDEBUG
        std::cout << "Iteration " << k
                  << ", L2 error norm: " << std::sqrt(l2_error_squared) << "\n";
#endif
        ++k;
      }

    if (k == this->max_iter)
      std::cout << "\nJacobi method did not reach the fixed tolerance ("
                << this->tol << ") in " << k << " iterations!\n";
    else
      std::cout << "\nConverged in " << k << " iterations!\n";

    // restore old number of threads
    omp_set_num_threads(old_num_threads);
  }
} // namespace laplace

#endif