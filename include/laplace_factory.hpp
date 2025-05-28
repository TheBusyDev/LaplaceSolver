#ifndef LAPLACE_FACTORY_HPP
#define LAPLACE_FACTORY_HPP

#include <concepts>
#include <memory>

#include <mpi.h>
#include <omp.h>

#include "laplace_abstract.hpp"
#include "laplace_par.hpp"
#include "laplace_seq.hpp"

namespace laplace
{
  /**
   * @brief Laplace solver class factory.
   *
   * This function returns a @c std::unique_ptr to either LaplaceSeq or
   * LaplacePar classes.
   *
   * If the program is launched with 1 processor and 1 thread only, e.g.:
   * @code
   * export OMP_NUM_THREADS=1
   * ./main
   * @endcode
   * then this factory returns a @c std::unique_ptr to LaplaceSeq , otherwise it
   * returns a @c std::unique_ptr to LaplacePar .
   * Indeed, you can parallelize using OpenMP only by calling:
   * @code
   * export OMP_NUM_THREADS=2
   * ./main
   * @endcode
   * Finally, to get a fully parallelization with MPI+OpenMP:
   * @code
   * export OMP_NUM_THREADS=2
   * mpirun -n 2 ./main
   * @endcode
   */
  template <std::floating_point T, typename Function>
  std::unique_ptr<LaplaceAbstract<T>>
  make_laplace(const T        &left,
               const T        &right,
               const size_t   &n,
               const size_t   &max_iter,
               const T        &tol,
               const T        &u0,
               const Function &g_fun,
               const Function &f_fun,
               const MPI_Comm &mpi_comm)
  {
    int mpi_size, num_threads;
    MPI_Comm_size(mpi_comm, &mpi_size);

#pragma omp parallel master
    num_threads = omp_get_num_threads();

    if (mpi_size == 1 && num_threads == 1)
      {
        return std::make_unique<LaplaceSeq<T>>(
          left, right, n, max_iter, tol, u0, g_fun, f_fun, mpi_comm);
      }
    else
      {
        return std::make_unique<LaplacePar<T>>(
          left, right, n, max_iter, tol, u0, g_fun, f_fun, mpi_comm);
      }
  }
} // namespace laplace

#endif