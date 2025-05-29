#ifndef LAPLACE_FACTORY_HPP
#define LAPLACE_FACTORY_HPP

#include <concepts>
#include <memory>

#include <mpi.h>

#include "laplace_abstract.hpp"
#include "laplace_par.hpp"
#include "laplace_seq.hpp"

namespace laplace
{
  /**
   * @brief Laplace solver class factory.
   *
   * @param params   Laplace solver parameters.
   * @param mpi_comm MPI communicator.
   *
   * This function returns a @c std::unique_ptr to either LaplaceSeq or
   * LaplacePar classes.
   *
   * If the program is launched with 1 processor only, e.g.:
   * @code
   * mpirun -n 1 ./main # or, equivalently: ./main
   * @endcode
   * then this factory returns a @c std::unique_ptr to LaplaceSeq , otherwise it
   * returns a @c std::unique_ptr to LaplacePar .
   * Indeed, you can parallelize with MPI+OpenMP by calling:
   * @code
   * OMP_NUM_THREADS=2 mpirun -n 2 ./main
   * @endcode
   *
   * @note If MPI size is 1, then the sequential class is created, which will
   * also enforce the number of OpenMP threads to be equal to 1! (see LaplaceSeq
   * class documentation for further information).
   */
  template <std::floating_point T>
  std::unique_ptr<LaplaceAbstract<T>>
  make_laplace(const LaplaceParams<T> &params, const MPI_Comm &mpi_comm)
  {
    int mpi_size;
    MPI_Comm_size(mpi_comm, &mpi_size);

    if (mpi_size == 1)
      {
        return std::make_unique<LaplaceSeq<T>>(params, mpi_comm);
      }
    else
      {
        return std::make_unique<LaplacePar<T>>(params, mpi_comm);
      }
  }
} // namespace laplace

#endif