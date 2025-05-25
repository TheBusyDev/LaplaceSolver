#ifndef LAPLACE_LAPLACE_SOLVER_HPP
#define LAPLACE_LAPLACE_SOLVER_HPP

#include <mpi.h>
#include <omp.h>

#include "global_matrix.hpp"
#include "local_matrix.hpp"
#include "type_traits.hpp"

namespace laplace
{
  template <std::floating_point T>
  class LaplaceSolver
  {
  private:
    /// Type used to define mesh points.
    using point_type = type_traits::point_type<T, 2>;
    /// Signature of functions used to manipulate mesh points.
    using function_type = type_traits::function_type<T, 2>;

  public:
    /// Constructor
    LaplaceSolver(const T             &left,
                  const T             &right,
                  const size_t        &n,
                  const T             &g,
                  const function_type &f_fun,
                  const MPI_Comm      &mpi_comm)
      : h((right - left) / (n - 1))
      , u(n, n, g, mpi_comm)
      , f(n, n, 0, mpi_comm)
      , p(n, n, {0, 0}, mpi_comm)
    {
      /// initialize MPI variables
      MPI_Comm_size(mpi_comm, &mpi_size);
      MPI_Comm_rank(mpi_comm, &mpi_rank);

      // initialize data on master rank
      if (mpi_rank == 0)
        {
#pragma omp parallel for shared(p, f)
          for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
              {
                p(i, j) = {left + i * h, left + j * h};
                f(i, j) = f_fun(p(i, j));
              }
        }
    }

  private:
    /// Mesh spacing.
    const T h;

    /// Solution matrix.
    MPI::GlobalMatrix<T> u;
    /// Forcing term matrix.
    MPI::GlobalMatrix<T> f;
    /// Points matrix.
    MPI::GlobalMatrix<point_type> p;

    /// Number of total processes.
    int mpi_size;
    /// Rank number of the current process.
    int mpi_rank;
  };
} // namespace laplace

#endif