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
                  const size_t        &max_iter_,
                  const MPI_Comm      &mpi_comm)
      : h((right - left) / (n - 1))
      , max_iter(max_iter_)
      , u(n, n, g, mpi_comm)
      , h_squared_f(n, n, 0, mpi_comm)
      , points(n, n, {0, 0}, mpi_comm)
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
                const point_type p{left + i * h, left + j * h};
                points(i, j)      = p;
                h_squared_f(i, j) = h * h * f_fun(p);
              }
        }
    }

    const MPI::GlobalMatrix<T> &
    get_solution() const
    {
      return u;
    }

    void
    solve()
    {
      if (mpi_size == 1)
        solve_sequential();
      else
        { // TODO.
        }
    }

  private:
    T
    jacobi_update(const size_t             &i,
                  const size_t             &j,
                  const MPI::BaseMatrix<T> &u_old) const
    {
      return 0.25 * (u_old(i - 1, j) + u_old(i + 1, j) + u_old(i, j - 1) +
                     u_old(i, j + 1) + h_squared_f(i, j));
    }

    void
    solve_sequential()
    {
      MPI::GlobalMatrix<T> u_old = u;
      const auto &[n, _]         = u.size();

      for (size_t k = 0; k < max_iter; ++k)
        {
          u_old = u;

          for (size_t i = 1; i < n - 1; ++i)
            for (size_t j = 1; j < n - 1; ++j)
              u(i, j) = jacobi_update(i, j, u_old);
        }
    }

    /// Mesh spacing.
    const T h;
    /// Maximum number of jacobi iterations.
    const T max_iter;

    /// Solution matrix.
    MPI::GlobalMatrix<T> u;
    /// Forcing term matrix - (h^2 * f) is precomputed to save computational
    /// resources when performing the jacobi iterations.
    MPI::GlobalMatrix<T> h_squared_f;
    /// Points matrix.
    MPI::GlobalMatrix<point_type> points;

    /// Number of total processes.
    int mpi_size;
    /// Rank number of the current process.
    int mpi_rank;
  };
} // namespace laplace

#endif