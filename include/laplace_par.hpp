#ifndef LAPLACE_LAPLACE_PAR_HPP
#define LAPLACE_LAPLACE_PAR_HPP

#include <cassert>
#include <cmath>
#include <concepts>
#include <iostream>
#include <numeric>
#include <vector>

#include <mpi.h>
#include <omp.h>

#include "laplace_abstract.hpp"
#include "matrix_local.hpp"
#include "type_traits.hpp"

namespace laplace
{
  /**
   * @brief This class inherits from laplace::LaplaceAbstract and overrides
   * LaplaceAbstract::solve method to solve Laplace problem in parallel mode.
   *
   * This class is designed to work in parallel in multiple MPI ranks, by
   * firstly assembling global matrices and then scattering them among ranks.
   * The for-loops are then further parallelized among threads with OpenMP
   * (using an hybrid MPI-OpenMP approach).
   */
  template <std::floating_point T>
  class LaplacePar : public LaplaceAbstract<T>
  {
  public:
    /// Use constructor from base class.
    using LaplaceAbstract<T>::LaplaceAbstract;

    /**
     * @brief Solve Laplace problem in parallel using Jacobi method (override of
     * LaplaceAbstract::solve ).
     *
     * This method scatters the global matrices (stored in the master rank only)
     * to the local matrices (stored in all ranks), printing a brief recap of
     * the memory allocation per rank. Then, Jacobi iterations are performed and
     * finally local matrices are gathered in the master rank.
     */
    virtual void
    solve() override;

    /// Clone this object and return a @c std::unique_ptr .
    virtual std::unique_ptr<LaplaceAbstract<T>>
    clone() const override
    {
      return std::make_unique<LaplacePar<T>>(*this);
    }

  protected:
    /// Gather and print points distribution among ranks (including ghost
    /// entries).
    void
    print_allocation(const size_t &n_local_points) const;
  };


  /* --------------------------------------------------------------- *
   * --------------------------------------------------------------- *
   * ----------------------- IMPLEMENTATIONS ----------------------- *
   * --------------------------------------------------------------- *
   * --------------------------------------------------------------- */


  template <std::floating_point T>
  void
  LaplacePar<T>::solve()
  {
    assert("LaplacePar class is not guaranteed to work in sequential mode!" &&
           this->mpi_size > 1);

#pragma omp parallel master
    if (this->mpi_rank == 0)
      std::cout << "\nSolving Laplace problem in parallel mode, with "
                << this->mpi_size << " ranks and " << omp_get_num_threads()
                << " threads...\n"
                << "Scattering data among the ranks...\n";

    // scatter global matrix among all the ranks
    MPI::MatrixLocal<T> u_local(this->mpi_comm);
    MPI::MatrixLocal<T> h_squared_f_local(this->mpi_comm);
    this->u.scatter(u_local);
    this->h_squared_f.scatter(h_squared_f_local);
    const auto &[n_rows, n_cols] = u_local.size();

    if (this->mpi_rank == 0)
      std::cout << "Data scattered sucessfully!\n";

    print_allocation(n_rows * n_cols);

    // perform jacobi iterations (check on tolerance is disabled if tol <= 0)
    const T h_squared     = this->h * this->h;
    const T tol_squared   = (this->tol > 0) ? this->tol * this->tol : -1.0;
    bool    has_converged = false;
    size_t  k             = 0;

    MPI::MatrixLocal<T> u_old = u_local; // old solution matrix

    if (this->mpi_rank == 0)
      std::cout << "Starting Jacobi iterations...\n";

    while (k < this->max_iter && !has_converged)
      {
        // swap matrices for efficiency!
        u_local.swap(u_old);

#pragma omp parallel for
        // update local solution
        for (size_t i = 1; i < n_rows - 1; ++i)
          for (size_t j = 1; j < n_cols - 1; ++j)
            u_local(i, j) = this->jacobi_update(i, j, u_old, h_squared_f_local);

        u_local.exchange_ghost_entries();
        const T l2_error_squared =
          h_squared * u_local.frob_error_squared(u_old);

        const bool has_converged_locally = l2_error_squared < tol_squared;
        MPI_Allreduce(/*sendbuf=*/&has_converged_locally,
                      /*recvbuf=*/&has_converged,
                      /*count=*/1,
                      /*datatype=*/MPI_CXX_BOOL,
                      /*op=*/MPI_LAND,
                      /*comm=*/this->mpi_comm);

#ifndef NDEBUG
        // gather and print convergence status
        const T l2_error_local = std::sqrt(l2_error_squared);
        T       l2_error_acc   = 0; // accumulator
        MPI_Reduce(/*sendbuf=*/&l2_error_local,
                   /*recvbuf=*/&l2_error_acc,
                   /*count=*/1,
                   /*datatype=*/type_traits::mpi_float_type_t<T>,
                   /*op=*/MPI_SUM,
                   /*root=*/0,
                   /*comm=*/this->mpi_comm);

        if (this->mpi_rank == 0)
          std::cout << "Iteration " << k
                    << ", L2 error norm (average over ranks): "
                    << l2_error_acc / this->mpi_size << "\n";
#endif
        ++k;
      }

    // gather data from all the ranks
    if (this->mpi_rank == 0)
      std::cout << "Gathering data from all the ranks...\n";

    this->u.gather(u_local);

    if (this->mpi_rank == 0)
      {
        std::cout << "Data gathered successfully!\n";

        if (k == this->max_iter)
          std::cout << "\nJacobi method did not reach the fixed tolerance ("
                    << this->tol << ") in " << k << " iterations!\n";
        else
          std::cout << "\nConverged in " << k << " iterations!\n";
      }
  }


  template <std::floating_point T>
  void
  LaplacePar<T>::print_allocation(const size_t &n_local_points) const
  {
    std::vector<size_t> n_points_per_rank;
    std::vector<int>    counts;
    std::vector<int>    displs;

    if (this->mpi_rank == 0)
      {
        n_points_per_rank.resize(this->mpi_size);
        counts.resize(this->mpi_size, 1);
        displs.resize(this->mpi_size);
        std::iota(displs.begin(), displs.end(), 0);
      }

    // gather number of points allocated in each rank
    MPI_Gatherv(/*sendbuf=*/&n_local_points,
                /*sendcount=*/1,
                /*sendtype=*/type_traits::mpi_size_t,
                /*recvbuf=*/n_points_per_rank.data(),
                /*recvcounts=*/counts.data(),
                /*displs=*/displs.data(),
                /*recvtype=*/type_traits::mpi_size_t,
                /*root=*/0,
                /*comm=*/this->mpi_comm);

    if (this->mpi_rank == 0)
      {
        std::cout << "Points allocated per rank (including ghost entries):\n";

        for (int r = 0; r < this->mpi_size; ++r)
          std::cout << n_points_per_rank[r] << " points in rank " << r << "/"
                    << this->mpi_size << "\n";
      }
  }
} // namespace laplace

#endif