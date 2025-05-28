#ifndef LAPLACE_LAPLACE_SOLVER_HPP
#define LAPLACE_LAPLACE_SOLVER_HPP

#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <mpi.h>
#include <omp.h>

#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkStructuredPoints.h>
#include <vtkStructuredPointsWriter.h>

#include "matrix_global.hpp"
#include "matrix_local.hpp"
#include "type_traits.hpp"

namespace laplace
{
  /**
   * @brief Laplace solver class.
   *
   * This class set up and solve a Laplace problem using Jacobi method on a
   * square domain. The domain extrema, mesh discretization, boundary conditions
   * and forcing term are specified by the user in the class constructor.
   *
   * This class is designed to work in parallel in multiple MPI ranks, by
   * firstly assembling global matrices and then scattering them among ranks.
   * The for-loops are then further parallelized among threads with OpenMP
   * (using an hybrid MPI-OpenMP approach).
   *
   * @note If the program is launched with one processor only (<tt>-n 1</tt> option
   * from @c mpirun ), then Laplace problem is solved in sequential mode.
   * Otherwise, parallel mode is enabled.
   */
  template <std::floating_point T>
  class LaplaceSolver
  {
  public:
    /// Type used to define 2D mesh points.
    using point_type = type_traits::point_type<T>;

    /**
     * @brief Constructor.
     *
     * @param left_     The left side of the square domain.
     * @param right_    The right side of the square domain.
     * @param n_        The number of points for each side of the domain.
     * @param max_iter_ The maximum iterations of the Jacobi solver.
     * @param tol_      The tolerance to stop Jacobi iterations.
     * @param u0        The uniform initial guess to initialize the solution.
     * @param g_fun     The boundary conditions, as a functor.
     * @param f_fun     The forcing term, as a functor.
     * @param mpi_comm_ MPI communicator.
     */
    template <typename Function>
      requires type_traits::is_point_function<Function, T>
    LaplaceSolver(const T        &left_,
                  const T        &right_,
                  const size_t   &n_,
                  const size_t   &max_iter_,
                  const T        &tol_,
                  const T        &u0,
                  Function       &g_fun,
                  Function       &f_fun,
                  const MPI_Comm &mpi_comm_)
      : left(left_)
      , right(right_)
      , n(n_)
      , h((right_ - left_) / (n_ - 1))
      , max_iter(max_iter_)
      , tol(tol_)
      , points(n_, n_, {0, 0}, mpi_comm_)
      , u(n_, n_, u0, mpi_comm_)
      , h_squared_f(n_, n_, 0, mpi_comm_)
      , mpi_comm(mpi_comm_)
    {
      // initialize MPI variables
      MPI_Comm_size(mpi_comm, &mpi_size);
      MPI_Comm_rank(mpi_comm, &mpi_rank);

      // initialize data on master rank
      if (mpi_rank == 0)
        {
#pragma omp parallel for firstprivate(f_fun)
          for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
              {
                const point_type p{left + i * h, left + j * h};
                points(i, j)      = p;
                h_squared_f(i, j) = h * h * f_fun(p);
              }

#pragma omp parallel for firstprivate(g_fun)
          // initialize solution boundary entries
          for (size_t i = 0; i < n; ++i)
            {
              u(i, 0)     = g_fun(points(i, 0));
              u(0, i)     = g_fun(points(0, i));
              u(i, n - 1) = g_fun(points(i, n - 1));
              u(n - 1, i) = g_fun(points(n - 1, i));
            }
        }
    }

    /// Return a constant reference to the solution.
    const MPI::MatrixGlobal<T> &
    get_solution() const
    {
      return u;
    }

    /**
     * @brief Solve Laplace problem using Jacobi iterations.
     *
     * This method will automatically select between sequential mode (if
     * @c mpi_size is set to 1) and parallel mode.
     */
    void
    solve()
    {
      size_t k;

      if (mpi_size == 1)
        k = solve_sequential();
      else
        k = solve_parallel();

      if (mpi_rank == 0)
        {
          if (k == max_iter)
            std::cerr << "\nERROR: Jacobi method did not converge in " << k
                      << " iterations!\n";
          else
            std::cout << "\nConverged in " << k << " iterations!\n";
        }
    }

    /// Compute L2 error norm w.r.t. exact solution.
    /// Return @c nan when it is not invoked by the master rank.
    template <typename Function>
      requires type_traits::is_point_function<Function, T>
    T
    l2_error(Function &u_ex) const
    {
      if (mpi_rank == 0)
        {
          auto u_ex_pt = [&, u_ex](const size_t &i, const size_t &j) mutable {
            return u_ex(points(i, j));
          };

          return h * u.frob_error(u_ex_pt);
        }
      else
        {
          return type_traits::nan<T>;
        }
    }

    /// Write mesh and solution to csv file.
    void
    write_csv(std::string filename) const
    {
      if (mpi_rank == 0)
        {
          if (!filename.ends_with(".csv"))
            filename += ".csv";

          std::cout << "Writing solution to " << filename << "...\n";
          std::ofstream ofs(filename);

          if (!ofs)
            {
              std::cerr << "ERROR: cannot open " << filename << "!\n";
              return;
            }

          ofs << "\"point_x\", \"point_y\", \"solution\"\n";

          for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
              {
                const point_type &p = points(i, j);
                ofs << p[0] << ", " << p[1] << ", " << u(i, j) << "\n";
              }

          ofs.close();
        }
    }

    /// Write mesh (as @c vtkStructuredPoints ) and solution to vtk file.
    void
    write_vtk(std::string filename) const
    {
      if (mpi_rank == 0)
        {
          if (!filename.ends_with(".vtk"))
            filename += ".vtk";

          std::cout << "Writing solution to " << filename << "...\n";

          // create structured points dataset
          vtkNew<vtkStructuredPoints> grid;
          grid->SetDimensions(n, n, 1);
          grid->SetOrigin(left, left, left);
          grid->SetSpacing(h, h, 0);

          // insert solution to grid
          vtkNew<type_traits::vtk_array_t<T>> scalars;
          scalars->SetName("solution");
          scalars->SetNumberOfComponents(1);
          scalars->SetNumberOfTuples(n * n);

          for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
              {
                // vtk files are arranged in column-major fashion
                const vtkIdType idx = j * n + i;
                scalars->InsertValue(idx, u(i, j));
              }

          grid->GetPointData()->SetScalars(scalars);

          // write grid to file
          vtkNew<vtkStructuredPointsWriter> writer;
          writer->SetFileName(filename.c_str());
          writer->SetInputData(grid);
          writer->SetFileTypeToBinary();
          writer->Write();
        }
    }

  private:
    /// Jacobi rule to update the solution.
    T
    jacobi_update(const size_t             &i,
                  const size_t             &j,
                  const MPI::MatrixBase<T> &u_old,
                  const MPI::MatrixBase<T> &h_squared_f) const
    {
      return 0.25 * (u_old(i - 1, j) + u_old(i + 1, j) + u_old(i, j - 1) +
                     u_old(i, j + 1) + h_squared_f(i, j));
    }

    /**
     * @brief Solve Laplace problem sequentially
     *
     * @return The number of iterations needed to reach convergence.
     *
     * @note OpenMP number of threads is set to 1 to ensure a sequential
     * execution.
     */
    size_t
    solve_sequential()
    {
      std::cout << "\nSolving Laplace problem in sequential mode...\n";

      const int old_num_threads = omp_get_num_threads();
      omp_set_num_threads(1); // run sequentially (on 1 thread only)

      const T h_squared   = h * h;
      const T tol_squared = tol * tol;

      T      l2_error_squared = tol_squared + 1;
      size_t k                = 0;

      MPI::MatrixGlobal<T> u_old = u;

      while (k < max_iter && l2_error_squared > tol_squared)
        {
          u_old = u;

          for (size_t i = 1; i < n - 1; ++i)
            for (size_t j = 1; j < n - 1; ++j)
              u(i, j) = jacobi_update(i, j, u_old, h_squared_f);

          l2_error_squared = h_squared * u.frob_error_squared(u_old);
#ifndef NDEBUG
          std::cout << "Iteration " << k
                    << ", L2 error norm: " << sqrt(l2_error_squared) << "\n";
#endif
          ++k;
        }

      // restore old number of threads
      omp_set_num_threads(old_num_threads);
      return k;
    }

    /**
     * @brief Solve Laplace problem sequentially
     *
     * @return The number of iterations needed to reach convergence.
     *
     * This method scatters the global matrices (stored in the master rank only)
     * to the local matrices (stored in all ranks), printing a brief recap of
     * the memory allocation per rank. Then, Jacobi iterations are performed and
     * finally local matrices are gathered in the master rank.
     */
    size_t
    solve_parallel()
    {
      if (mpi_rank == 0)
        std::cout << "\nSolving Laplace problem in parallel mode...\n"
                  << "Scattering data among the ranks...\n";

      // scatter global matrix among all the ranks
      MPI::MatrixLocal<T> u_local(mpi_comm);
      MPI::MatrixLocal<T> h_squared_f_local(mpi_comm);
      u.scatter(u_local);
      h_squared_f.scatter(h_squared_f_local);
      const auto &[n_rows, n_cols] = u_local.size();

      if (mpi_rank == 0)
        std::cout << "Data scattered sucessfully!\n";

      print_local_allocation(n_rows * n_cols);

      // perform jacobi iterations
      const T h_squared     = h * h;
      const T tol_squared   = tol * tol;
      bool    has_converged = false;
      size_t  k             = 0;

      MPI::MatrixLocal<T> u_old = u_local;

      if (mpi_rank == 0)
        std::cout << "Starting Jacobi iterations...\n";

      while (k < max_iter && !has_converged)
        {
          u_old = u_local;

#pragma omp parallel for
          for (size_t i = 1; i < n_rows - 1; ++i)
            for (size_t j = 1; j < n_cols - 1; ++j)
              u_local(i, j) = jacobi_update(i, j, u_old, h_squared_f_local);

          u_local.exchange_ghost_entries();
          const T l2_error_squared =
            h_squared * u_local.frob_error_squared(u_old);

          const bool has_converged_locally = l2_error_squared < tol_squared;
          MPI_Allreduce(/*sendbuf=*/&has_converged_locally,
                        /*recvbuf=*/&has_converged,
                        /*count=*/1,
                        /*datatype=*/MPI_CXX_BOOL,
                        /*op=*/MPI_LAND,
                        /*comm=*/mpi_comm);

#ifndef NDEBUG
          const T l2_error_local = sqrt(l2_error_squared);
          T       l2_error_acc   = 0; // accumulator
          MPI_Reduce(/*sendbuf=*/&l2_error_local,
                     /*recvbuf=*/&l2_error_acc,
                     /*count=*/1,
                     /*datatype=*/type_traits::mpi_float_type_t<T>,
                     /*op=*/MPI_SUM,
                     /*root=*/0,
                     /*comm=*/mpi_comm);

          if (mpi_rank == 0)
            std::cout << "Iteration " << k
                      << ", L2 error norm (average over ranks): "
                      << l2_error_acc / mpi_size << "\n";
#endif
          ++k;
        }

      // gather data from all the ranks
      if (mpi_rank == 0)
        std::cout << "Gathering data from all the ranks...\n";

      u.gather(u_local);

      if (mpi_rank == 0)
        std::cout << "Data gathered successfully!\n";

      return k;
    }

    /// Gather and print nodes distribution (including ghost entries) among
    /// ranks.
    void
    print_local_allocation(const size_t &n_local_points) const
    {
      std::vector<size_t> n_points_per_rank;
      std::vector<int>    counts;
      std::vector<int>    displs;

      if (mpi_rank == 0)
        {
          n_points_per_rank.resize(mpi_size);
          counts.resize(mpi_size, 1);
          displs.resize(mpi_size);
          std::iota(displs.begin(), displs.end(), 0);
        }

      MPI_Gatherv(/*sendbuf=*/&n_local_points,
                  /*sendcount=*/1,
                  /*sendtype=*/type_traits::mpi_size_t,
                  /*recvbuf=*/n_points_per_rank.data(),
                  /*recvcounts=*/counts.data(),
                  /*displs=*/displs.data(),
                  /*recvtype=*/type_traits::mpi_size_t,
                  /*root=*/0,
                  /*comm=*/mpi_comm);

      if (mpi_rank == 0)
        {
          std::cout << "Points allocated per rank (including ghost entries):\n";

          for (int r = 0; r < mpi_size; ++r)
            std::cout << n_points_per_rank[r] << " points in rank " << r << "/"
                      << mpi_size << "\n";
        }
    }

    /// Square mesh vertices.
    const T left, right;
    /// Number of points per each side of the domain.
    const size_t n;
    /// Mesh spacing.
    const T h;
    /// Maximum number of jacobi iterations.
    const size_t max_iter;
    /// The tolerance to stop the jacobi iterations.
    const T tol;

    /// Points matrix.
    MPI::MatrixGlobal<point_type> points;
    /// Solution matrix.
    MPI::MatrixGlobal<T> u;
    /// Forcing term matrix - (h^2 * f) is precomputed to save computational
    /// resources when performing the jacobi iterations.
    MPI::MatrixGlobal<T> h_squared_f;

    /// MPI communicator.
    MPI_Comm mpi_comm;
    /// Number of total processes.
    int mpi_size;
    /// Rank number of the current process.
    int mpi_rank;
  };
} // namespace laplace

#endif