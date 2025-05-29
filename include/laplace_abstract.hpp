#ifndef LAPLACE_LAPLACE_ABSTRACT_HPP
#define LAPLACE_LAPLACE_ABSTRACT_HPP

#include <cmath>
#include <concepts>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include <mpi.h>
#include <omp.h>

#include <vtkNew.h>
#include <vtkPointData.h>
#include <vtkStructuredPoints.h>
#include <vtkStructuredPointsWriter.h>

#include "matrix_global.hpp"
#include "type_traits.hpp"

namespace laplace
{
  /**
   * @brief Laplace parameters struct.
   *
   * This struct defines the parameters to be passed to LaplaceAbstract
   * constructor. These parameters are initialized with default values, however
   * they can be overwritten to customize the Laplace solver.
   */
  template <std::floating_point T>
  struct LaplaceParams
  {
    /// Type used to declare 2D mesh points.
    using point_type = type_traits::point_type<T>;
    /// Type used to declare functions manipulating 2D mesh points.
    using point_function_t = type_traits::point_function_t<T>;
    /// Pi.
    static constexpr T pi = type_traits::pi<T>;

    /// The left side of the square domain.
    T left = 0.0;
    /// The right side of the square domain.
    T right = 1.0;
    /// The number of points for each side of the domain.
    size_t n = 11;
    /// The maximum iterations of the Jacobi solver.
    size_t max_iter = 1000;
    /// The tolerance to stop Jacobi iterations.
    T tol = type_traits::default_tol<T>;
    /// The uniform initial guess to initialize the solution.
    T u0 = 0.0;

    /// The exact solution, as a functor.
    point_function_t u_fun = [](const point_type &p) {
      return std::sin(2 * pi * p[0]) * std::sin(2 * pi * p[1]);
    };
    /// The boundary conditions, as a functor.
    point_function_t g_fun = [](const point_type & /*p*/) { return 0.0; };
    /// The forcing term, as a functor.
    point_function_t f_fun = [](const point_type &p) {
      return 8 * pi * pi * std::sin(2 * pi * p[0]) * std::sin(2 * pi * p[1]);
    };
  };

  /**
   * @brief Laplace solver abstract class.
   *
   * This class set up and solve a Laplace problem using Jacobi method on a
   * square domain. The domain extrema, mesh discretization, boundary conditions
   * and forcing term are specified by the user in the class constructor.
   */
  template <std::floating_point T>
  class LaplaceAbstract
  {
  public:
    /// Type used to declare 2D mesh points.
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
    LaplaceAbstract(const T        &left_,
                    const T        &right_,
                    const size_t   &n_,
                    const size_t   &max_iter_,
                    const T        &tol_,
                    const T        &u0,
                    const Function &g_fun,
                    const Function &f_fun,
                    const MPI_Comm &mpi_comm_);

    /// Constructor, with LaplaceParams as input argument.
    LaplaceAbstract(const LaplaceParams<T> &params, const MPI_Comm &mpi_comm)
      : LaplaceAbstract(params.left,
                        params.right,
                        params.n,
                        params.max_iter,
                        params.tol,
                        params.u0,
                        params.g_fun,
                        params.f_fun,
                        mpi_comm)
    {}

    /**
     * @brief Solve Laplace problem using Jacobi iterations.
     *
     * This method is purely virtual and needs to be overridden by each class
     * inherithing from LaplaceAbstract . It will be used to solve Laplace
     * problem either in sequential or parallel mode.
     */
    virtual void
    solve() = 0;

    /// Clone this object and return a @c std::unique_ptr . This method is
    /// purely virtual.
    virtual std::unique_ptr<LaplaceAbstract<T>>
    clone() const = 0;

    /// Compute L2 error norm w.r.t. exact solution.
    /// Return @c nan when it is not invoked by the master rank.
    template <typename Function>
      requires type_traits::is_point_function<Function, T>
    T
    l2_error(const Function &u_ex) const;

    /// Write mesh and solution to csv file.
    void
    write_csv(std::string filename) const;

    /// Write mesh (as @c vtkStructuredPoints ) and solution to vtk file.
    void
    write_vtk(std::string filename) const;

    /// Return a constant reference to the solution.
    const MPI::MatrixGlobal<T> &
    get_solution() const
    {
      return u;
    }

  protected:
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


  /* --------------------------------------------------------------- *
   * --------------------------------------------------------------- *
   * ----------------------- IMPLEMENTATIONS ----------------------- *
   * --------------------------------------------------------------- *
   * --------------------------------------------------------------- */


  template <std::floating_point T>
  template <typename Function>
    requires type_traits::is_point_function<Function, T>
  LaplaceAbstract<T>::LaplaceAbstract(const T        &left_,
                                      const T        &right_,
                                      const size_t   &n_,
                                      const size_t   &max_iter_,
                                      const T        &tol_,
                                      const T        &u0,
                                      const Function &g_fun,
                                      const Function &f_fun,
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
        // initialize point and forcing term matrices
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


  template <std::floating_point T>
  template <typename Function>
    requires type_traits::is_point_function<Function, T>
  T
  LaplaceAbstract<T>::l2_error(const Function &u_ex) const
  {
    if (mpi_rank == 0)
      {
        auto u_ex_pt = [&, u_ex](const size_t &i, const size_t &j) {
          return u_ex(points(i, j));
        };

        // compute L2 error norm as: Frobenius error * mesh spacing
        return h * u.frob_error(u_ex_pt);
      }
    else
      {
        // return nan in non-master ranks
        return type_traits::nan<T>;
      }
  }


  template <std::floating_point T>
  void
  LaplaceAbstract<T>::write_csv(std::string filename) const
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

        // write out header
        ofs << "\"point_x\", \"point_y\", \"solution\"\n";

        // write out point coordinates and solution
        for (size_t i = 0; i < n; ++i)
          for (size_t j = 0; j < n; ++j)
            {
              const point_type &p = points(i, j);
              ofs << p[0] << ", " << p[1] << ", " << u(i, j) << "\n";
            }

        ofs.close();
      }
  }


  template <std::floating_point T>
  void
  LaplaceAbstract<T>::write_vtk(std::string filename) const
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
} // namespace laplace

#endif