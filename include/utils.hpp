#ifndef LAPLACE_UTILS_HPP
#define LAPLACE_UTILS_HPP

#include <chrono>
#include <concepts>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numbers>
#include <string>
#include <utility>

#include <mpi.h>
#include <omp.h>

#include <GetPot>
#include <muParser.h>

#include "type_traits.hpp"

namespace laplace::utils
{
  /**
   * @brief Take timing of given input function (in microseconds).
   *
   * @param fun  The function to be executed.
   * @param args The input arguments.
   *
   * Return the elapsed time in microseconds.
   */
  template <typename Function, typename... Args>
    requires std::invocable<Function, Args...>
  double
  chrono(const Function &fun, Args &&...args)
  {
    using namespace std::chrono;
    using clock      = high_resolution_clock;
    using time_point = high_resolution_clock::time_point;
    using microsec   = microseconds;

    // invoke fun and measure timing
    const time_point start_time = clock::now();
    fun(std::forward<Args>(args)...);
    const time_point end_time = clock::now();
    // convert into microseconds
    const auto elapsed_time = duration_cast<microsec>(end_time - start_time);
    return elapsed_time.count();
  }


  /**
   * @brief Read and parse parameters from GetPot file.
   *
   * @param argc     The input arguments of @c main .
   * @param argv     The input arguments of @c main .
   * @param left     The left side of the square domain.
   * @param right    The right side of the square domain.
   * @param n        The number of points for each side of the domain.
   * @param max_iter The maximum iterations of the Jacobi solver.
   * @param tol      The tolerance to stop Jacobi iterations.
   * @param u0       The uniform initial guess to initialize the solution.
   * @param u_expr   The exact solution, formatted as a string.
   * @param g_expr   The boundary conditions, formatted as a string.
   * @param f_expr   The forcing term, formatted as a string.
   * @param mpi_comm MPI communicator.
   *
   * @note @c GetPot parses input arguments, following @c -f option.
   * If the file specified by the user through @c -f argument is not found,
   * then default parameters will be used.
   */
  template <std::floating_point T>
  void
  parse_params(const int      &argc,
               char          **argv,
               T              &left,
               T              &right,
               size_t         &n,
               size_t         &max_iter,
               T              &tol,
               T              &u0,
               std::string    &u_expr,
               std::string    &g_expr,
               std::string    &f_expr,
               const MPI_Comm &mpi_comm)
  {
    int mpi_rank;
    MPI_Comm_rank(mpi_comm, &mpi_rank);

    // default parameters
    left     = 0.0;  // left side of square domain
    right    = 1.0;  // right side of square domain
    n        = 11;   // number of points for each side of the domain
    max_iter = 1000; // maximum jacobi iterations
    tol      = type_traits::default_tol<T>; // tolerance
    u0       = 0.0;                         // initial guess

    // exact solution, boundary conditions and forcing term
    u_expr = "sin(2 * pi * x) * sin(2 * pi * y)";
    g_expr = "0";
    f_expr = "8 * pi * pi * sin(2 * pi * x) * sin(2 * pi *y)";

    // parse data from file
    GetPot            command_line(argc, argv);
    const std::string filename = command_line.follow("", 2, "-f", "--file");

    if (!std::filesystem::exists(filename))
      {
        if (mpi_rank == 0)
          {
            if (!filename.empty())
              std::cerr << "ERROR: " << filename << " not found!\n";

            std::cout << "Using default parameters...\n";
          }

        return;
      }

    GetPot datafile(filename);
    left     = datafile("left", left);
    right    = datafile("right", right);
    n        = datafile("n", n);
    max_iter = datafile("max_iter", max_iter);
    tol      = datafile("tol", tol);
    u0       = datafile("u0", u0);
    u_expr   = datafile("u_expr", u_expr);
    g_expr   = datafile("g_expr", g_expr);
    f_expr   = datafile("f_expr", f_expr);
  }


  /**
   * @brief Write performance data to the specified csv file.
   *
   * @param filename     The csv file.
   * @param n            The number of points for each side of the domain.
   * @param elapsed_time The elapsed time to solve the Laplace problem.
   * @param l2_error     The L2 error norm w.r.t. the exact solution.
   * @param mpi_comm     MPI communicator.
   *
   * @c filename will be written with the following data:
   * number of cores, number of threads, number of points, elapsed time and
   * L2 error norm.
   *
   * @note If @c filename does not exist, then it will be created and a header
   * will be printed out.
   */
  template <std::floating_point T>
  void
  write_performance(std::string     filename,
                    const size_t   &n,
                    const double   &elapsed_time,
                    const T        &l2_error,
                    const MPI_Comm &mpi_comm)
  {
    int mpi_size, mpi_rank, num_threads;
    MPI_Comm_size(mpi_comm, &mpi_size);
    MPI_Comm_rank(mpi_comm, &mpi_rank);

#pragma omp parallel master
    num_threads = omp_get_num_threads();

    if (mpi_rank == 0)
      {
        if (!filename.ends_with(".csv"))
          filename += ".csv";

        std::cout << "Writing performance data to " << filename << "...\n";

        const bool    is_new_file = !std::filesystem::exists(filename);
        std::ofstream ofs(filename, std::ios_base::app);

        if (!ofs)
          {
            std::cerr << "ERROR: cannot open " << filename << "!\n";
            return;
          }

        // print header
        if (is_new_file)
          ofs
            << "\"n_cores\", \"n_threads\", \"n_points\", \"time[microsec]\", "
               "\"L2_error_norm\"\n";

        // print performance information
        ofs << mpi_size << ", " << num_threads << ", " << n << ", "
            << elapsed_time << ", " << l2_error << "\n";

        ofs.close();
      }
  }


  /**
   * @brief Class to parse mathematical expressions.
   *
   * This class provides a call operator to evaluate mathematical expressions
   * using muParser external library.
   */
  class MuParserFun
  {
  public:
    /// Constructor - set mathematical expression.
    MuParserFun(const std::string &expression)
    {
      initialize(expression);
    }

    /// Copy constructor.
    MuParserFun(const MuParserFun &other)
      : x(other.x)
      , y(other.y)
    {
      initialize(other.parser.GetExpr());
    }

    /// Return expression evaluated at point {x,y}.
    template <std::floating_point T>
    T
    operator()(const T &x_, const T &y_) const
    {
      x = static_cast<mu::value_type>(x_);
      y = static_cast<mu::value_type>(y_);

      try
        {
          return static_cast<T>(parser.Eval());
        }
      catch (const mu::Parser::exception_type &e)
        {
          std::cerr << e.GetMsg() << std::endl;
          return type_traits::nan<T>;
        }
    }

    /// Return expression evaluated at point p.
    template <std::floating_point T>
    T
    operator()(const type_traits::point_type<T> &p) const
    {
      return (*this)(p[0], p[1]);
    }

  private:
    /// Initialize mu::Parser object .
    void
    initialize(const std::string &expression)
    {
      try
        {
          parser.DefineVar("x", &x);
          parser.DefineVar("y", &y);
          parser.DefineConst("pi", std::numbers::pi_v<mu::value_type>);
          parser.SetExpr(expression);
        }
      catch (const mu::Parser::exception_type &e)
        {
          std::cerr << e.GetMsg() << std::endl;
        }
    }

    /// x and y variables, used to evaluate the expression.
    mutable mu::value_type x, y;
    /// mu::Parser object.
    mu::Parser parser;
  };
} // namespace laplace::utils

#endif