#ifndef LAPLACE_UTILS_HPP
#define LAPLACE_UTILS_HPP

#include <chrono>
#include <concepts>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <utility>

#include <mpi.h>
#include <omp.h>

#include <GetPot>
#include <muParser.h>

#include "laplace_abstract.hpp"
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
   * @brief Class to parse mathematical expressions.
   *
   * This class provides a call operator to evaluate mathematical expressions
   * using muParser external library.
   */
  template <std::floating_point T>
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
          parser.DefineConst("pi", type_traits::pi<T>);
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


  /**
   * @brief Read and parse parameters from GetPot file.
   *
   * @param argc     The input arguments of @c main .
   * @param argv     The input arguments of @c main .
   * @param params   Laplace solver parameters.
   * @param u_ex     Exact solution, as a functor.
   * @param n_tests  Number of tests to be performed.
   * @param mpi_comm MPI communicator.
   *
   * @note @c GetPot parses input arguments, following @c -f option.
   * If the file specified by the user through @c -f argument is not found,
   * no change is applied to the parameters.
   */
  template <std::floating_point T>
  void
  parse_params(const int                        &argc,
               char                            **argv,
               LaplaceParams<T>                 &params,
               type_traits::point_function_t<T> &u_ex,
               unsigned                         &n_tests,
               const MPI_Comm                   &mpi_comm)
  {
    int mpi_rank;
    MPI_Comm_rank(mpi_comm, &mpi_rank);

    // check if user-defined file exists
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

    // exact solution, boundary conditions and forcing term, formatted as
    // strings
    std::string u_expr = "", g_expr = "", f_expr = "";

    // parse user-defined parameters from GetPot file
    GetPot datafile(filename);
    params.left     = datafile("left", params.left);
    params.right    = datafile("right", params.right);
    params.n        = datafile("n", params.n);
    params.max_iter = datafile("max_iter", params.max_iter);
    params.tol      = datafile("tol", params.tol);
    params.u0       = datafile("u0", params.u0);
    u_expr          = datafile("u_expr", u_expr);
    g_expr          = datafile("g_expr", g_expr);
    f_expr          = datafile("f_expr", f_expr);
    n_tests         = datafile("n_tests", n_tests);

    // initialize MuParserFun expressions
    if (!u_expr.empty())
      u_ex = MuParserFun<T>(u_expr);

    if (!g_expr.empty())
      params.g_fun = MuParserFun<T>(g_expr);

    if (!f_expr.empty())
      params.f_fun = MuParserFun<T>(f_expr);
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

        // write out header if the file did not exist before
        if (is_new_file)
          ofs
            << "\"n_cores\", \"n_threads\", \"n_points\", \"time[microsec]\", "
               "\"L2_error_norm\"\n";

        // write out performance information
        ofs << mpi_size << ", " << num_threads << ", " << n << ", "
            << elapsed_time << ", " << l2_error << "\n";

        ofs.close();
      }
  }
} // namespace laplace::utils

#endif