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
  chrono(Function fun, Args &&...args)
  {
    using namespace std::chrono;
    using clock      = high_resolution_clock;
    using time_point = high_resolution_clock::time_point;
    using microsec   = microseconds;

    // invoke fun and measure timing
    time_point start_time = clock::now();
    fun(std::forward<Args>(args)...);
    time_point end_time = clock::now();
    // convert into microseconds
    auto elapsed_time = duration_cast<microsec>(end_time - start_time);
    return elapsed_time.count();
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
   * number of cores, number of points, elapsed time and L2 error norm.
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
    int mpi_size, mpi_rank;
    MPI_Comm_size(mpi_comm, &mpi_size);
    MPI_Comm_rank(mpi_comm, &mpi_rank);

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
          ofs << "\"n_cores\", \"n_points\", \"time[microsec]\", "
                 "\"L2_error_norm\"\n";

        // print performance information
        ofs << mpi_size << ", " << n << ", " << elapsed_time << ", " << l2_error
            << "\n";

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
    mu::value_type
    operator()(const mu::value_type &x_, const mu::value_type &y_)
    {
      x = x_;
      y = y_;

      try
        {
          return parser.Eval();
        }
      catch (const mu::Parser::exception_type &e)
        {
          std::cerr << e.GetMsg() << std::endl;
          return type_traits::nan<mu::value_type>;
        }
    }

    /// Return expression evaluated at point p (point components are casted
    /// into @c mu::value_type before evaluation).
    template <std::floating_point T>
    mu::value_type
    operator()(const type_traits::point_type<T> &p)
    {
      return (*this)(static_cast<mu::value_type>(p[0]),
                     static_cast<mu::value_type>(p[1]));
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
    mu::value_type x, y;
    /// mu::Parser object.
    mu::Parser parser;
  };
} // namespace laplace::utils

#endif