#ifndef LAPLACE_UTILS_HPP
#define LAPLACE_UTILS_HPP

#include <chrono>
#include <concepts>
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