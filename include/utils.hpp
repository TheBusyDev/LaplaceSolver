#ifndef LAPLACE_UTILS_HPP
#define LAPLACE_UTILS_HPP

#include <chrono>
#include <utility>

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
  };

} // namespace laplace::utils

#endif