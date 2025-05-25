#ifndef LAPLACE_UTILS_HPP
#define LAPLACE_UTILS_HPP

#include <iostream>
#include <string>

namespace laplace::utils
{
  /**
   * @brief Print message on master rank only.
   *
   * @param mpi_rank The current rank.
   * @param msg      The message.
   */
  inline void
  print(const int &mpi_rank, const std::string &msg)
  {
    if (mpi_rank == 0)
      std::cout << msg << std::endl;
  }
} // namespace laplace::utils

#endif