#ifndef LAPLACE_MPI_LOCAL_MATRIX_HPP
#define LAPLACE_MPI_LOCAL_MATRIX_HPP

#include <mpi.h>

#include "base_matrix.hpp"

namespace laplace::MPI
{
  // Forward declaration.
  template <typename T>
  class GlobalMatrix;

  /**
   * @brief Local matrix class.
   *
   * This class is used to represent local matrices, which are generated after
   * the global matrix has been scattered among all the ranks.
   *
   * @note In order to initialize the local matrix correctly, refer to
   * GlobalMatrix::scatter method.
   */
  template <typename T>
  class LocalMatrix : public BaseMatrix<T>
  {
  public:
    /// Use constructor from base class.
    using BaseMatrix<T>::BaseMatrix;

    /**
     * @brief Exchange ghost entries with other ranks.
     *
     * This method exchanges ghost entries with adjacent ranks.
     *
     * @note This method is not supposed to exchange boundary values
     * (i.e. first and last row data from global matrix are not received).
     */
    void
    exchange_ghost_entries()
    {
      // exchange ghost cells with previous rank
      if (this->mpi_rank != 0)
        {
          MPI_Sendrecv(/*sendbuf=*/this->values.data() + this->n_cols,
                       /*sendcount=*/this->n_cols,
                       /*sendtype=*/this->mpi_float_type,
                       /*dest=*/this->mpi_rank - 1,
                       /*sendtag=*/0,
                       /*recvbuf=*/this->values.data(),
                       /*recvcount=*/this->n_cols,
                       /*recvtype=*/this->mpi_float_type,
                       /*source=*/this->mpi_rank - 1,
                       /*recvtag=*/0,
                       /*comm=*/this->mpi_comm,
                       /*status=*/MPI_STATUS_IGNORE);
        }

      // exchange ghost cells with next rank
      if (this->mpi_rank != this->mpi_size - 1)
        {
          MPI_Sendrecv(/*sendbuf=*/this->values.data() +
                         ((this->n_rows - 2) * this->n_cols),
                       /*sendcount=*/this->n_cols,
                       /*sendtype=*/this->mpi_float_type,
                       /*dest=*/this->mpi_rank + 1,
                       /*sendtag=*/0,
                       /*recvbuf=*/this->values.data() +
                         ((this->n_rows - 1) * this->n_cols),
                       /*recvcount=*/this->n_cols,
                       /*recvtype=*/this->mpi_float_type,
                       /*source=*/this->mpi_rank + 1,
                       /*recvtag=*/0,
                       /*comm=*/this->mpi_comm,
                       /*status=*/MPI_STATUS_IGNORE);
        }
    }

  private:
    /// Define GlobalMatrix as a friend class, needed to scatter and gather
    /// data among ranks.
    friend class GlobalMatrix<T>;
  };
} // namespace laplace::MPI

#endif