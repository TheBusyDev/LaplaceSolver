#ifndef LAPLACE_MPI_LOCAL_MATRIX_HPP
#define LAPLACE_MPI_LOCAL_MATRIX_HPP

#include <mpi.h>

#include "base_matrix.hpp"

namespace laplace::MPI
{
  template <typename T>
  class LocalMatrix : public BaseMatrix<T>
  {
  public:
    /// Use constructor from base class.
    using BaseMatrix<T>::BaseMatrix;

    /**
     * @brief Exchange ghost entries with partner ranks.
     *
     * This method exchanges ghost entries with adjacent ranks.
     *
     * @note This method is not supposed to exchange boundary values
     * (i.e. first and last row data from global matrix are not sent).
     */
    void
    exchange_ghost_entries()
    {
      // exchange ghost cells with previous rank
      if (this->mpi_rank != 0)
        {
          MPI_Sendrecv(/*sendbuf=*/this->values.data() + this->n_rows,
                       /*sendcount=*/this->n_cols,
                       /*sendtype=*/this->mpi_data_type,
                       /*dest=*/this->mpi_rank - 1,
                       /*sendtag=*/0,
                       /*recvbuf=*/this->values.data(),
                       /*recvcount=*/this->n_cols,
                       /*recvtype=*/this->mpi_data_type,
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
                       /*sendtype=*/this->mpi_data_type,
                       /*dest=*/this->mpi_rank + 1,
                       /*sendtag=*/0,
                       /*recvbuf=*/this->values.data() +
                         ((this->n_rows - 1) * this->n_cols),
                       /*recvcount=*/this->n_cols,
                       /*recvtype=*/this->mpi_data_type,
                       /*source=*/this->mpi_rank + 1,
                       /*recvtag=*/0,
                       /*comm=*/this->mpi_comm,
                       /*status=*/MPI_STATUS_IGNORE);
        }
    }
  };
} // namespace laplace::MPI

#endif