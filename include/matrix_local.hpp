#ifndef LAPLACE_MPI_MATRIX_LOCAL_HPP
#define LAPLACE_MPI_MATRIX_LOCAL_HPP

#include <mpi.h>

#include "matrix_base.hpp"

namespace laplace::MPI
{
  // Forward declaration.
  template <typename T>
  class MatrixGlobal;

  /**
   * @brief Local matrix class.
   *
   * This class is used to represent local matrices, which are generated after
   * the global matrix has been scattered among all the ranks.
   *
   * @note In order to initialize the local matrix correctly, refer to
   * MatrixGlobal::scatter method.
   */
  template <typename T>
  class MatrixLocal : public MatrixBase<T>
  {
  public:
    /// Use constructor from base class.
    using MatrixBase<T>::MatrixBase;

    /**
     * @brief Exchange ghost entries with other ranks.
     *
     * This method exchanges ghost entries with adjacent ranks.
     *
     * @note This method is not supposed to exchange boundary values
     * (i.e. first and last row data from global matrix are not received).
     */
    void
    exchange_ghost_entries();

  private:
    /// Define MatrixGlobal as a friend class, needed to scatter and gather
    /// data among ranks.
    friend class MatrixGlobal<T>;
  };


  /* --------------------------------------------------------------- *
   * --------------------------------------------------------------- *
   * ----------------------- IMPLEMENTATIONS ----------------------- *
   * --------------------------------------------------------------- *
   * --------------------------------------------------------------- */


  template <typename T>
  void
  MatrixLocal<T>::exchange_ghost_entries()
  {
    // exchange ghost cells with previous rank
    if (this->mpi_rank != 0)
      {
        MPI_Sendrecv(/*sendbuf=*/this->values.data() + this->n_cols,
                     /*sendcount=*/this->n_cols,
                     /*sendtype=*/type_traits::mpi_float_type_t<T>,
                     /*dest=*/this->mpi_rank - 1,
                     /*sendtag=*/0,
                     /*recvbuf=*/this->values.data(),
                     /*recvcount=*/this->n_cols,
                     /*recvtype=*/type_traits::mpi_float_type_t<T>,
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
                     /*sendtype=*/type_traits::mpi_float_type_t<T>,
                     /*dest=*/this->mpi_rank + 1,
                     /*sendtag=*/0,
                     /*recvbuf=*/this->values.data() +
                       ((this->n_rows - 1) * this->n_cols),
                     /*recvcount=*/this->n_cols,
                     /*recvtype=*/type_traits::mpi_float_type_t<T>,
                     /*source=*/this->mpi_rank + 1,
                     /*recvtag=*/0,
                     /*comm=*/this->mpi_comm,
                     /*status=*/MPI_STATUS_IGNORE);
      }
  }
} // namespace laplace::MPI

#endif