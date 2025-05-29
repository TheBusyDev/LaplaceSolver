#ifndef LAPLACE_MPI_MATRIX_GLOBAL_HPP
#define LAPLACE_MPI_MATRIX_GLOBAL_HPP

#include <algorithm>
#include <cassert>
#include <numeric>

#include <mpi.h>

#include "matrix_base.hpp"
#include "matrix_local.hpp"

namespace laplace::MPI
{
  /**
   * @brief Global matrix class.
   *
   * This class generates a dense matrix in the master rank, which can be later
   * scattered among all the ranks using the MatrixGlobal::scatter method.
   * Finally, the local matrices from all the ranks can be gathered in this
   * global matrix by invoking the MatrixGlobal::gather method.
   */
  template <typename T>
  class MatrixGlobal : public MatrixBase<T>
  {
  public:
    /**
     * @brief Constructor.
     *
     * @param n_rows_       The number of rows.
     * @param n_cols_       The number of columns.
     * @param fill_in_value The fill-in value.
     * @param mpi_comm_     MPI communicator.
     */
    MatrixGlobal(const size_t   &n_rows_,
                 const size_t   &n_cols_,
                 const T        &fill_in_value,
                 const MPI_Comm &mpi_comm_);

    /// Resize the local matrices and scatter entries among ranks.
    void
    scatter(MatrixLocal<T> &m_local) const;

    /// Gather entries from all the ranks and free up memory in each rank.
    void
    gather(MatrixLocal<T> &m_local);

  protected:
    /// Set up boundary entries for first and last ranks.
    void
    setup_boundary_entries(MatrixLocal<T> &m_local) const;

    /// The number of locally owned rows, without ghost entries.
    size_t n_local_rows;
    /// The number of locally owned rows, with ghost entries.
    size_t n_local_ghost_rows;

    /// Vector containing the number of elements per rank.
    std::vector<int> counts;
    /// Vector containing the displacements to scatter data among ranks.
    std::vector<int> displs;
  };


  /* --------------------------------------------------------------- *
   * --------------------------------------------------------------- *
   * ----------------------- IMPLEMENTATIONS ----------------------- *
   * --------------------------------------------------------------- *
   * --------------------------------------------------------------- */


  template <typename T>
  MatrixGlobal<T>::MatrixGlobal(const size_t   &n_rows_,
                                const size_t   &n_cols_,
                                const T        &fill_in_value,
                                const MPI_Comm &mpi_comm_)
    : MatrixBase<T>(mpi_comm_)
  {
    this->n_rows = n_rows_;
    this->n_cols = n_cols_;

    // exlude boundary rows from scattering among ranks, since they are
    // inactive
    const size_t quotient  = (n_rows_ - 2) / this->mpi_size;
    const int    remainder = (n_rows_ - 2) % this->mpi_size;

    n_local_rows = (this->mpi_rank < remainder) ? (quotient + 1) : quotient;
    // reserve 2 more rows for ghost entries
    n_local_ghost_rows = n_local_rows + 2;

    // initialize data on master rank only
    if (this->mpi_rank == 0)
      {
        // resize the underlying vector
        this->resize(n_rows_, n_cols_, fill_in_value);

        // fill counts and displacements to scatter data later
        counts.resize(this->mpi_size);
        std::fill(counts.begin(),
                  counts.begin() + remainder,
                  (quotient + 1) * n_cols_);
        std::fill(counts.begin() + remainder, counts.end(), quotient * n_cols_);

        displs.resize(this->mpi_size);
        std::partial_sum(counts.begin(), counts.end() - 1, displs.begin() + 1);
      }
  }


  template <typename T>
  void
  MatrixGlobal<T>::scatter(MatrixLocal<T> &m_local) const
  {
    // resize local matrix
    m_local.resize(n_local_ghost_rows, this->n_cols);

    // scatter data among ranks
    MPI_Scatterv(/*sendbuf=*/this->values.data() + this->n_cols,
                 /*sendcounts=*/counts.data(),
                 /*displs=*/displs.data(),
                 /*sendtype=*/type_traits::mpi_float_type_t<T>,
                 /*recvbuf=*/m_local.values.data() + this->n_cols,
                 /*recvcount=*/n_local_rows * this->n_cols,
                 /*recvtype=*/type_traits::mpi_float_type_t<T>,
                 /*root=*/0,
                 /*comm=*/this->mpi_comm);

    setup_boundary_entries(m_local);
    m_local.exchange_ghost_entries();
  }


  template <typename T>
  void
  MatrixGlobal<T>::gather(MatrixLocal<T> &m_local)
  {
    assert("Local and global matrices must have compatible size!" &&
           m_local.n_rows == n_local_ghost_rows &&
           m_local.n_cols == this->n_cols);

    // gather data from all the ranks
    MPI_Gatherv(/*sendbuf=*/m_local.values.data() + this->n_cols,
                /*sendcount=*/n_local_rows * this->n_cols,
                /*sendtype=*/type_traits::mpi_float_type_t<T>,
                /*recvbuf=*/this->values.data() + this->n_cols,
                /*recvcounts=*/counts.data(),
                /*displs=*/displs.data(),
                /*recvtype=*/type_traits::mpi_float_type_t<T>,
                /*root=*/0,
                /*comm=*/this->mpi_comm);

    // free up memory
    m_local.clear();
    assert("Capacity of local matrices must be null after cleanup!" &&
           m_local.values.capacity() == 0);
  }


  template <typename T>
  void
  MatrixGlobal<T>::setup_boundary_entries(MatrixLocal<T> &m_local) const
  {
    if (this->mpi_rank == 0)
      {
        // copy boundary entries to the master rank's local matrix
        std::copy(this->values.begin(),
                  this->values.begin() + this->n_cols,
                  m_local.values.begin());

        // send last row to the last rank
        MPI_Send(/*buf=*/this->values.data() +
                   ((this->n_rows - 1) * this->n_cols),
                 /*count=*/this->n_cols,
                 /*datatype=*/type_traits::mpi_float_type_t<T>,
                 /*dest=*/this->mpi_size - 1,
                 /*tag=*/0,
                 /*comm=*/this->mpi_comm);
      }
    else if (this->mpi_rank == this->mpi_size - 1)
      {
        // receive last row data from master rank
        MPI_Recv(/*buf=*/m_local.values.data() +
                   ((n_local_ghost_rows - 1) * this->n_cols),
                 /*count=*/this->n_cols,
                 /*datatype=*/type_traits::mpi_float_type_t<T>,
                 /*source=*/0,
                 /*tag=*/0,
                 /*comm=*/this->mpi_comm,
                 /*status=*/MPI_STATUS_IGNORE);
      }
  }
} // namespace laplace::MPI

#endif