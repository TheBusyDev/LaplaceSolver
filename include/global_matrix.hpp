#ifndef LAPLACE_MPI_GLOBAL_MATRIX_HPP
#define LAPLACE_MPI_GLOBAL_MATRIX_HPP

#include <algorithm>
#include <cassert>
#include <numeric>

#include <mpi.h>

#include "base_matrix.hpp"
#include "local_matrix.hpp"

namespace laplace::MPI
{
  /**
   * @brief Global matrix class.
   *
   * This class generates a dense matrix in the master rank, which can be later
   * scattered among all the ranks using the GlobalMatrix::scatter method.
   * Finally, the local matrices from all the ranks can be gathered in this
   * global matrix by invoking the GlobalMatrix::gather method.
   */
  template <typename T>
  class GlobalMatrix : public BaseMatrix<T>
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
    GlobalMatrix(const size_t   &n_rows_,
                 const size_t   &n_cols_,
                 const T        &fill_in_value,
                 const MPI_Comm &mpi_comm_)
      : BaseMatrix<T>(mpi_comm_)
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
          std::fill(counts.begin() + remainder,
                    counts.end(),
                    quotient * n_cols_);

          displs.resize(this->mpi_size);
          std::partial_sum(counts.begin(),
                           counts.end() - 1,
                           displs.begin() + 1);
        }
    }

    /// Resize the local matrices and scatter entries among ranks.
    void
    scatter(LocalMatrix<T> &m_local) const
    {
      // resize local matrix
      m_local.resize(n_local_ghost_rows, this->n_cols);

      // scatter data among ranks
      MPI_Scatterv(/*sendbuf=*/this->values.data() + this->n_cols,
                   /*sendcounts=*/counts.data(),
                   /*displs=*/displs.data(),
                   /*sendtype=*/this->mpi_float_type,
                   /*recvbuf=*/m_local.values.data() + this->n_cols,
                   /*recvcount=*/n_local_rows * this->n_cols,
                   /*recvtype=*/this->mpi_float_type,
                   /*root=*/0,
                   /*comm=*/this->mpi_comm);

      setup_boundary_entries(m_local);
      m_local.exchange_ghost_entries();
    }

    /// Gather entries from all the ranks and free up memory in each rank.
    void
    gather(LocalMatrix<T> &m_local)
    {
      assert("Local and global matrix must store the same data type!" &&
             m_local.mpi_float_type == this->mpi_float_type);
      assert("Local and global matrices must have compatible size!" &&
             m_local.n_rows == n_local_ghost_rows &&
             m_local.n_cols == this->n_cols);

      MPI_Gatherv(/*sendbuf=*/m_local.values.data() + this->n_cols,
                  /*sendcount=*/n_local_rows * this->n_cols,
                  /*sendtype=*/this->mpi_float_type,
                  /*recvbuf=*/this->values.data() + this->n_cols,
                  /*recvcounts=*/counts.data(),
                  /*displs=*/displs.data(),
                  /*recvtype=*/this->mpi_float_type,
                  /*root=*/0,
                  /*comm=*/this->mpi_comm);

      // free up memory
      m_local.clear();
      assert("Capacity of local matrices must be null after cleanup!" &&
             m_local.values.capacity() == 0);
    }

  protected:
    /// Set up boundary entries for first and last ranks.
    void
    setup_boundary_entries(LocalMatrix<T> &m_local) const
    {
      if (this->mpi_rank == 0)
        {
          std::copy(this->values.begin(),
                    this->values.begin() + this->n_cols,
                    m_local.values.begin());

          MPI_Send(/*buf=*/this->values.data() +
                     ((this->n_rows - 1) * this->n_cols),
                   /*count=*/this->n_cols,
                   /*datatype=*/this->mpi_float_type,
                   /*dest=*/this->mpi_size - 1,
                   /*tag=*/0,
                   /*comm=*/this->mpi_comm);
        }
      else if (this->mpi_rank == this->mpi_size - 1)
        {
          MPI_Recv(/*buf=*/m_local.values.data() +
                     ((n_local_ghost_rows - 1) * this->n_cols),
                   /*count=*/this->n_cols,
                   /*datatype=*/this->mpi_float_type,
                   /*source=*/0,
                   /*tag=*/0,
                   /*comm=*/this->mpi_comm,
                   /*status=*/MPI_STATUS_IGNORE);
        }
    }

    /// The number of locally owned rows, without ghost entries.
    size_t n_local_rows;
    /// The number of locally owned rows, with ghost entries.
    size_t n_local_ghost_rows;

    /// Vector containing the number of elements per rank.
    std::vector<int> counts;
    /// Vector containing the displacements to scatter data among ranks.
    std::vector<int> displs;
  };
} // namespace laplace::MPI

#endif