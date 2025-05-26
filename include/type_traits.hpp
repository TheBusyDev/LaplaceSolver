#ifndef LAPLACE_TYPE_TRAITS_HPP
#define LAPLACE_TYPE_TRAITS_HPP

#include <array>
#include <concepts>
#include <functional>
#include <mpi.h>
#include <vtkDoubleArray.h>
#include <vtkFloatArray.h>

namespace laplace::type_traits
{
  /// @brief MPI data type to be sent data between ranks.
  template <std::floating_point T>
  struct mpi_data_type
  {
    static inline const MPI_Datatype type = NULL;
  };

  /// @brief Specialization of the struct above for @c float .
  template <>
  struct mpi_data_type<float>
  {
    static inline const MPI_Datatype type = MPI_FLOAT;
  };

  /// @brief Specialization of the struct above for @c double .
  template <>
  struct mpi_data_type<double>
  {
    static inline const MPI_Datatype type = MPI_DOUBLE;
  };

  /// @brief Shorthand for mpi_data_type::type .
  template <std::floating_point T>
  inline const MPI_Datatype mpi_data_type_t = mpi_data_type<T>::type;


  /// @brief Select VTK array type based on template parameter.
  template <std::floating_point T>
  struct vtk_array;

  /// @brief Specialization of the struct above for @c float .
  template <>
  struct vtk_array<float>
  {
    using type = vtkFloatArray;
  };

  /// @brief Specialization of the struct above for @c double .
  template <>
  struct vtk_array<double>
  {
    using type = vtkDoubleArray;
  };

  /// @brief Shorthand for vtk_array::type .
  template <std::floating_point T>
  using vtk_array_t = vtk_array<T>::type;


  /// @brief Type used to define mesh points.
  template <std::floating_point T, size_t DIM>
  using point_type = std::array<T, DIM>;

  /// @brief Signature of functions used to manipulate mesh points.
  template <std::floating_point T, size_t DIM>
  using function_type = std::function<T(const point_type<T, DIM> &)>;
} // namespace laplace::type_traits

#endif