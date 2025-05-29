#ifndef LAPLACE_TYPE_TRAITS_HPP
#define LAPLACE_TYPE_TRAITS_HPP

#include <array>
#include <concepts>
#include <functional>
#include <limits>
#include <numbers>
#include <type_traits>

#include <mpi.h>

#include <vtkDoubleArray.h>
#include <vtkFloatArray.h>

namespace laplace::type_traits
{
  /// @brief Default tolerance.
  template <std::floating_point T>
  constexpr T default_tol = std::numeric_limits<T>::epsilon() * 1000;


  /// @brief @c nan value for the selected type.
  template <std::floating_point T>
  constexpr T nan = std::numeric_limits<T>::quiet_NaN();


  /// @brief @c pi (as @c constexpr ).
  template <std::floating_point T>
  constexpr T pi = std::numbers::pi_v<T>;


  /// @brief MPI floating point type to send data among ranks.
  template <std::floating_point T>
  struct mpi_float_type;

  /// @brief Specialization of the struct above for @c float .
  template <>
  struct mpi_float_type<float>
  {
    static inline const MPI_Datatype type = MPI_FLOAT;
  };

  /// @brief Specialization of the struct above for @c double .
  template <>
  struct mpi_float_type<double>
  {
    static inline const MPI_Datatype type = MPI_DOUBLE;
  };

  /// @brief Shorthand for mpi_float_type::type .
  template <std::floating_point T>
  inline const MPI_Datatype mpi_float_type_t = mpi_float_type<T>::type;


  /// @brief MPI size_t type.
  inline const MPI_Datatype mpi_size_t =
    (std::is_same_v<size_t, unsigned long long>) ? MPI_UNSIGNED_LONG_LONG :
    (std::is_same_v<size_t, unsigned long>)      ? MPI_UNSIGNED_LONG :
                                                   MPI_UNSIGNED;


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


  /// @brief Type used to declare 2D mesh points.
  template <std::floating_point T>
  using point_type = std::array<T, 2>;


  /// @brief Type used to declare functions manipulating 2D mesh points.
  template <std::floating_point T>
  using point_function_t = std::function<T(const point_type<T> &)>;


  /// @brief Concept to check functions manipulating 2D mesh points.
  template <typename Function, typename T>
  concept is_point_function =
    std::is_floating_point_v<T> &&
    std::convertible_to<std::invoke_result_t<Function, const point_type<T> &>,
                        T>;


  /// @brief Concept to check functions manipulating 2D mesh points by index.
  template <typename Function, typename T>
  concept is_index_function =
    std::is_floating_point_v<T> &&
    std::convertible_to<
      std::invoke_result_t<Function, const size_t &, const size_t &>,
      T>;
} // namespace laplace::type_traits

#endif