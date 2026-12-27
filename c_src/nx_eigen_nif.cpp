#include <Eigen/Dense>
#include <complex>
#include <fine.hpp>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "nx_eigen_fft.h"

// erl_int_sizes_config.h is generated per architecture, and erl_drv_nif.h picks
// the 64-bit integer typedefs from it: `SIZEOF_LONG == 8` makes ErlNifUInt64 an
// `unsigned long`. Building against a 64-bit host's headers while targeting a
// 32-bit ABI therefore leaves enif_get_uint64 writing 32 bits into a 64-bit
// slot — the NIF loads, terms and atoms decode, and only 64-bit integers come
// back with a garbage upper word. Nothing about the resulting binary looks
// wrong, so catch the mismatch here instead.
static_assert(sizeof(long) == SIZEOF_LONG,
              "erl_int_sizes_config.h disagrees with the target ABI about "
              "sizeof(long): ERTS_INCLUDE_DIR is probably the build host's "
              "rather than the target's.");
static_assert(sizeof(void *) == SIZEOF_VOID_P,
              "erl_int_sizes_config.h disagrees with the target ABI about "
              "sizeof(void *): ERTS_INCLUDE_DIR is probably the build host's "
              "rather than the target's.");
static_assert(sizeof(long long) == SIZEOF_LONG_LONG,
              "erl_int_sizes_config.h disagrees with the target ABI about "
              "sizeof(long long): ERTS_INCLUDE_DIR is probably the build host's "
              "rather than the target's.");

// Supported scalar types for EigenTensor
enum class ScalarType {
  U8,
  U16,
  U32,
  U64,
  S8,
  S16,
  S32,
  S64,
  F32,
  F64,
  C64,
  C128
};

// Map to decoder for ScalarType
template <> struct fine::Decoder<ScalarType> {
  static ScalarType decode(ErlNifEnv *env, const ERL_NIF_TERM &term) {
    auto tuple = fine::decode<std::tuple<fine::Atom, uint64_t>>(env, term);
    auto type_atom = std::get<0>(tuple);
    auto precision = std::get<1>(tuple);

    if (type_atom == "u") {
      switch (precision) {
      case 8:
        return ScalarType::U8;
      case 16:
        return ScalarType::U16;
      case 32:
        return ScalarType::U32;
      case 64:
        return ScalarType::U64;
      }
    } else if (type_atom == "s") {
      switch (precision) {
      case 8:
        return ScalarType::S8;
      case 16:
        return ScalarType::S16;
      case 32:
        return ScalarType::S32;
      case 64:
        return ScalarType::S64;
      }
    } else if (type_atom == "f") {
      switch (precision) {
      case 32:
        return ScalarType::F32;
      case 64:
        return ScalarType::F64;
      }
    } else if (type_atom == "c") {
      switch (precision) {
      case 64:
        return ScalarType::C64;
      case 128:
        return ScalarType::C128;
      }
    }

    throw std::runtime_error("Unsupported Nx type for NxEigen: " +
                             type_atom.to_string() + std::to_string(precision));
  }
};

template <typename Scalar>
using FlatArray = Eigen::Array<Scalar, Eigen::Dynamic, 1>;

// We wrap the Eigen matrix in a variant to support multiple types
struct EigenTensor {
  using Storage =
      std::variant<FlatArray<uint8_t>, FlatArray<uint16_t>, FlatArray<uint32_t>,
                   FlatArray<uint64_t>, FlatArray<int8_t>, FlatArray<int16_t>,
                   FlatArray<int32_t>, FlatArray<int64_t>, FlatArray<float>,
                   FlatArray<double>, FlatArray<std::complex<float>>,
                   FlatArray<std::complex<double>>>;

  // Ops allocate a new array. Reshape shares this pointer and keeps its own shape.
  std::shared_ptr<Storage> storage{std::make_shared<Storage>()};
  std::vector<int64_t> shape;

  Storage &data() { return *storage; }
};

FINE_RESOURCE(EigenTensor);

fine::ResourcePtr<EigenTensor> from_binary_nif(ErlNifEnv *env,
                                               ErlNifBinary binary,
                                               ScalarType type,
                                               std::vector<int64_t> shape) {
  auto tensor = fine::make_resource<EigenTensor>();
  tensor->shape = shape;

  // Validate shape dimensions
  for (auto dim : shape) {
    if (dim < 0) {
      throw std::runtime_error("Shape dimensions must be non-negative, got: " +
                               std::to_string(dim));
    }
  }

  // Calculate total elements with overflow checking
  size_t num_elements = 1;
  for (auto dim : shape) {
    // Check for overflow before multiplication
    if (dim > 0 && num_elements > SIZE_MAX / dim) {
      throw std::runtime_error("Shape dimensions overflow: tensor too large");
    }
    num_elements *= dim;
  }

  // Check if num_elements fits in Eigen::Index (signed long)
  if (num_elements >
      static_cast<size_t>(std::numeric_limits<Eigen::Index>::max())) {
    throw std::runtime_error("Tensor size exceeds maximum: " +
                             std::to_string(num_elements));
  }

  auto init_array = [&](auto scalar_ptr) {
    using Scalar = std::decay_t<decltype(*scalar_ptr)>;
    auto &arr = tensor->data().emplace<FlatArray<Scalar>>();
    arr.resize(num_elements);

    if (binary.size != num_elements * sizeof(Scalar)) {
      throw std::runtime_error("Binary size mismatch");
    }
    std::memcpy(arr.data(), binary.data, binary.size);
  };

  switch (type) {
  case ScalarType::U8:
    init_array((uint8_t *)nullptr);
    break;
  case ScalarType::U16:
    init_array((uint16_t *)nullptr);
    break;
  case ScalarType::U32:
    init_array((uint32_t *)nullptr);
    break;
  case ScalarType::U64:
    init_array((uint64_t *)nullptr);
    break;
  case ScalarType::S8:
    init_array((int8_t *)nullptr);
    break;
  case ScalarType::S16:
    init_array((int16_t *)nullptr);
    break;
  case ScalarType::S32:
    init_array((int32_t *)nullptr);
    break;
  case ScalarType::S64:
    init_array((int64_t *)nullptr);
    break;
  case ScalarType::F32:
    init_array((float *)nullptr);
    break;
  case ScalarType::F64:
    init_array((double *)nullptr);
    break;
  case ScalarType::C64:
    init_array((std::complex<float> *)nullptr);
    break;
  case ScalarType::C128:
    init_array((std::complex<double> *)nullptr);
    break;
  }

  return tensor;
}
FINE_NIF(from_binary_nif, 0);

// A plain float to integer cast is undefined for NaN and out of range values,
// and x86 and ARM differ. As in Nx.BinaryBackend, infinities saturate and finite
// values are truncated and keep their low bits.
template <typename Int> Int float_to_int(double x) {
  if (std::isnan(x))
    return 0;
  if (std::isinf(x))
    return x > 0 ? std::numeric_limits<Int>::max()
                 : std::numeric_limits<Int>::min();
  const double low = std::fmod(std::trunc(x), 18446744073709551616.0);
  const uint64_t bits = static_cast<uint64_t>(std::abs(low));
  return static_cast<Int>(low < 0 ? 0 - bits : bits);
}

template <typename NewScalar, typename Arr>
void cast_and_assign(FlatArray<NewScalar> &res, const Arr &src) {
  using OldScalar = typename Arr::Scalar;
  if constexpr (Eigen::NumTraits<OldScalar>::IsComplex &&
                !Eigen::NumTraits<NewScalar>::IsComplex) {
    cast_and_assign<NewScalar>(res, src.real().eval());
  } else if constexpr (std::is_floating_point_v<OldScalar> &&
                       std::is_integral_v<NewScalar>) {
    res = src.unaryExpr(
        [](OldScalar x) { return float_to_int<NewScalar>(x); });
  } else {
    res = src.template cast<NewScalar>();
  }
}

fine::ResourcePtr<EigenTensor>
as_type_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
            ScalarType type) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;

  auto cast_to = [&](auto scalar_ptr) {
    using NewScalar = std::decay_t<decltype(*scalar_ptr)>;
    std::visit(
        [&](auto &arr) {
          auto &res_arr = result->data().emplace<FlatArray<NewScalar>>();
          cast_and_assign<NewScalar>(res_arr, arr);
        },
        tensor->data());
  };

  switch (type) {
  case ScalarType::U8:
    cast_to((uint8_t *)nullptr);
    break;
  case ScalarType::U16:
    cast_to((uint16_t *)nullptr);
    break;
  case ScalarType::U32:
    cast_to((uint32_t *)nullptr);
    break;
  case ScalarType::U64:
    cast_to((uint64_t *)nullptr);
    break;
  case ScalarType::S8:
    cast_to((int8_t *)nullptr);
    break;
  case ScalarType::S16:
    cast_to((int16_t *)nullptr);
    break;
  case ScalarType::S32:
    cast_to((int32_t *)nullptr);
    break;
  case ScalarType::S64:
    cast_to((int64_t *)nullptr);
    break;
  case ScalarType::F32:
    cast_to((float *)nullptr);
    break;
  case ScalarType::F64:
    cast_to((double *)nullptr);
    break;
  case ScalarType::C64:
    cast_to((std::complex<float> *)nullptr);
    break;
  case ScalarType::C128:
    cast_to((std::complex<double> *)nullptr);
    break;
  }

  return result;
}
FINE_NIF(as_type_nif, 0);

// Helper class to represent :infinity atom for limit
struct BinaryLimit {
  size_t value;
  bool is_infinity;

  BinaryLimit() : value(0), is_infinity(true) {}
  BinaryLimit(size_t v) : value(v), is_infinity(false) {}
};

// Fine decoder for BinaryLimit
template <> struct fine::Decoder<BinaryLimit> {
  static BinaryLimit decode(ErlNifEnv *env, const ERL_NIF_TERM &term) {
    // Try to decode as integer
    long limit_val;
    if (enif_get_long(env, term, &limit_val)) {
      return BinaryLimit(static_cast<size_t>(limit_val));
    }

    // Try to decode as atom :infinity
    char atom_buf[16];
    if (enif_get_atom(env, term, atom_buf, sizeof(atom_buf), ERL_NIF_LATIN1) >
        0) {
      if (std::string(atom_buf) == "infinity") {
        return BinaryLimit();
      }
    }

    throw std::runtime_error("Limit must be an integer or :infinity");
  }
};

ErlNifBinary to_binary_nif(ErlNifEnv *env,
                           fine::ResourcePtr<EigenTensor> tensor,
                           BinaryLimit limit) {
  return std::visit(
      [&](auto &arr) {
        ErlNifBinary binary;
        using Scalar = typename std::decay_t<decltype(arr)>::Scalar;
        size_t scalar_size = sizeof(Scalar);

        // Determine how many elements to include
        size_t num_elements = arr.size();
        if (!limit.is_infinity && limit.value < num_elements) {
          num_elements = limit.value;
        }

        size_t byte_size = num_elements * scalar_size;
        if (!enif_alloc_binary(byte_size, &binary)) {
          throw std::runtime_error("Failed to allocate binary");
        }
        std::memcpy(binary.data, arr.data(), byte_size);
        return binary;
      },
      tensor->data());
}
FINE_NIF(to_binary_nif, 0);

// --- Safe Helpers for Complex-Sensitive Ops ---

// Eigen's min drops or keeps a NaN depending on whether it vectorizes.
template <typename T> auto safe_min(const T &a, const T &b) {
  using Scalar = typename T::Scalar;
  if constexpr (Eigen::NumTraits<Scalar>::IsComplex)
    return a;
  else
    return a.binaryExpr(b, [](Scalar x, Scalar y) {
      if (std::isnan(x))
        return x;
      return (std::isnan(y) || y < x) ? y : x;
    });
}

// Eigen's max drops or keeps a NaN depending on whether it vectorizes.
template <typename T> auto safe_max(const T &a, const T &b) {
  using Scalar = typename T::Scalar;
  if constexpr (Eigen::NumTraits<Scalar>::IsComplex)
    return a;
  else
    return a.binaryExpr(b, [](Scalar x, Scalar y) {
      if (std::isnan(x))
        return x;
      return (std::isnan(y) || x < y) ? y : x;
    });
}

template <typename T> auto safe_atan2(const T &y, const T &x) {
  using Scalar = typename T::Scalar;
  if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
    throw std::runtime_error("atan2 not supported for complex types");
  } else {
    return y.binaryExpr(x, [](Scalar a, Scalar b) {
      return static_cast<Scalar>(std::atan2(a, b));
    });
  }
}

template <typename T> auto safe_ceil(const T &a) {
  if constexpr (Eigen::NumTraits<typename T::Scalar>::IsComplex)
    return a;
  else
    return a.ceil();
}

template <typename T> auto safe_floor(const T &a) {
  if constexpr (Eigen::NumTraits<typename T::Scalar>::IsComplex)
    return a;
  else
    return a.floor();
}

template <typename T> auto safe_round(const T &a) {
  if constexpr (Eigen::NumTraits<typename T::Scalar>::IsComplex)
    return a;
  else
    return a.round();
}

// Comparison Helpers - returning FlatArray<uint8_t>
template <typename T> FlatArray<uint8_t> safe_eq(const T &a, const T &b) {
  return (a == b).template cast<uint8_t>();
}

template <typename T> FlatArray<uint8_t> safe_neq(const T &a, const T &b) {
  return (a != b).template cast<uint8_t>();
}

template <typename T> FlatArray<uint8_t> safe_gt(const T &a, const T &b) {
  if constexpr (Eigen::NumTraits<typename T::Scalar>::IsComplex) {
    throw std::runtime_error("Ordered comparison not supported for complex");
    return FlatArray<uint8_t>();
  } else {
    return (a > b).template cast<uint8_t>();
  }
}

template <typename T> FlatArray<uint8_t> safe_lt(const T &a, const T &b) {
  if constexpr (Eigen::NumTraits<typename T::Scalar>::IsComplex) {
    throw std::runtime_error("Ordered comparison not supported for complex");
    return FlatArray<uint8_t>();
  } else {
    return (a < b).template cast<uint8_t>();
  }
}

template <typename T> FlatArray<uint8_t> safe_ge(const T &a, const T &b) {
  if constexpr (Eigen::NumTraits<typename T::Scalar>::IsComplex) {
    throw std::runtime_error("Ordered comparison not supported for complex");
    return FlatArray<uint8_t>();
  } else {
    return (a >= b).template cast<uint8_t>();
  }
}

template <typename T> FlatArray<uint8_t> safe_le(const T &a, const T &b) {
  if constexpr (Eigen::NumTraits<typename T::Scalar>::IsComplex) {
    throw std::runtime_error("Ordered comparison not supported for complex");
    return FlatArray<uint8_t>();
  } else {
    return (a <= b).template cast<uint8_t>();
  }
}

// ----------------------------------------------

#define NX_EIGEN_UNARY_OP(name, op)                                            \
  static fine::ResourcePtr<EigenTensor> name(                                  \
      ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {                 \
    auto result = fine::make_resource<EigenTensor>();                          \
    result->shape = tensor->shape;                                             \
    std::visit(                                                                \
        [&](auto &mat) {                                                       \
          using T = typename std::decay_t<decltype(mat)>;                      \
          auto &res_mat = result->data().emplace<T>();                           \
          if constexpr (std::is_floating_point_v<typename T::Scalar> ||        \
                        Eigen::NumTraits<typename T::Scalar>::IsComplex) {     \
            res_mat = op;                                                      \
          } else {                                                             \
            throw std::runtime_error("Operation not supported for this type"); \
          }                                                                    \
        },                                                                     \
        tensor->data());                                                         \
    return result;                                                             \
  }                                                                            \
  FINE_NIF(name, 0)

#define NX_EIGEN_UNARY_REAL_OP(name, op)                                       \
  static fine::ResourcePtr<EigenTensor> name(                                  \
      ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {                 \
    auto result = fine::make_resource<EigenTensor>();                          \
    result->shape = tensor->shape;                                             \
    std::visit(                                                                \
        [&](auto &mat) {                                                       \
          using T = typename std::decay_t<decltype(mat)>;                      \
          auto &res_mat = result->data().emplace<T>();                           \
          if constexpr (!Eigen::NumTraits<typename T::Scalar>::IsComplex &&    \
                        !std::is_integral_v<typename T::Scalar>) {             \
            res_mat = op;                                                      \
          } else {                                                             \
            throw std::runtime_error("Operation not supported for this type"); \
          }                                                                    \
        },                                                                     \
        tensor->data());                                                         \
    return result;                                                             \
  }                                                                            \
  FINE_NIF(name, 0)

#define NX_EIGEN_BINARY_OP(name, op)                                           \
  static fine::ResourcePtr<EigenTensor> name(                                  \
      ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,                     \
      fine::ResourcePtr<EigenTensor> right) {                                  \
    auto result = fine::make_resource<EigenTensor>();                          \
    result->shape = left->shape;                                               \
    std::visit(                                                                \
        [&](auto &l_mat) {                                                     \
          using T = typename std::decay_t<decltype(l_mat)>;                    \
          auto &r_mat = std::get<T>(right->data());                              \
          auto &res_mat = result->data().emplace<T>();                           \
          res_mat = op;                                                        \
        },                                                                     \
        left->data());                                                           \
    return result;                                                             \
  }                                                                            \
  FINE_NIF(name, 0)

#define NX_EIGEN_BINARY_REAL_OP(name, op)                                      \
  static fine::ResourcePtr<EigenTensor> name(                                  \
      ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,                     \
      fine::ResourcePtr<EigenTensor> right) {                                  \
    auto result = fine::make_resource<EigenTensor>();                          \
    result->shape = left->shape;                                               \
    std::visit(                                                                \
        [&](auto &l_mat) {                                                     \
          using T = typename std::decay_t<decltype(l_mat)>;                    \
          auto &r_mat = std::get<T>(right->data());                              \
          auto &res_mat = result->data().emplace<T>();                           \
          if constexpr (!Eigen::NumTraits<typename T::Scalar>::IsComplex) {    \
            res_mat = op;                                                      \
          } else {                                                             \
            throw std::runtime_error("Operation not supported for complex");   \
          }                                                                    \
        },                                                                     \
        left->data());                                                           \
    return result;                                                             \
  }                                                                            \
  FINE_NIF(name, 0)

#define NX_EIGEN_COMPARISON_OP(name, helper)                                   \
  static fine::ResourcePtr<EigenTensor> name(                                  \
      ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,                     \
      fine::ResourcePtr<EigenTensor> right) {                                  \
    auto result = fine::make_resource<EigenTensor>();                          \
    result->shape = left->shape;                                               \
    std::visit(                                                                \
        [&](auto &l_mat) {                                                     \
          using T = typename std::decay_t<decltype(l_mat)>;                    \
          auto &r_mat = std::get<T>(right->data());                              \
          auto &res_mat = result->data().emplace<FlatArray<uint8_t>>();          \
          res_mat = helper(l_mat, r_mat);                                      \
        },                                                                     \
        left->data());                                                           \
    return result;                                                             \
  }                                                                            \
  FINE_NIF(name, 0)

// Eigen's vectorized float pow is less accurate than libm on x86.
template <typename T>
FlatArray<typename T::Scalar> nx_pow(const T &base, const T &exponent) {
  using Scalar = typename T::Scalar;
  if constexpr (std::is_floating_point_v<Scalar>)
    return base.binaryExpr(exponent,
                           [](Scalar x, Scalar y) { return std::pow(x, y); });
  else
    return base.pow(exponent);
}

NX_EIGEN_BINARY_OP(add_nif, l_mat + r_mat);
NX_EIGEN_BINARY_OP(subtract_nif, l_mat - r_mat);
NX_EIGEN_BINARY_OP(multiply_nif, l_mat *r_mat);
NX_EIGEN_BINARY_OP(divide_nif, l_mat / r_mat);
NX_EIGEN_BINARY_OP(pow_nif, nx_pow(l_mat, r_mat));

NX_EIGEN_BINARY_REAL_OP(min_nif, safe_min(l_mat, r_mat));
NX_EIGEN_BINARY_REAL_OP(max_nif, safe_max(l_mat, r_mat));

NX_EIGEN_COMPARISON_OP(equal_nif, safe_eq);
NX_EIGEN_COMPARISON_OP(not_equal_nif, safe_neq);
NX_EIGEN_COMPARISON_OP(greater_nif, safe_gt);
NX_EIGEN_COMPARISON_OP(less_nif, safe_lt);
NX_EIGEN_COMPARISON_OP(greater_equal_nif, safe_ge);
NX_EIGEN_COMPARISON_OP(less_equal_nif, safe_le);

// Bitwise ops (integer types only)
#define NX_EIGEN_BITWISE_BINARY_OP(name, op)                                   \
  static fine::ResourcePtr<EigenTensor> name(                                  \
      ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,                     \
      fine::ResourcePtr<EigenTensor> right) {                                  \
    auto result = fine::make_resource<EigenTensor>();                          \
    result->shape = left->shape;                                               \
    std::visit(                                                                \
        [&](auto &l_mat) {                                                     \
          using T = typename std::decay_t<decltype(l_mat)>;                    \
          using Scalar = typename T::Scalar;                                   \
          auto &r_mat = std::get<T>(right->data());                              \
          auto &res_mat = result->data().emplace<T>();                           \
          if constexpr (std::is_integral_v<Scalar>) {                          \
            res_mat.resize(l_mat.size());                                      \
            for (size_t i = 0; i < l_mat.size(); ++i) {                        \
              res_mat[i] = l_mat[i] op r_mat[i];                               \
            }                                                                  \
          } else {                                                             \
            throw std::runtime_error(                                          \
                "Bitwise ops only support integer types");                     \
          }                                                                    \
        },                                                                     \
        left->data());                                                           \
    return result;                                                             \
  }                                                                            \
  FINE_NIF(name, 0)

NX_EIGEN_BITWISE_BINARY_OP(bitwise_and_nif, &);
NX_EIGEN_BITWISE_BINARY_OP(bitwise_or_nif, |);
NX_EIGEN_BITWISE_BINARY_OP(bitwise_xor_nif, ^);
NX_EIGEN_BITWISE_BINARY_OP(left_shift_nif, <<);
NX_EIGEN_BITWISE_BINARY_OP(right_shift_nif, >>);

// Bitwise not
static fine::ResourcePtr<EigenTensor>
bitwise_not_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (std::is_integral_v<Scalar>) {
          res_mat.resize(mat.size());
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] = ~mat[i];
          }
        } else {
          throw std::runtime_error("Bitwise not only supports integer types");
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(bitwise_not_nif, 0);

// Logical ops (element-wise boolean operations)
// Note: C++ && and || don't work element-wise with Eigen, so we implement
// manually. These always return u8 type.
static fine::ResourcePtr<EigenTensor>
logical_and_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,
                fine::ResourcePtr<EigenTensor> right) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = left->shape;
  std::visit(
      [&](auto &l_mat) {
        using T = typename std::decay_t<decltype(l_mat)>;
        using Scalar = typename T::Scalar;
        auto &r_mat = std::get<T>(right->data());
        auto &res_mat = result->data().emplace<FlatArray<uint8_t>>();
        auto l_bool =
            (l_mat != static_cast<Scalar>(0)).template cast<uint8_t>();
        auto r_bool =
            (r_mat != static_cast<Scalar>(0)).template cast<uint8_t>();
        res_mat = l_bool * r_bool;
      },
      left->data());
  return result;
}
FINE_NIF(logical_and_nif, 0);

static fine::ResourcePtr<EigenTensor>
logical_or_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,
               fine::ResourcePtr<EigenTensor> right) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = left->shape;
  std::visit(
      [&](auto &l_mat) {
        using T = typename std::decay_t<decltype(l_mat)>;
        using Scalar = typename T::Scalar;
        auto &r_mat = std::get<T>(right->data());
        auto &res_mat = result->data().emplace<FlatArray<uint8_t>>();
        auto l_bool =
            (l_mat != static_cast<Scalar>(0)).template cast<uint8_t>();
        auto r_bool =
            (r_mat != static_cast<Scalar>(0)).template cast<uint8_t>();
        // For logical OR: result is 1 if either is non-zero
        res_mat = (l_bool + r_bool).cwiseMin(static_cast<uint8_t>(1));
      },
      left->data());
  return result;
}
FINE_NIF(logical_or_nif, 0);

// Logical XOR needs special handling
static fine::ResourcePtr<EigenTensor>
logical_xor_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,
                fine::ResourcePtr<EigenTensor> right) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = left->shape;
  std::visit(
      [&](auto &l_mat) {
        using T = typename std::decay_t<decltype(l_mat)>;
        using Scalar = typename T::Scalar;
        auto &r_mat = std::get<T>(right->data());
        auto &res_mat = result->data().emplace<FlatArray<uint8_t>>();
        auto l_bool = (l_mat != static_cast<Scalar>(0)).template cast<uint8_t>();
        auto r_bool = (r_mat != static_cast<Scalar>(0)).template cast<uint8_t>();
        // XOR: different bool values
        res_mat.resize(l_bool.size());
        for (size_t i = 0; i < l_bool.size(); ++i) {
          res_mat[i] = (l_bool[i] != r_bool[i]) ? 1 : 0;
        }
      },
      left->data());
  return result;
}
FINE_NIF(logical_xor_nif, 0);

// Unary ops
// Eigen's exp clamps its argument, so large negative inputs give a small
// non-zero value where the result is zero. Those elements go through libm.
template <typename T> FlatArray<typename T::Scalar> nx_exp(const T &mat) {
  using Scalar = typename T::Scalar;
  FlatArray<Scalar> res = mat.exp();
  if constexpr (std::is_floating_point_v<Scalar>) {
    const Scalar threshold = std::log(std::numeric_limits<Scalar>::min());
    for (Eigen::Index i = 0; i < mat.size(); ++i) {
      if (mat[i] < threshold)
        res[i] = std::exp(mat[i]);
    }
  }
  return res;
}

// Complex inputs keep the naive formula.
template <typename T> FlatArray<typename T::Scalar> nx_expm1(const T &mat) {
  using Scalar = typename T::Scalar;
  if constexpr (std::is_floating_point_v<Scalar>)
    return mat.unaryExpr([](Scalar x) { return std::expm1(x); });
  else
    return mat.exp() - Scalar(1);
}

template <typename T> FlatArray<typename T::Scalar> nx_log1p(const T &mat) {
  using Scalar = typename T::Scalar;
  if constexpr (std::is_floating_point_v<Scalar>)
    return mat.unaryExpr([](Scalar x) { return std::log1p(x); });
  else
    return (mat + Scalar(1)).log();
}

// Eigen's vectorized sqrt on x86 is approximate and gives NaN for infinity.
template <typename T> FlatArray<typename T::Scalar> nx_sqrt(const T &mat) {
  using Scalar = typename T::Scalar;
  if constexpr (std::is_floating_point_v<Scalar>)
    return mat.unaryExpr([](Scalar x) { return std::sqrt(x); });
  else
    return mat.sqrt();
}

// Eigen's rsqrt gives NaN for infinity and drops the sign of -0.
template <typename T> FlatArray<typename T::Scalar> nx_rsqrt(const T &mat) {
  using Scalar = typename T::Scalar;
  if constexpr (std::is_floating_point_v<Scalar>)
    return mat.unaryExpr(
        [](Scalar x) { return Scalar(1) / std::sqrt(x); });
  else
    return mat.rsqrt();
}

NX_EIGEN_UNARY_OP(exp_nif, nx_exp(mat));
NX_EIGEN_UNARY_OP(log_nif, mat.log());
NX_EIGEN_UNARY_OP(sin_nif, mat.sin());
NX_EIGEN_UNARY_OP(cos_nif, mat.cos());
NX_EIGEN_UNARY_OP(tan_nif, mat.tan());
NX_EIGEN_UNARY_OP(asin_nif, mat.asin());
NX_EIGEN_UNARY_OP(acos_nif, mat.acos());
NX_EIGEN_UNARY_OP(atan_nif, mat.atan());
NX_EIGEN_UNARY_OP(sinh_nif, mat.sinh());
NX_EIGEN_UNARY_OP(cosh_nif, mat.cosh());
NX_EIGEN_UNARY_OP(tanh_nif, mat.tanh());
// Abs - works on all types including integers
static fine::ResourcePtr<EigenTensor>
abs_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;

        if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
          // For complex types, abs returns real values
          using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
          using RealArray = FlatArray<RealScalar>;
          auto &res_mat = result->data().emplace<RealArray>();
          res_mat = mat.abs();
        } else {
          // For real and integer types, abs returns the same type
          auto &res_mat = result->data().emplace<T>();
          res_mat = mat.abs();
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(abs_nif, 0);

NX_EIGEN_UNARY_OP(sqrt_nif, nx_sqrt(mat));
NX_EIGEN_UNARY_OP(sigmoid_nif, (1.0 + (-mat).exp()).inverse());

NX_EIGEN_UNARY_OP(asinh_nif, mat.unaryExpr([](auto x) { return std::asinh(x); }));
NX_EIGEN_UNARY_OP(acosh_nif, mat.unaryExpr([](auto x) { return std::acosh(x); }));
NX_EIGEN_UNARY_OP(atanh_nif, mat.unaryExpr([](auto x) { return std::atanh(x); }));
NX_EIGEN_UNARY_REAL_OP(ceil_nif, safe_ceil(mat));
NX_EIGEN_UNARY_REAL_OP(floor_nif, safe_floor(mat));
NX_EIGEN_UNARY_REAL_OP(round_nif, safe_round(mat));

// Negate
static fine::ResourcePtr<EigenTensor>
negate_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (std::is_unsigned_v<Scalar>) {
          // For unsigned, negate uses two's complement (wraps around)
          res_mat.resize(mat.size());
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] = static_cast<Scalar>(-static_cast<std::make_signed_t<Scalar>>(mat[i]));
          }
        } else {
          res_mat = -mat;
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(negate_nif, 0);

// Additional math unary ops
static fine::ResourcePtr<EigenTensor>
cbrt_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (std::is_floating_point_v<Scalar> ||
                      Eigen::NumTraits<Scalar>::IsComplex) {
          res_mat.resize(mat.size());
          for (size_t i = 0; i < mat.size(); ++i) {
            // std::cbrt keeps the real root of a negative number.
            if constexpr (std::is_floating_point_v<Scalar>)
              res_mat[i] = std::cbrt(mat[i]);
            else
              res_mat[i] = std::pow(mat[i], Scalar(1.0 / 3.0));
          }
        } else {
          throw std::runtime_error("cbrt not supported for integer types");
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(cbrt_nif, 0);

NX_EIGEN_UNARY_OP(expm1_nif, nx_expm1(mat));
NX_EIGEN_UNARY_OP(log1p_nif, nx_log1p(mat));
NX_EIGEN_UNARY_OP(rsqrt_nif, nx_rsqrt(mat));

// erf and erfc using std library functions
static fine::ResourcePtr<EigenTensor>
erf_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (std::is_floating_point_v<Scalar>) {
          res_mat.resize(mat.size());
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] = std::erf(mat[i]);
          }
        } else {
          throw std::runtime_error("erf not supported for this type");
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(erf_nif, 0);

static fine::ResourcePtr<EigenTensor>
erfc_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (std::is_floating_point_v<Scalar>) {
          res_mat.resize(mat.size());
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] = std::erfc(mat[i]);
          }
        } else {
          throw std::runtime_error("erfc not supported for this type");
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(erfc_nif, 0);

// Sign function (real types only)
static fine::ResourcePtr<EigenTensor>
sign_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (!Eigen::NumTraits<Scalar>::IsComplex) {
          res_mat = mat.sign();
        } else {
          throw std::runtime_error("Sign not supported for complex types");
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(sign_nif, 0);

// Atan2 (real types only)
NX_EIGEN_BINARY_REAL_OP(atan2_nif, safe_atan2(l_mat, r_mat));

// Complex operations
static fine::ResourcePtr<EigenTensor>
conjugate_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
          res_mat = mat.conjugate();
        } else {
          // For real numbers, conjugate is identity
          res_mat = mat;
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(conjugate_nif, 0);

static fine::ResourcePtr<EigenTensor>
real_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
          using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
          auto &res_mat = result->data().emplace<FlatArray<RealScalar>>();
          res_mat = mat.real();
        } else {
          // For real numbers, return as-is
          auto &res_mat = result->data().emplace<T>();
          res_mat = mat;
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(real_nif, 0);

static fine::ResourcePtr<EigenTensor>
imag_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
          using RealScalar = typename Eigen::NumTraits<Scalar>::Real;
          auto &res_mat = result->data().emplace<FlatArray<RealScalar>>();
          res_mat = mat.imag();
        } else {
          // For real numbers, imaginary part is zero
          auto &res_mat = result->data().emplace<T>();
          res_mat.resize(mat.size());
          res_mat.setZero();
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(imag_nif, 0);

// Integer division ops
static fine::ResourcePtr<EigenTensor>
quotient_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,
             fine::ResourcePtr<EigenTensor> right) {
  try {
    auto result = fine::make_resource<EigenTensor>();
    result->shape = left->shape;
    std::visit(
        [&](auto &l_mat) {
          using T = typename std::decay_t<decltype(l_mat)>;
          using Scalar = typename T::Scalar;
          auto &r_mat = std::get<T>(right->data());
          auto &res_mat = result->data().emplace<T>();
          if constexpr (std::is_integral_v<Scalar>) {
            res_mat.resize(l_mat.size());
            for (size_t i = 0; i < l_mat.size(); ++i) {
              if (r_mat[i] == 0) {
                throw std::runtime_error("Division by zero in quotient");
              }
              res_mat[i] = l_mat[i] / r_mat[i];
            }
          } else {
            throw std::runtime_error("Quotient only supports integer types");
          }
        },
        left->data());
    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("quotient_nif error: ") + e.what());
  }
}
FINE_NIF(quotient_nif, 0);

static fine::ResourcePtr<EigenTensor>
remainder_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,
              fine::ResourcePtr<EigenTensor> right) {
  try {
    auto result = fine::make_resource<EigenTensor>();
    result->shape = left->shape;
    std::visit(
        [&](auto &l_mat) {
          using T = typename std::decay_t<decltype(l_mat)>;
          using Scalar = typename T::Scalar;
          auto &r_mat = std::get<T>(right->data());
          auto &res_mat = result->data().emplace<T>();
          if constexpr (std::is_integral_v<Scalar>) {
            res_mat.resize(l_mat.size());
            for (size_t i = 0; i < l_mat.size(); ++i) {
              if (r_mat[i] == 0) {
                throw std::runtime_error("Division by zero in remainder");
              }
              res_mat[i] = l_mat[i] % r_mat[i];
            }
          } else if constexpr (std::is_floating_point_v<Scalar>) {
            res_mat.resize(l_mat.size());
            for (size_t i = 0; i < l_mat.size(); ++i) {
              res_mat[i] = std::fmod(l_mat[i], r_mat[i]);
            }
          } else {
            throw std::runtime_error("Remainder not supported for complex types");
          }
        },
        left->data());
    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("remainder_nif error: ") + e.what());
  }
}
FINE_NIF(remainder_nif, 0);

// Predicates
static fine::ResourcePtr<EigenTensor>
is_nan_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<FlatArray<uint8_t>>();
        res_mat.resize(mat.size());
        if constexpr (std::is_floating_point_v<Scalar>) {
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] = std::isnan(mat[i]) ? 1 : 0;
          }
        } else if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] =
                (std::isnan(mat[i].real()) || std::isnan(mat[i].imag())) ? 1
                                                                         : 0;
          }
        } else {
          // Integers can't be NaN
          res_mat.setZero();
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(is_nan_nif, 0);

static fine::ResourcePtr<EigenTensor>
is_infinity_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<FlatArray<uint8_t>>();
        res_mat.resize(mat.size());
        if constexpr (std::is_floating_point_v<Scalar>) {
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] = std::isinf(mat[i]) ? 1 : 0;
          }
        } else if constexpr (Eigen::NumTraits<Scalar>::IsComplex) {
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] =
                (std::isinf(mat[i].real()) || std::isinf(mat[i].imag())) ? 1
                                                                         : 0;
          }
        } else {
          // Integers can't be infinity
          res_mat.setZero();
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(is_infinity_nif, 0);

// Clip - clamp values between min and max
static fine::ResourcePtr<EigenTensor>
clip_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor, double min_val,
         double max_val) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (!Eigen::NumTraits<Scalar>::IsComplex) {
          Scalar min_s = static_cast<Scalar>(min_val);
          Scalar max_s = static_cast<Scalar>(max_val);
          res_mat.resize(mat.size());
          res_mat = mat.cwiseMax(min_s).cwiseMin(max_s);
        } else {
          throw std::runtime_error("Clip not supported for complex types");
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(clip_nif, 0);

// Reverse - reverse tensor along specified axes
fine::ResourcePtr<EigenTensor>
reverse_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
            std::vector<int64_t> axes) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;

  int rank = tensor->shape.size();
  std::vector<bool> reverse_axis(rank, false);
  for (auto ax : axes)
    reverse_axis[ax] = true;

  // Calculate strides
  std::vector<size_t> strides(rank);
  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    strides[i] = stride;
    stride *= tensor->shape[i];
  }

  std::visit(
      [&](auto &src_mat) {
        using T = typename std::decay_t<decltype(src_mat)>;
        auto &dst_mat = result->data().emplace<T>();
        dst_mat.resize(src_mat.size());

        for (size_t src_idx = 0; src_idx < src_mat.size(); ++src_idx) {
          // Decode to coordinates
          std::vector<size_t> coords(rank);
          size_t temp = src_idx;
          for (int d = rank - 1; d >= 0; --d) {
            coords[d] = temp % tensor->shape[d];
            temp /= tensor->shape[d];
          }

          // Reverse specified axes
          for (int d = 0; d < rank; ++d) {
            if (reverse_axis[d]) {
              coords[d] = tensor->shape[d] - 1 - coords[d];
            }
          }

          // Encode to dst_idx
          size_t dst_idx = 0;
          for (int d = 0; d < rank; ++d) {
            dst_idx += coords[d] * strides[d];
          }

          // Bounds check
          if (dst_idx >= dst_mat.size()) {
            throw std::runtime_error(
                "reverse_nif: computed dst index " + std::to_string(dst_idx) +
                " out of bounds (size: " + std::to_string(dst_mat.size()) +
                ")");
          }

          dst_mat[dst_idx] = src_mat[src_idx];
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(reverse_nif, 0);

// Concatenate - join tensors along an axis
fine::ResourcePtr<EigenTensor>
concatenate_nif(ErlNifEnv *env,
                std::vector<fine::ResourcePtr<EigenTensor>> tensors,
                int64_t axis) {
  try {
    if (tensors.empty()) {
      throw std::runtime_error("Cannot concatenate empty list of tensors");
    }

    auto result = fine::make_resource<EigenTensor>();
    result->shape = tensors[0]->shape;
    result->shape[axis] = 0;
    for (const auto &t : tensors) {
      result->shape[axis] += t->shape[axis];
    }

    std::visit(
        [&](auto &first_mat) {
          using T = typename std::decay_t<decltype(first_mat)>;
          auto &res_mat = result->data().emplace<T>();

          size_t total_size = 1;
          for (auto dim : result->shape)
            total_size *= dim;
          res_mat.resize(total_size);

          // Calculate strides
          int rank = result->shape.size();
          std::vector<size_t> out_strides(rank);
          size_t stride = 1;
          for (int i = rank - 1; i >= 0; --i) {
            out_strides[i] = stride;
            stride *= result->shape[i];
          }

          // Copy each tensor
          size_t offset_along_axis = 0;
          for (const auto &tensor : tensors) {
            auto &src_mat = std::get<T>(tensor->data());
            std::vector<size_t> src_strides(rank);
            size_t src_stride = 1;
            for (int i = rank - 1; i >= 0; --i) {
              src_strides[i] = src_stride;
              src_stride *= tensor->shape[i];
            }

            for (size_t src_idx = 0; src_idx < src_mat.size(); ++src_idx) {
              // Decode src_idx to coordinates
              std::vector<size_t> coords(rank);
              size_t temp = src_idx;
              for (int d = rank - 1; d >= 0; --d) {
                coords[d] = temp % tensor->shape[d];
                temp /= tensor->shape[d];
              }

              // Add offset along concatenation axis
              coords[axis] += offset_along_axis;

              // Encode to output index
              size_t out_idx = 0;
              for (int d = 0; d < rank; ++d) {
                out_idx += coords[d] * out_strides[d];
              }

              // Bounds check
              if (out_idx >= total_size) {
                throw std::runtime_error(
                    "concatenate_nif: computed output index " +
                    std::to_string(out_idx) + " out of bounds (size: " +
                    std::to_string(total_size) + ")");
              }

              res_mat[out_idx] = src_mat[src_idx];
            }

            offset_along_axis += tensor->shape[axis];
          }
        },
        tensors[0]->data());

    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("concatenate_nif error: ") + e.what());
  }
}
FINE_NIF(concatenate_nif, 0);

// Sort - sort tensor along axis
fine::ResourcePtr<EigenTensor> sort_nif(ErlNifEnv *env,
                                        fine::ResourcePtr<EigenTensor> tensor,
                                        int64_t axis, int64_t descending) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;

  int rank = tensor->shape.size();

  // Handle negative axis
  if (axis < 0)
    axis = rank + axis;

  std::visit(
      [&](auto &src_mat) {
        using T = typename std::decay_t<decltype(src_mat)>;
        using Scalar = typename T::Scalar;
        auto &dst_mat = result->data().emplace<T>();
        dst_mat = src_mat; // Copy data

        if constexpr (!Eigen::NumTraits<Scalar>::IsComplex) {
          // Calculate strides
          std::vector<size_t> strides(rank);
          size_t stride = 1;
          for (int i = rank - 1; i >= 0; --i) {
            strides[i] = stride;
            stride *= tensor->shape[i];
          }

          size_t outer_size = 1;
          for (int i = 0; i < axis; ++i)
            outer_size *= tensor->shape[i];

          size_t axis_size = tensor->shape[axis];

          size_t inner_size = 1;
          for (int i = axis + 1; i < rank; ++i)
            inner_size *= tensor->shape[i];

          // Sort along axis
          for (size_t outer = 0; outer < outer_size; ++outer) {
            for (size_t inner = 0; inner < inner_size; ++inner) {
              // Collect indices for this slice
              std::vector<size_t> indices(axis_size);
              for (size_t i = 0; i < axis_size; ++i) {
                size_t idx =
                    outer * axis_size * inner_size + i * inner_size + inner;
                indices[i] = idx;
              }

              // Sort indices based on values
              // NaN handling: For ascending, NaN sorts to end; for descending,
              // NaN sorts to beginning
              if (descending) {
                std::sort(
                    indices.begin(), indices.end(), [&](size_t a, size_t b) {
                      if (a >= dst_mat.size() || b >= dst_mat.size()) {
                        throw std::runtime_error(
                            "sort_nif: index out of bounds in comparison");
                      }
                      Scalar val_a = dst_mat[a];
                      Scalar val_b = dst_mat[b];

                      // For descending: NaN < everything else
                      if constexpr (std::is_floating_point_v<Scalar>) {
                        bool a_is_nan = std::isnan(val_a);
                        bool b_is_nan = std::isnan(val_b);
                        if (a_is_nan && b_is_nan)
                          return false;
                        if (a_is_nan)
                          return true; // NaN first in descending
                        if (b_is_nan)
                          return false;
                      }

                      return val_a > val_b;
                    });
              } else {
                std::sort(
                    indices.begin(), indices.end(), [&](size_t a, size_t b) {
                      if (a >= dst_mat.size() || b >= dst_mat.size()) {
                        throw std::runtime_error(
                            "sort_nif: index out of bounds in comparison");
                      }
                      Scalar val_a = dst_mat[a];
                      Scalar val_b = dst_mat[b];

                      // For ascending: NaN > everything else
                      if constexpr (std::is_floating_point_v<Scalar>) {
                        bool a_is_nan = std::isnan(val_a);
                        bool b_is_nan = std::isnan(val_b);
                        if (a_is_nan && b_is_nan)
                          return false;
                        if (a_is_nan)
                          return false; // NaN last in ascending
                        if (b_is_nan)
                          return true;
                      }

                      return val_a < val_b;
                    });
              }

              // Copy sorted values to temporary buffer
              std::vector<Scalar> temp(axis_size);
              for (size_t i = 0; i < axis_size; ++i) {
                if (indices[i] >= dst_mat.size()) {
                  throw std::runtime_error(
                      "sort_nif: index " + std::to_string(indices[i]) +
                      " out of bounds when copying (size: " +
                      std::to_string(dst_mat.size()) + ")");
                }
                temp[i] = dst_mat[indices[i]];
              }

              // Write back
              for (size_t i = 0; i < axis_size; ++i) {
                size_t idx =
                    outer * axis_size * inner_size + i * inner_size + inner;
                if (idx >= dst_mat.size()) {
                  throw std::runtime_error(
                      "sort_nif: write index " + std::to_string(idx) +
                      " out of bounds (size: " +
                      std::to_string(dst_mat.size()) + ")");
                }
                dst_mat[idx] = temp[i];
              }
            }
          }
        } else {
          throw std::runtime_error("Sort not supported for complex types");
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(sort_nif, 0);

// Argsort - return indices that would sort the tensor
fine::ResourcePtr<EigenTensor>
argsort_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
            ScalarType output_type, int64_t axis, int64_t descending) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;

  int rank = tensor->shape.size();

  // Handle negative axis
  if (axis < 0)
    axis = rank + axis;

  // Lambda to handle argsort for a given output index type
  auto do_argsort = [&](auto index_scalar_ptr) {
    using IndexScalar = std::decay_t<decltype(*index_scalar_ptr)>;
    std::visit(
        [&](auto &src_mat) {
          using Scalar = typename std::decay_t<decltype(src_mat)>::Scalar;
          auto &dst_mat = result->data().emplace<FlatArray<IndexScalar>>();
          dst_mat.resize(src_mat.size());

          if constexpr (!Eigen::NumTraits<Scalar>::IsComplex) {
            size_t outer_size = 1;
            for (int i = 0; i < axis; ++i)
              outer_size *= tensor->shape[i];

            size_t axis_size = tensor->shape[axis];

            size_t inner_size = 1;
            for (int i = axis + 1; i < rank; ++i)
              inner_size *= tensor->shape[i];

            // Sort along axis
            for (size_t outer = 0; outer < outer_size; ++outer) {
              for (size_t inner = 0; inner < inner_size; ++inner) {
                // Create index array
                std::vector<int64_t> indices(axis_size);
                for (size_t i = 0; i < axis_size; ++i) {
                  indices[i] = i;
                }

                // Sort indices based on values
                // NaN handling: For ascending, NaN sorts to end; for
                // descending,
              // NaN sorts to beginning
                if (descending) {
                  std::sort(indices.begin(), indices.end(),
                            [&](int64_t a, int64_t b) {
                              size_t idx_a = outer * axis_size * inner_size +
                                             a * inner_size + inner;
                              size_t idx_b = outer * axis_size * inner_size +
                                             b * inner_size + inner;
                              if (idx_a >= src_mat.size() ||
                                  idx_b >= src_mat.size()) {
                                throw std::runtime_error(
                                    "argsort_nif: index out of bounds in "
                                    "comparison");
                              }

                              Scalar val_a = src_mat[idx_a];
                              Scalar val_b = src_mat[idx_b];

                              // For descending: NaN < everything else
                              if constexpr (std::is_floating_point_v<Scalar>) {
                                bool a_is_nan = std::isnan(val_a);
                                bool b_is_nan = std::isnan(val_b);
                                if (a_is_nan && b_is_nan)
                                  return false;
                                if (a_is_nan)
                                  return true; // NaN first in descending
                                if (b_is_nan)
                                  return false;
                              }

                              return val_a > val_b;
                            });
                } else {
                  std::sort(indices.begin(), indices.end(),
                            [&](int64_t a, int64_t b) {
                              size_t idx_a = outer * axis_size * inner_size +
                                             a * inner_size + inner;
                              size_t idx_b = outer * axis_size * inner_size +
                                             b * inner_size + inner;
                              if (idx_a >= src_mat.size() ||
                                  idx_b >= src_mat.size()) {
                                throw std::runtime_error(
                                    "argsort_nif: index out of bounds in "
                                    "comparison");
                              }

                              Scalar val_a = src_mat[idx_a];
                              Scalar val_b = src_mat[idx_b];

                              // For ascending: NaN > everything else
                              if constexpr (std::is_floating_point_v<Scalar>) {
                                bool a_is_nan = std::isnan(val_a);
                                bool b_is_nan = std::isnan(val_b);
                                if (a_is_nan && b_is_nan)
                                  return false;
                                if (a_is_nan)
                                  return false; // NaN last in ascending
                                if (b_is_nan)
                                  return true;
                              }

                              return val_a < val_b;
                            });
                }

                // Write indices
                for (size_t i = 0; i < axis_size; ++i) {
                  size_t idx =
                      outer * axis_size * inner_size + i * inner_size + inner;
                  if (idx >= dst_mat.size()) {
                    throw std::runtime_error(
                        "argsort_nif: write index " + std::to_string(idx) +
                        " out of bounds (size: " +
                        std::to_string(dst_mat.size()) + ")");
                  }
                  dst_mat[idx] = static_cast<IndexScalar>(indices[i]);
                }
              }
            }
          } else {
            throw std::runtime_error("Argsort not supported for complex types");
          }
        },
        tensor->data());
  };

  // Call the lambda with the appropriate output index type
  switch (output_type) {
  case ScalarType::S32:
    do_argsort((int32_t *)nullptr);
    break;
  case ScalarType::S64:
    do_argsort((int64_t *)nullptr);
    break;
  case ScalarType::U32:
    do_argsort((uint32_t *)nullptr);
    break;
  case ScalarType::U64:
    do_argsort((uint64_t *)nullptr);
    break;
  default:
    throw std::runtime_error(
        "Argsort only supports 32/64-bit integer output types");
  }

  return result;
}
FINE_NIF(argsort_nif, 0);

// Bit manipulation functions
static fine::ResourcePtr<EigenTensor>
population_count_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;

  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        res_mat.resize(mat.size());

        if constexpr (std::is_integral_v<Scalar> &&
                      std::is_unsigned_v<Scalar>) {
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] = static_cast<Scalar>(
                __builtin_popcountll(static_cast<uint64_t>(mat[i])));
          }
        } else if constexpr (std::is_integral_v<Scalar> &&
                             std::is_signed_v<Scalar>) {
          for (size_t i = 0; i < mat.size(); ++i) {
            using UScalar = typename std::make_unsigned<Scalar>::type;
            res_mat[i] = static_cast<Scalar>(__builtin_popcountll(
                static_cast<uint64_t>(static_cast<UScalar>(mat[i]))));
          }
        } else {
          throw std::runtime_error(
              "population_count only supports integer types");
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(population_count_nif, 0);

static fine::ResourcePtr<EigenTensor>
count_leading_zeros_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;

  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        res_mat.resize(mat.size());

        if constexpr (std::is_integral_v<Scalar> &&
                      std::is_unsigned_v<Scalar>) {
          for (size_t i = 0; i < mat.size(); ++i) {
            if (mat[i] == 0) {
              res_mat[i] = static_cast<Scalar>(sizeof(Scalar) * 8);
            } else {
              res_mat[i] = static_cast<Scalar>(
                  __builtin_clzll(static_cast<uint64_t>(mat[i])) -
                  (64 - sizeof(Scalar) * 8));
            }
          }
        } else if constexpr (std::is_integral_v<Scalar> &&
                             std::is_signed_v<Scalar>) {
          for (size_t i = 0; i < mat.size(); ++i) {
            using UScalar = typename std::make_unsigned<Scalar>::type;
            UScalar uval = static_cast<UScalar>(mat[i]);
            if (uval == 0) {
              res_mat[i] = static_cast<Scalar>(sizeof(Scalar) * 8);
            } else {
              res_mat[i] = static_cast<Scalar>(
                  __builtin_clzll(static_cast<uint64_t>(uval)) -
                  (64 - sizeof(Scalar) * 8));
            }
          }
        } else {
          throw std::runtime_error(
              "count_leading_zeros only supports integer types");
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(count_leading_zeros_nif, 0);

// Bitcast - reinterpret bytes as different type
fine::ResourcePtr<EigenTensor>
bitcast_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
            ScalarType target_type) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;

  // Get source binary data
  std::vector<uint8_t> bytes;
  std::visit(
      [&](auto &mat) {
        using Scalar = typename std::decay_t<decltype(mat)>::Scalar;
        size_t byte_size = mat.size() * sizeof(Scalar);
        bytes.resize(byte_size);
        std::memcpy(bytes.data(), mat.data(), byte_size);
      },
      tensor->data());

  // Reinterpret as target type
  auto init_target = [&](auto scalar_ptr) {
    using Scalar = std::decay_t<decltype(*scalar_ptr)>;
    auto &arr = result->data().emplace<FlatArray<Scalar>>();
    size_t num_elements = bytes.size() / sizeof(Scalar);
    arr.resize(num_elements);
    std::memcpy(arr.data(), bytes.data(), bytes.size());

    // Update shape to reflect new element count
    size_t total = 1;
    for (auto dim : result->shape)
      total *= dim;
    if (total != num_elements) {
      result->shape = {static_cast<int64_t>(num_elements)};
    }
  };

  switch (target_type) {
  case ScalarType::U8:
    init_target((uint8_t *)nullptr);
    break;
  case ScalarType::U16:
    init_target((uint16_t *)nullptr);
    break;
  case ScalarType::U32:
    init_target((uint32_t *)nullptr);
    break;
  case ScalarType::U64:
    init_target((uint64_t *)nullptr);
    break;
  case ScalarType::S8:
    init_target((int8_t *)nullptr);
    break;
  case ScalarType::S16:
    init_target((int16_t *)nullptr);
    break;
  case ScalarType::S32:
    init_target((int32_t *)nullptr);
    break;
  case ScalarType::S64:
    init_target((int64_t *)nullptr);
    break;
  case ScalarType::F32:
    init_target((float *)nullptr);
    break;
  case ScalarType::F64:
    init_target((double *)nullptr);
    break;
  case ScalarType::C64:
    init_target((std::complex<float> *)nullptr);
    break;
  case ScalarType::C128:
    init_target((std::complex<double> *)nullptr);
    break;
  }

  return result;
}
FINE_NIF(bitcast_nif, 0);

// Stack - join tensors along a new axis
fine::ResourcePtr<EigenTensor>
stack_nif(ErlNifEnv *env, std::vector<fine::ResourcePtr<EigenTensor>> tensors,
          int64_t axis) {
  if (tensors.empty()) {
    throw std::runtime_error("Cannot stack empty list of tensors");
  }

  auto result = fine::make_resource<EigenTensor>();

  // Build output shape: insert new dimension at axis position
  result->shape = tensors[0]->shape;
  result->shape.insert(result->shape.begin() + axis, tensors.size());

  std::visit(
      [&](auto &first_mat) {
        using T = typename std::decay_t<decltype(first_mat)>;
        auto &res_mat = result->data().emplace<T>();

        size_t total_size = 1;
        for (auto dim : result->shape)
          total_size *= dim;
        res_mat.resize(total_size);

        // Calculate strides for output
        int rank = result->shape.size();
        std::vector<size_t> out_strides(rank);
        size_t stride = 1;
        for (int i = rank - 1; i >= 0; --i) {
          out_strides[i] = stride;
          stride *= result->shape[i];
        }

        // Copy each tensor
        for (size_t stack_idx = 0; stack_idx < tensors.size(); ++stack_idx) {
          const auto &tensor = tensors[stack_idx];
          auto &src_mat = std::get<T>(tensor->data());

          int src_rank = tensor->shape.size();

          for (size_t src_idx = 0; src_idx < src_mat.size(); ++src_idx) {
            // Decode src_idx to coordinates
            std::vector<size_t> src_coords(src_rank);
            size_t temp = src_idx;
            for (int d = src_rank - 1; d >= 0; --d) {
              src_coords[d] = temp % tensor->shape[d];
              temp /= tensor->shape[d];
            }

            // Build output coordinates by inserting stack_idx at axis position
            std::vector<size_t> out_coords;
            for (int d = 0; d < axis; ++d) {
              out_coords.push_back(src_coords[d]);
            }
            out_coords.push_back(stack_idx);
            for (int d = axis; d < src_rank; ++d) {
              out_coords.push_back(src_coords[d]);
            }

            // Encode to output index
            size_t out_idx = 0;
            for (int d = 0; d < rank; ++d) {
              out_idx += out_coords[d] * out_strides[d];
            }

            // Bounds check
            if (out_idx >= total_size) {
              throw std::runtime_error(
                  "stack_nif: computed output index " +
                  std::to_string(out_idx) +
                  " out of bounds (size: " + std::to_string(total_size) + ")");
            }

            res_mat[out_idx] = src_mat[src_idx];
          }
        }
      },
      tensors[0]->data());

  return result;
}
FINE_NIF(stack_nif, 0);

// Winitzki's approximation, refined with Halley steps on erf(x) = y. Near
// |y| = 1 the residual is taken from erfc, which keeps its precision there.
static double erf_inv_double(double y) {
  if (std::isnan(y) || y < -1.0 || y > 1.0)
    return std::numeric_limits<double>::quiet_NaN();
  if (y == 0.0)
    return y;
  const double a = std::abs(y);
  if (a == 1.0)
    return std::copysign(std::numeric_limits<double>::infinity(), y);

  const double k = 0.147;
  const double ln_term = std::log1p(-a * a);
  const double first = 2.0 / (M_PI * k) + ln_term / 2.0;
  double x = std::sqrt(std::sqrt(first * first - ln_term / k) - first);

  for (int i = 0; i < 4; ++i) {
    const double residual =
        a > 0.5 ? (1.0 - a) - std::erfc(x) : std::erf(x) - a;
    const double step = residual / (M_2_SQRTPI * std::exp(-x * x));
    x -= step / (1.0 + x * step);
  }
  return std::copysign(x, y);
}

static fine::ResourcePtr<EigenTensor>
erf_inv_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;

  std::visit(
      [&](auto &mat) {
        using T = typename std::decay_t<decltype(mat)>;
        using Scalar = typename T::Scalar;
        auto &res_mat = result->data().emplace<T>();
        if constexpr (std::is_floating_point_v<Scalar>) {
          res_mat.resize(mat.size());
          for (size_t i = 0; i < mat.size(); ++i) {
            res_mat[i] = static_cast<Scalar>(
                erf_inv_double(static_cast<double>(mat[i])));
          }
        } else {
          throw std::runtime_error(
              "erf_inv only supports floating point types");
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(erf_inv_nif, 0);

// Indexed add - scatter-add operation
fine::ResourcePtr<EigenTensor>
indexed_add_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
                fine::ResourcePtr<EigenTensor> indices,
                fine::ResourcePtr<EigenTensor> updates,
                std::vector<int64_t> axes) {
  try {
    auto result = fine::make_resource<EigenTensor>();
    result->shape = tensor->shape;

    // Extract indices - handle different types
    std::vector<int64_t> idx_vec;
    std::visit(
        [&](auto &idx_arr) {
          using Scalar = typename std::decay_t<decltype(idx_arr)>::Scalar;
          if constexpr (std::is_integral_v<Scalar>) {
            idx_vec.resize(idx_arr.size());
            for (size_t i = 0; i < idx_arr.size(); ++i) {
              idx_vec[i] = static_cast<int64_t>(idx_arr[i]);
            }
          } else {
            throw std::runtime_error(
                "indexed_add: indices must be integer type");
          }
        },
        indices->data());

    // Infer axes from indices if not provided
    // indices shape is [..., num_axes] where last dim has coordinates
    int indices_rank = indices->shape.size();
    int num_axes = indices->shape[indices_rank - 1];
    if (axes.empty()) {
      axes.resize(num_axes);
      for (int i = 0; i < num_axes; ++i) {
        axes[i] = i;
      }
    }

    size_t num_updates = idx_vec.size() / num_axes;
    int tensor_rank = tensor->shape.size();

    // Calculate tensor strides
    std::vector<size_t> tensor_strides(tensor_rank);
    size_t stride = 1;
    for (int i = tensor_rank - 1; i >= 0; --i) {
      tensor_strides[i] = stride;
      stride *= tensor->shape[i];
    }

    // Calculate update slice shape (non-indexed dimensions)
    std::vector<int64_t> update_slice_shape;
    for (int i = 0; i < tensor_rank; ++i) {
      bool is_indexed = false;
      for (int ax : axes) {
        if (ax == i) {
          is_indexed = true;
          break;
        }
      }
      if (!is_indexed) {
        update_slice_shape.push_back(tensor->shape[i]);
      }
    }

    // Calculate update strides
    size_t update_slice_size = 1;
    for (auto dim : update_slice_shape) {
      update_slice_size *= dim;
    }

    std::visit(
        [&](auto &src_mat) {
          using T = typename std::decay_t<decltype(src_mat)>;
          auto &dst_mat = result->data().emplace<T>();
          dst_mat = src_mat;

          auto &upd_mat = std::get<T>(updates->data());

          // For each update position
          for (size_t i = 0; i < num_updates; ++i) {
            // Get base coordinates from indices
            std::vector<int64_t> base_coords(tensor_rank, 0);
            for (int ax = 0; ax < num_axes; ++ax) {
              int64_t coord = idx_vec[i * num_axes + ax];
              int tensor_ax = axes[ax];

              // Bounds check
              if (coord < 0 || coord >= tensor->shape[tensor_ax]) {
                throw std::runtime_error(
                    "indexed_add: index " + std::to_string(coord) +
                    " out of bounds for axis " + std::to_string(tensor_ax) +
                    " with size " + std::to_string(tensor->shape[tensor_ax]));
              }

              base_coords[tensor_ax] = coord;
            }

            // Iterate over the update slice
            for (size_t slice_idx = 0; slice_idx < update_slice_size;
                 ++slice_idx) {
              // Convert slice index to coordinates in non-indexed dimensions
              std::vector<int64_t> coords = base_coords;
              size_t temp = slice_idx;
              int slice_dim = update_slice_shape.size() - 1;
              for (int dim = tensor_rank - 1; dim >= 0; --dim) {
                bool is_indexed = false;
                for (int ax : axes) {
                  if (ax == dim) {
                    is_indexed = true;
                    break;
                  }
                }
                if (!is_indexed) {
                  coords[dim] = temp % update_slice_shape[slice_dim];
                  temp /= update_slice_shape[slice_dim];
                  slice_dim--;
                }
              }

              // Calculate linear indices
              size_t tensor_linear_idx = 0;
              for (int dim = 0; dim < tensor_rank; ++dim) {
                tensor_linear_idx += coords[dim] * tensor_strides[dim];
              }

              size_t update_linear_idx = i * update_slice_size + slice_idx;

              // Bounds check
              if (tensor_linear_idx >= dst_mat.size() ||
                  update_linear_idx >= upd_mat.size()) {
                throw std::runtime_error("indexed_add: index out of bounds");
              }

              dst_mat[tensor_linear_idx] += upd_mat[update_linear_idx];
            }
          }
        },
        tensor->data());

    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("indexed_add_nif error: ") + e.what());
  }
}
FINE_NIF(indexed_add_nif, 0);

// Indexed put - scatter operation
fine::ResourcePtr<EigenTensor>
indexed_put_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
                fine::ResourcePtr<EigenTensor> indices,
                fine::ResourcePtr<EigenTensor> updates,
                std::vector<int64_t> axes) {
  try {
    auto result = fine::make_resource<EigenTensor>();
    result->shape = tensor->shape;

    // Extract indices - handle different types
    std::vector<int64_t> idx_vec;
    std::visit(
        [&](auto &idx_arr) {
          using Scalar = typename std::decay_t<decltype(idx_arr)>::Scalar;
          if constexpr (std::is_integral_v<Scalar>) {
            idx_vec.resize(idx_arr.size());
            for (size_t i = 0; i < idx_arr.size(); ++i) {
              idx_vec[i] = static_cast<int64_t>(idx_arr[i]);
            }
          } else {
            throw std::runtime_error(
                "indexed_put: indices must be integer type");
          }
        },
        indices->data());

    // Infer axes from indices if not provided
    // indices shape is [..., num_axes] where last dim has coordinates
    int indices_rank = indices->shape.size();
    int num_axes = indices->shape[indices_rank - 1];
    if (axes.empty()) {
      axes.resize(num_axes);
      for (int i = 0; i < num_axes; ++i) {
        axes[i] = i;
      }
    }

    size_t num_updates = idx_vec.size() / num_axes;
    int tensor_rank = tensor->shape.size();

    // Calculate tensor strides
    std::vector<size_t> tensor_strides(tensor_rank);
    size_t stride = 1;
    for (int i = tensor_rank - 1; i >= 0; --i) {
      tensor_strides[i] = stride;
      stride *= tensor->shape[i];
    }

    // Calculate update slice shape (non-indexed dimensions)
    std::vector<int64_t> update_slice_shape;
    for (int i = 0; i < tensor_rank; ++i) {
      bool is_indexed = false;
      for (int ax : axes) {
        if (ax == i) {
          is_indexed = true;
          break;
        }
      }
      if (!is_indexed) {
        update_slice_shape.push_back(tensor->shape[i]);
      }
    }

    // Calculate update strides
    size_t update_slice_size = 1;
    for (auto dim : update_slice_shape) {
      update_slice_size *= dim;
    }

    std::visit(
        [&](auto &src_mat) {
          using T = typename std::decay_t<decltype(src_mat)>;
          auto &dst_mat = result->data().emplace<T>();
          dst_mat = src_mat;

          auto &upd_mat = std::get<T>(updates->data());

          // For each update position
          for (size_t i = 0; i < num_updates; ++i) {
            // Get base coordinates from indices
            std::vector<int64_t> base_coords(tensor_rank, 0);
            for (int ax = 0; ax < num_axes; ++ax) {
              int64_t coord = idx_vec[i * num_axes + ax];
              int tensor_ax = axes[ax];

              // Bounds check
              if (coord < 0 || coord >= tensor->shape[tensor_ax]) {
                throw std::runtime_error(
                    "indexed_put: index " + std::to_string(coord) +
                    " out of bounds for axis " + std::to_string(tensor_ax) +
                    " with size " + std::to_string(tensor->shape[tensor_ax]));
              }

              base_coords[tensor_ax] = coord;
            }

            // Iterate over the update slice
            for (size_t slice_idx = 0; slice_idx < update_slice_size;
                 ++slice_idx) {
              // Convert slice index to coordinates in non-indexed dimensions
              std::vector<int64_t> coords = base_coords;
              size_t temp = slice_idx;
              int slice_dim = update_slice_shape.size() - 1;
              for (int dim = tensor_rank - 1; dim >= 0; --dim) {
                bool is_indexed = false;
                for (int ax : axes) {
                  if (ax == dim) {
                    is_indexed = true;
                    break;
                  }
                }
                if (!is_indexed) {
                  coords[dim] = temp % update_slice_shape[slice_dim];
                  temp /= update_slice_shape[slice_dim];
                  slice_dim--;
                }
              }

              // Calculate linear indices
              size_t tensor_linear_idx = 0;
              for (int dim = 0; dim < tensor_rank; ++dim) {
                tensor_linear_idx += coords[dim] * tensor_strides[dim];
              }

              size_t update_linear_idx = i * update_slice_size + slice_idx;

              // Bounds check
              if (tensor_linear_idx >= dst_mat.size() ||
                  update_linear_idx >= upd_mat.size()) {
                throw std::runtime_error("indexed_put: index out of bounds");
              }

              dst_mat[tensor_linear_idx] = upd_mat[update_linear_idx];
            }
          }
        },
        tensor->data());

    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("indexed_put_nif error: ") + e.what());
  }
}
FINE_NIF(indexed_put_nif, 0);

// Helper to decode constant value (either number or {real, imag} tuple for
// complex)
struct ConstantValue {
  double real;
  double imag;

  // Constructor for real numbers
  ConstantValue(double r) : real(r), imag(0.0) {}

  // Constructor for complex tuple
  ConstantValue(std::tuple<double, double> c)
      : real(std::get<0>(c)), imag(std::get<1>(c)) {}
};

// Fine decoder for ConstantValue - accepts either double or tuple
namespace fine {
template <> struct Decoder<ConstantValue> {
  static ConstantValue decode(ErlNifEnv *env, const ERL_NIF_TERM &term) {
    // Try to decode as tuple first
    int arity;
    const ERL_NIF_TERM *array;
    if (enif_get_tuple(env, term, &arity, &array) && arity == 2) {
      double real, imag;
      if (enif_get_double(env, array[0], &real) &&
          enif_get_double(env, array[1], &imag)) {
        return ConstantValue(std::make_tuple(real, imag));
      }
    }

    // Otherwise decode as number
    double val;
    if (enif_get_double(env, term, &val)) {
      return ConstantValue(val);
    }

    // Try as integer
    long ival;
    if (enif_get_long(env, term, &ival)) {
      return ConstantValue(static_cast<double>(ival));
    }

    // Try as atom (for infinity/nan)
    char atom_buf[256];
    if (enif_get_atom(env, term, atom_buf, sizeof(atom_buf), ERL_NIF_LATIN1)) {
      std::string atom(atom_buf);
      if (atom == "infinity")
        return ConstantValue(std::numeric_limits<double>::infinity());
      if (atom == "neg_infinity")
        return ConstantValue(-std::numeric_limits<double>::infinity());
      if (atom == "nan")
        return ConstantValue(std::numeric_limits<double>::quiet_NaN());
    }

    throw std::runtime_error("Failed to decode ConstantValue");
  }
};
} // namespace fine

// Window operations - sliding window reductions
// Helper to compute output shape for window operations
inline std::vector<int64_t>
compute_window_output_shape(const std::vector<int64_t> &input_shape,
                            const std::vector<int64_t> &window_dims,
                            const std::vector<int64_t> &strides,
                            const std::vector<int64_t> &padding_flat,
                            const std::vector<int64_t> &window_dilations) {

  int rank = input_shape.size();
  std::vector<int64_t> output_shape(rank);

  for (int i = 0; i < rank; ++i) {
    // padding_flat is [low0, high0, low1, high1, ...]
    int64_t pad_low = (padding_flat.size() > i * 2) ? padding_flat[i * 2] : 0;
    int64_t pad_high =
        (padding_flat.size() > i * 2 + 1) ? padding_flat[i * 2 + 1] : 0;
    int64_t padded_size = input_shape[i] + pad_low + pad_high;

    // Effective window size with dilation
    int64_t dilated_window = (window_dims[i] - 1) * window_dilations[i] + 1;

    // Output size: (padded_size - dilated_window) / stride + 1
    output_shape[i] = (padded_size - dilated_window) / strides[i] + 1;
  }

  return output_shape;
}

// Helper macro for window reduction operations
#define WINDOW_REDUCE_SETUP()                                                  \
  auto result = fine::make_resource<EigenTensor>();                            \
  std::vector<int64_t> strides, padding_flat, window_dilations;                \
  if (!opts.empty()) {                                                         \
    if (opts.size() > 0)                                                       \
      strides = std::vector<int64_t>(opts[0].begin(), opts[0].end());          \
    if (opts.size() > 1)                                                       \
      padding_flat = std::vector<int64_t>(opts[1].begin(), opts[1].end());     \
    if (opts.size() > 2)                                                       \
      window_dilations = std::vector<int64_t>(opts[2].begin(), opts[2].end()); \
  }                                                                            \
  if (strides.empty())                                                         \
    strides.resize(window_dims.size(), 1);                                     \
  if (window_dilations.empty())                                                \
    window_dilations.resize(window_dims.size(), 1);                            \
  result->shape = compute_window_output_shape(                                 \
      tensor->shape, window_dims, strides, padding_flat, window_dilations);

fine::ResourcePtr<EigenTensor>
window_sum_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
               std::vector<int64_t> window_dims,
               std::vector<std::vector<int64_t>> opts) {
  WINDOW_REDUCE_SETUP();

  int rank = tensor->shape.size();

  // Compute input strides
  std::vector<size_t> input_strides(rank);
  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    input_strides[i] = stride;
    stride *= tensor->shape[i];
  }

  // Compute output strides
  std::vector<size_t> output_strides(rank);
  stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    output_strides[i] = stride;
    stride *= result->shape[i];
  }

  size_t output_size = stride;

  std::visit(
      [&](auto &src_mat) {
        using T = typename std::decay_t<decltype(src_mat)>;
        using Scalar = typename T::Scalar;
        auto &dst_mat = result->data().emplace<T>();
        dst_mat.resize(output_size);
        dst_mat.setZero();

        // For each output position
        for (size_t out_idx = 0; out_idx < output_size; ++out_idx) {
          // Compute output coordinates from linear index
          std::vector<int64_t> out_coords(rank);
          size_t temp = out_idx;
          for (int d = rank - 1; d >= 0; --d) {
            out_coords[d] = temp % result->shape[d];
            temp /= result->shape[d];
          }

          Scalar sum = 0;

          // Iterate over the window
          std::vector<int64_t> window_coords(rank, 0);
          std::function<void(int)> iterate_window = [&](int dim) {
            if (dim == rank) {
              // Compute input coordinate for this window position
              std::vector<int64_t> in_coords(rank);
              bool valid = true;

              for (int d = 0; d < rank; ++d) {
                int64_t pad_low =
                    (padding_flat.size() > d * 2) ? padding_flat[d * 2] : 0;
                int64_t in_coord = out_coords[d] * strides[d] +
                                   window_coords[d] * window_dilations[d] -
                                   pad_low;

                if (in_coord < 0 || in_coord >= tensor->shape[d]) {
                  valid = false;
                  break;
                }
                in_coords[d] = in_coord;
              }

              if (valid) {
                // Compute linear index in input
                size_t in_idx = 0;
                for (int d = 0; d < rank; ++d) {
                  in_idx += in_coords[d] * input_strides[d];
                }
                sum += src_mat[in_idx];
              }
              return;
            }

            for (int64_t w = 0; w < window_dims[dim]; ++w) {
              window_coords[dim] = w;
              iterate_window(dim + 1);
            }
          };

          iterate_window(0);
          dst_mat[out_idx] = sum;
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(window_sum_nif, 0);

fine::ResourcePtr<EigenTensor>
window_product_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
                   std::vector<int64_t> window_dims,
                   std::vector<std::vector<int64_t>> opts) {
  WINDOW_REDUCE_SETUP();

  int rank = tensor->shape.size();

  std::vector<size_t> input_strides(rank);
  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    input_strides[i] = stride;
    stride *= tensor->shape[i];
  }

  std::vector<size_t> output_strides(rank);
  stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    output_strides[i] = stride;
    stride *= result->shape[i];
  }

  size_t output_size = stride;

  std::visit(
      [&](auto &src_mat) {
        using T = typename std::decay_t<decltype(src_mat)>;
        using Scalar = typename T::Scalar;
        auto &dst_mat = result->data().emplace<T>();
        dst_mat.resize(output_size);

        for (size_t out_idx = 0; out_idx < output_size; ++out_idx) {
          std::vector<int64_t> out_coords(rank);
          size_t temp = out_idx;
          for (int d = rank - 1; d >= 0; --d) {
            out_coords[d] = temp % result->shape[d];
            temp /= result->shape[d];
          }

          Scalar product = 1;

          std::vector<int64_t> window_coords(rank, 0);
          std::function<void(int)> iterate_window = [&](int dim) {
            if (dim == rank) {
              std::vector<int64_t> in_coords(rank);
              bool valid = true;

              for (int d = 0; d < rank; ++d) {
                int64_t pad_low =
                    (padding_flat.size() > d * 2) ? padding_flat[d * 2] : 0;
                int64_t in_coord = out_coords[d] * strides[d] +
                                   window_coords[d] * window_dilations[d] -
                                   pad_low;

                if (in_coord < 0 || in_coord >= tensor->shape[d]) {
                  valid = false;
                  break;
                }
                in_coords[d] = in_coord;
              }

              if (valid) {
                size_t in_idx = 0;
                for (int d = 0; d < rank; ++d) {
                  in_idx += in_coords[d] * input_strides[d];
                }
                product *= src_mat[in_idx];
              }
              return;
            }

            for (int64_t w = 0; w < window_dims[dim]; ++w) {
              window_coords[dim] = w;
              iterate_window(dim + 1);
            }
          };

          iterate_window(0);
          dst_mat[out_idx] = product;
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(window_product_nif, 0);

fine::ResourcePtr<EigenTensor>
window_max_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
               std::vector<int64_t> window_dims,
               std::vector<std::vector<int64_t>> opts) {
  WINDOW_REDUCE_SETUP();

  int rank = tensor->shape.size();

  std::vector<size_t> input_strides(rank);
  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    input_strides[i] = stride;
    stride *= tensor->shape[i];
  }

  std::vector<size_t> output_strides(rank);
  stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    output_strides[i] = stride;
    stride *= result->shape[i];
  }

  size_t output_size = stride;

  std::visit(
      [&](auto &src_mat) {
        using T = typename std::decay_t<decltype(src_mat)>;
        using Scalar = typename T::Scalar;
        auto &dst_mat = result->data().emplace<T>();
        dst_mat.resize(output_size);

        for (size_t out_idx = 0; out_idx < output_size; ++out_idx) {
          std::vector<int64_t> out_coords(rank);
          size_t temp = out_idx;
          for (int d = rank - 1; d >= 0; --d) {
            out_coords[d] = temp % result->shape[d];
            temp /= result->shape[d];
          }

          Scalar max_val;
          bool found_any = false;

          std::vector<int64_t> window_coords(rank, 0);
          std::function<void(int)> iterate_window = [&](int dim) {
            if (dim == rank) {
              std::vector<int64_t> in_coords(rank);
              bool valid = true;

              for (int d = 0; d < rank; ++d) {
                int64_t pad_low =
                    (padding_flat.size() > d * 2) ? padding_flat[d * 2] : 0;
                int64_t in_coord = out_coords[d] * strides[d] +
                                   window_coords[d] * window_dilations[d] -
                                   pad_low;

                if (in_coord < 0 || in_coord >= tensor->shape[d]) {
                  valid = false;
                  break;
                }
                in_coords[d] = in_coord;
              }

              if (valid) {
                size_t in_idx = 0;
                for (int d = 0; d < rank; ++d) {
                  in_idx += in_coords[d] * input_strides[d];
                }
                if constexpr (std::is_same_v<Scalar, std::complex<float>> ||
                              std::is_same_v<Scalar, std::complex<double>>) {
                  // For complex, use magnitude comparison
                  if (!found_any ||
                      std::abs(src_mat[in_idx]) > std::abs(max_val)) {
                    max_val = src_mat[in_idx];
                    found_any = true;
                  }
                } else {
                  if (!found_any || src_mat[in_idx] > max_val) {
                    max_val = src_mat[in_idx];
                    found_any = true;
                  }
                }
              }
              return;
            }

            for (int64_t w = 0; w < window_dims[dim]; ++w) {
              window_coords[dim] = w;
              iterate_window(dim + 1);
            }
          };

          iterate_window(0);
          if (found_any) {
            dst_mat[out_idx] = max_val;
          } else {
            // No valid elements in window - use type's min value
            if constexpr (std::is_integral_v<Scalar>) {
              dst_mat[out_idx] = std::numeric_limits<Scalar>::lowest();
            } else if constexpr (std::is_floating_point_v<Scalar>) {
              dst_mat[out_idx] = -std::numeric_limits<Scalar>::infinity();
            } else {
              dst_mat[out_idx] = Scalar(0);
            }
          }
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(window_max_nif, 0);

fine::ResourcePtr<EigenTensor>
window_min_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
               std::vector<int64_t> window_dims,
               std::vector<std::vector<int64_t>> opts) {
  WINDOW_REDUCE_SETUP();

  int rank = tensor->shape.size();

  std::vector<size_t> input_strides(rank);
  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    input_strides[i] = stride;
    stride *= tensor->shape[i];
  }

  std::vector<size_t> output_strides(rank);
  stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    output_strides[i] = stride;
    stride *= result->shape[i];
  }

  size_t output_size = stride;

  std::visit(
      [&](auto &src_mat) {
        using T = typename std::decay_t<decltype(src_mat)>;
        using Scalar = typename T::Scalar;
        auto &dst_mat = result->data().emplace<T>();
        dst_mat.resize(output_size);

        for (size_t out_idx = 0; out_idx < output_size; ++out_idx) {
          std::vector<int64_t> out_coords(rank);
          size_t temp = out_idx;
          for (int d = rank - 1; d >= 0; --d) {
            out_coords[d] = temp % result->shape[d];
            temp /= result->shape[d];
          }

          Scalar min_val;
          bool found_any = false;

          std::vector<int64_t> window_coords(rank, 0);
          std::function<void(int)> iterate_window = [&](int dim) {
            if (dim == rank) {
              std::vector<int64_t> in_coords(rank);
              bool valid = true;

              for (int d = 0; d < rank; ++d) {
                int64_t pad_low =
                    (padding_flat.size() > d * 2) ? padding_flat[d * 2] : 0;
                int64_t in_coord = out_coords[d] * strides[d] +
                                   window_coords[d] * window_dilations[d] -
                                   pad_low;

                if (in_coord < 0 || in_coord >= tensor->shape[d]) {
                  valid = false;
                  break;
                }
                in_coords[d] = in_coord;
              }

              if (valid) {
                size_t in_idx = 0;
                for (int d = 0; d < rank; ++d) {
                  in_idx += in_coords[d] * input_strides[d];
                }
                if constexpr (std::is_same_v<Scalar, std::complex<float>> ||
                              std::is_same_v<Scalar, std::complex<double>>) {
                  // For complex, use magnitude comparison
                  if (!found_any ||
                      std::abs(src_mat[in_idx]) < std::abs(min_val)) {
                    min_val = src_mat[in_idx];
                    found_any = true;
                  }
                } else {
                  if (!found_any || src_mat[in_idx] < min_val) {
                    min_val = src_mat[in_idx];
                    found_any = true;
                  }
                }
              }
              return;
            }

            for (int64_t w = 0; w < window_dims[dim]; ++w) {
              window_coords[dim] = w;
              iterate_window(dim + 1);
            }
          };

          iterate_window(0);
          if (found_any) {
            dst_mat[out_idx] = min_val;
          } else {
            // No valid elements in window - use type's max value
            if constexpr (std::is_integral_v<Scalar>) {
              dst_mat[out_idx] = std::numeric_limits<Scalar>::max();
            } else if constexpr (std::is_floating_point_v<Scalar>) {
              dst_mat[out_idx] = std::numeric_limits<Scalar>::infinity();
            } else {
              dst_mat[out_idx] = Scalar(0);
            }
          }
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(window_min_nif, 0);

fine::ResourcePtr<EigenTensor> window_scatter_max_nif(
    ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
    fine::ResourcePtr<EigenTensor> source, ConstantValue init_value,
    std::vector<int64_t> window_dims, std::vector<std::vector<int64_t>> opts) {
  auto result = fine::make_resource<EigenTensor>();

  std::vector<int64_t> strides, padding_flat, window_dilations;
  if (!opts.empty()) {
    if (opts.size() > 0)
      strides = std::vector<int64_t>(opts[0].begin(), opts[0].end());
    if (opts.size() > 1)
      padding_flat = std::vector<int64_t>(opts[1].begin(), opts[1].end());
    if (opts.size() > 2)
      window_dilations = std::vector<int64_t>(opts[2].begin(), opts[2].end());
  }
  if (strides.empty())
    strides.resize(window_dims.size(), 1);
  if (window_dilations.empty())
    window_dilations.resize(window_dims.size(), 1);

  // Output shape is same as tensor shape
  result->shape = tensor->shape;
  int rank = tensor->shape.size();

  std::vector<size_t> tensor_strides(rank);
  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    tensor_strides[i] = stride;
    stride *= tensor->shape[i];
  }
  size_t tensor_size = stride;

  std::vector<size_t> source_strides(rank);
  stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    source_strides[i] = stride;
    stride *= source->shape[i];
  }
  size_t source_size = stride;

  std::visit(
      [&](auto &tensor_mat) {
        using T = typename std::decay_t<decltype(tensor_mat)>;
        using Scalar = typename T::Scalar;
        auto &dst_mat = result->data().emplace<T>();
        dst_mat.resize(tensor_size);

        // Initialize with init_value
        for (size_t i = 0; i < tensor_size; ++i) {
          if constexpr (std::is_same_v<Scalar, std::complex<float>>) {
            dst_mat[i] = std::complex<float>(init_value.real, init_value.imag);
          } else if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
            dst_mat[i] = std::complex<double>(init_value.real, init_value.imag);
          } else {
            dst_mat[i] = static_cast<Scalar>(init_value.real);
          }
        }

        // For each position in source tensor, find the max in the corresponding
        // window and scatter the source value to that position
        std::visit(
            [&](auto &source_mat) {
              using SourceScalar =
                  typename std::decay_t<decltype(source_mat)>::Scalar;

              // Only process if types match
              if constexpr (std::is_same_v<Scalar, SourceScalar>) {
                for (size_t src_idx = 0; src_idx < source_size; ++src_idx) {
                  // Compute source coordinates (corresponds to a window)
                  std::vector<int64_t> src_coords(rank);
                  size_t temp = src_idx;
                  for (int d = rank - 1; d >= 0; --d) {
                    src_coords[d] = temp % source->shape[d];
                    temp /= source->shape[d];
                  }

                  // Find the maximum value and its position in this window
                  Scalar max_val;
                  std::vector<int64_t> max_pos(rank);
                  bool found_any = false;

                  std::vector<int64_t> window_coords(rank, 0);
                  std::function<void(int)> iterate_window = [&](int dim) {
                    if (dim == rank) {
                      // Compute input coordinate for this window position
                      std::vector<int64_t> in_coords(rank);
                      bool valid = true;

                      for (int d = 0; d < rank; ++d) {
                        int64_t pad_low = (padding_flat.size() > d * 2)
                                              ? padding_flat[d * 2]
                                              : 0;
                        int64_t in_coord =
                            src_coords[d] * strides[d] +
                            window_coords[d] * window_dilations[d] - pad_low;

                        if (in_coord < 0 || in_coord >= tensor->shape[d]) {
                          valid = false;
                          break;
                        }
                        in_coords[d] = in_coord;
                      }

                      if (valid) {
                        size_t in_idx = 0;
                        for (int d = 0; d < rank; ++d) {
                          in_idx += in_coords[d] * tensor_strides[d];
                        }

                        if constexpr (std::is_same_v<Scalar,
                                                     std::complex<float>> ||
                                      std::is_same_v<Scalar,
                                                     std::complex<double>>) {
                          if (!found_any || std::abs(tensor_mat[in_idx]) >=
                                                std::abs(max_val)) {
                            max_val = tensor_mat[in_idx];
                            max_pos = in_coords;
                            found_any = true;
                          }
                        } else {
                          if (!found_any || tensor_mat[in_idx] >= max_val) {
                            max_val = tensor_mat[in_idx];
                            max_pos = in_coords;
                            found_any = true;
                          }
                        }
                      }
                      return;
                    }

                    for (int64_t w = 0; w < window_dims[dim]; ++w) {
                      window_coords[dim] = w;
                      iterate_window(dim + 1);
                    }
                  };

                  iterate_window(0);

                  // Scatter source value to the max position (add if
                  // overlapping)
                  if (found_any) {
                    size_t out_idx = 0;
                    for (int d = 0; d < rank; ++d) {
                      out_idx += max_pos[d] * tensor_strides[d];
                    }
                    dst_mat[out_idx] += source_mat[src_idx];
                  }
                }
              }
            },
            source->data());
      },
      tensor->data());

  return result;
}
FINE_NIF(window_scatter_max_nif, 0);

fine::ResourcePtr<EigenTensor> window_scatter_min_nif(
    ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
    fine::ResourcePtr<EigenTensor> source, ConstantValue init_value,
    std::vector<int64_t> window_dims, std::vector<std::vector<int64_t>> opts) {
  auto result = fine::make_resource<EigenTensor>();

  std::vector<int64_t> strides, padding_flat, window_dilations;
  if (!opts.empty()) {
    if (opts.size() > 0)
      strides = std::vector<int64_t>(opts[0].begin(), opts[0].end());
    if (opts.size() > 1)
      padding_flat = std::vector<int64_t>(opts[1].begin(), opts[1].end());
    if (opts.size() > 2)
      window_dilations = std::vector<int64_t>(opts[2].begin(), opts[2].end());
  }
  if (strides.empty())
    strides.resize(window_dims.size(), 1);
  if (window_dilations.empty())
    window_dilations.resize(window_dims.size(), 1);

  result->shape = tensor->shape;
  int rank = tensor->shape.size();

  std::vector<size_t> tensor_strides(rank);
  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    tensor_strides[i] = stride;
    stride *= tensor->shape[i];
  }
  size_t tensor_size = stride;

  std::vector<size_t> source_strides(rank);
  stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    source_strides[i] = stride;
    stride *= source->shape[i];
  }
  size_t source_size = stride;

  std::visit(
      [&](auto &tensor_mat) {
        using T = typename std::decay_t<decltype(tensor_mat)>;
        using Scalar = typename T::Scalar;
        auto &dst_mat = result->data().emplace<T>();
        dst_mat.resize(tensor_size);

        // Initialize with init_value
        for (size_t i = 0; i < tensor_size; ++i) {
          if constexpr (std::is_same_v<Scalar, std::complex<float>>) {
            dst_mat[i] = std::complex<float>(init_value.real, init_value.imag);
          } else if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
            dst_mat[i] = std::complex<double>(init_value.real, init_value.imag);
          } else {
            dst_mat[i] = static_cast<Scalar>(init_value.real);
          }
        }

        // For each position in source, scatter to corresponding window in
        // output Assume source and tensor have the same type
        std::visit(
            [&](auto &source_mat) {
              using SourceScalar =
                  typename std::decay_t<decltype(source_mat)>::Scalar;

              // Only process if types match
              if constexpr (std::is_same_v<Scalar, SourceScalar>) {
                for (size_t src_idx = 0; src_idx < source_size; ++src_idx) {
                  // Compute source coordinates (corresponds to a window)
                  std::vector<int64_t> src_coords(rank);
                  size_t temp = src_idx;
                  for (int d = rank - 1; d >= 0; --d) {
                    src_coords[d] = temp % source->shape[d];
                    temp /= source->shape[d];
                  }

                  // Find the minimum value and its position in this window
                  Scalar min_val;
                  std::vector<int64_t> min_pos(rank);
                  bool found_any = false;

                  std::vector<int64_t> window_coords(rank, 0);
                  std::function<void(int)> iterate_window = [&](int dim) {
                    if (dim == rank) {
                      // Compute input coordinate for this window position
                      std::vector<int64_t> in_coords(rank);
                      bool valid = true;

                      for (int d = 0; d < rank; ++d) {
                        int64_t pad_low = (padding_flat.size() > d * 2)
                                              ? padding_flat[d * 2]
                                              : 0;
                        int64_t in_coord =
                            src_coords[d] * strides[d] +
                            window_coords[d] * window_dilations[d] - pad_low;

                        if (in_coord < 0 || in_coord >= tensor->shape[d]) {
                          valid = false;
                          break;
                        }
                        in_coords[d] = in_coord;
                      }

                      if (valid) {
                        size_t in_idx = 0;
                        for (int d = 0; d < rank; ++d) {
                          in_idx += in_coords[d] * tensor_strides[d];
                        }

                        if constexpr (std::is_same_v<Scalar,
                                                     std::complex<float>> ||
                                      std::is_same_v<Scalar,
                                                     std::complex<double>>) {
                          if (!found_any || std::abs(tensor_mat[in_idx]) <=
                                                std::abs(min_val)) {
                            min_val = tensor_mat[in_idx];
                            min_pos = in_coords;
                            found_any = true;
                          }
                        } else {
                          if (!found_any || tensor_mat[in_idx] <= min_val) {
                            min_val = tensor_mat[in_idx];
                            min_pos = in_coords;
                            found_any = true;
                          }
                        }
                      }
                      return;
                    }

                    for (int64_t w = 0; w < window_dims[dim]; ++w) {
                      window_coords[dim] = w;
                      iterate_window(dim + 1);
                    }
                  };

                  iterate_window(0);

                  // Scatter source value to the min position (add if
                  // overlapping)
                  if (found_any) {
                    size_t out_idx = 0;
                    for (int d = 0; d < rank; ++d) {
                      out_idx += min_pos[d] * tensor_strides[d];
                    }
                    dst_mat[out_idx] += source_mat[src_idx];
                  }
                }
              }
            },
            source->data());
      },
      tensor->data());

  return result;
}
FINE_NIF(window_scatter_min_nif, 0);

// ── FFT helpers (calls through pluggable nx_eigen_fft.h interface) ───────────

// Compute stride / batch dimensions for operating along a single axis
// of a multi-dimensional tensor stored in row-major (C) order.
//
// Given shape [d0, d1, ..., d_{n-1}] and target axis k:
//   outer = d0 * d1 * ... * d_{k-1}          (product of dims before axis)
//   n     = d_k                               (size of the axis)
//   inner = d_{k+1} * ... * d_{n-1}           (product of dims after axis)
//
// The element at multi-index [i0, ..., i_{n-1}] is stored at flat offset:
//   outer_idx * (n * inner) + pos * inner + inner_idx
// where outer_idx ∈ [0, outer), pos ∈ [0, n), inner_idx ∈ [0, inner).

struct AxisGeometry {
  int64_t outer; // product of dims before the axis
  int64_t n;     // length of the axis itself
  int64_t inner; // product of dims after the axis
};

static AxisGeometry axis_geometry(const std::vector<int64_t> &shape,
                                  int64_t axis) {
  int64_t ndim = static_cast<int64_t>(shape.size());
  if (axis < 0)
    axis += ndim;
  if (axis < 0 || axis >= ndim)
    throw std::runtime_error("fft: axis out of range");

  AxisGeometry g;
  g.n = shape[axis];
  g.outer = 1;
  for (int64_t i = 0; i < axis; ++i)
    g.outer *= shape[i];
  g.inner = 1;
  for (int64_t i = axis + 1; i < ndim; ++i)
    g.inner *= shape[i];
  return g;
}

enum class FftDirection { Forward, Inverse };

// Run 1-D complex-to-complex FFT (forward or inverse) along one axis.
// Template version for both float and double precision.
template <typename T>
static void fft_along_axis_t(const std::complex<T> *in_buf,
                             std::complex<T> *out_buf,
                             const AxisGeometry &geom, int64_t fft_length,
                             FftDirection direction) {
  // Temporary contiguous buffers for a single 1-D transform
  std::vector<std::complex<T>> in_vec(fft_length, {T(0), T(0)});
  std::vector<std::complex<T>> out_vec(fft_length);

  int64_t copy_len = std::min(geom.n, fft_length);

  for (int64_t o = 0; o < geom.outer; ++o) {
    for (int64_t i = 0; i < geom.inner; ++i) {
      // Gather the 1-D slice into the contiguous buffer
      for (int64_t p = 0; p < copy_len; ++p)
        in_vec[p] = in_buf[o * (geom.n * geom.inner) + p * geom.inner + i];
      // Zero-pad if fft_length > axis size
      for (int64_t p = copy_len; p < fft_length; ++p)
        in_vec[p] = {T(0), T(0)};

      int rc;
      if constexpr (std::is_same_v<T, float>) {
        if (direction == FftDirection::Forward)
          rc = nx_eigen_fft_forward_f32(
              reinterpret_cast<const float *>(in_vec.data()),
              reinterpret_cast<float *>(out_vec.data()),
              static_cast<int>(fft_length));
        else
          rc = nx_eigen_fft_inverse_f32(
              reinterpret_cast<const float *>(in_vec.data()),
              reinterpret_cast<float *>(out_vec.data()),
              static_cast<int>(fft_length));
      } else {
        if (direction == FftDirection::Forward)
          rc = nx_eigen_fft_forward_f64(
              reinterpret_cast<const double *>(in_vec.data()),
              reinterpret_cast<double *>(out_vec.data()),
              static_cast<int>(fft_length));
        else
          rc = nx_eigen_fft_inverse_f64(
              reinterpret_cast<const double *>(in_vec.data()),
              reinterpret_cast<double *>(out_vec.data()),
              static_cast<int>(fft_length));
      }

      if (rc != 0)
        throw std::runtime_error(
            "FFT operation failed (rc=" + std::to_string(rc) +
            "). Is FFT support compiled in? "
            "See NX_EIGEN_FFT_LIB / NX_EIGEN_FFT_SO in the README.");

      // Scatter back
      for (int64_t p = 0; p < fft_length; ++p)
        out_buf[o * (fft_length * geom.inner) + p * geom.inner + i] =
            out_vec[p];
    }
  }
}

fine::ResourcePtr<EigenTensor> fft_nif(ErlNifEnv *env,
                                       fine::ResourcePtr<EigenTensor> tensor,
                                       int64_t length, int64_t axis) {
  (void)env;
  auto geom = axis_geometry(tensor->shape, axis);
  int64_t fft_length = length;

  // Build output shape (axis dimension becomes fft_length)
  auto out_shape = tensor->shape;
  int64_t ndim = static_cast<int64_t>(out_shape.size());
  int64_t real_axis = axis < 0 ? axis + ndim : axis;
  out_shape[real_axis] = fft_length;

  size_t out_elems = 1;
  for (auto d : out_shape)
    out_elems *= d;

  auto result = fine::make_resource<EigenTensor>();
  result->shape = out_shape;

  // Input is guaranteed to be complex (upcasted in Elixir)
  // Get direct pointer to data - no copy needed
  if (auto *c128_arr = std::get_if<FlatArray<std::complex<double>>>(&tensor->data())) {
    std::vector<std::complex<double>> out_buf(out_elems);
    fft_along_axis_t<double>(c128_arr->data(), out_buf.data(), geom, fft_length,
                            FftDirection::Forward);
    auto &res_arr = result->data().emplace<FlatArray<std::complex<double>>>();
    res_arr.resize(out_elems);
    std::memcpy(res_arr.data(), out_buf.data(),
                out_elems * sizeof(std::complex<double>));
  } else if (auto *c64_arr = std::get_if<FlatArray<std::complex<float>>>(&tensor->data())) {
    std::vector<std::complex<float>> out_buf(out_elems);
    fft_along_axis_t<float>(c64_arr->data(), out_buf.data(), geom, fft_length,
                           FftDirection::Forward);
    auto &res_arr = result->data().emplace<FlatArray<std::complex<float>>>();
    res_arr.resize(out_elems);
    std::memcpy(res_arr.data(), out_buf.data(),
                out_elems * sizeof(std::complex<float>));
  } else {
    throw std::runtime_error("FFT input must be complex (c64 or c128)");
  }

  return result;
}
FINE_NIF(fft_nif, 0);

fine::ResourcePtr<EigenTensor> ifft_nif(ErlNifEnv *env,
                                        fine::ResourcePtr<EigenTensor> tensor,
                                        int64_t length, int64_t axis) {
  (void)env;
  auto geom = axis_geometry(tensor->shape, axis);
  int64_t fft_length = length;

  auto out_shape = tensor->shape;
  int64_t ndim = static_cast<int64_t>(out_shape.size());
  int64_t real_axis = axis < 0 ? axis + ndim : axis;
  out_shape[real_axis] = fft_length;

  size_t out_elems = 1;
  for (auto d : out_shape)
    out_elems *= d;

  auto result = fine::make_resource<EigenTensor>();
  result->shape = out_shape;

  // Input is guaranteed to be complex (upcasted in Elixir)
  // Get direct pointer to data - no copy needed
  if (auto *c128_arr = std::get_if<FlatArray<std::complex<double>>>(&tensor->data())) {
    std::vector<std::complex<double>> out_buf(out_elems);
    fft_along_axis_t<double>(c128_arr->data(), out_buf.data(), geom, fft_length,
                            FftDirection::Inverse);
    // The interface returns unnormalised IDFT – divide by N
    double inv_n = 1.0 / static_cast<double>(fft_length);
    for (size_t i = 0; i < out_elems; ++i)
      out_buf[i] *= inv_n;
    auto &res_arr = result->data().emplace<FlatArray<std::complex<double>>>();
    res_arr.resize(out_elems);
    std::memcpy(res_arr.data(), out_buf.data(),
                out_elems * sizeof(std::complex<double>));
  } else if (auto *c64_arr = std::get_if<FlatArray<std::complex<float>>>(&tensor->data())) {
    std::vector<std::complex<float>> out_buf(out_elems);
    fft_along_axis_t<float>(c64_arr->data(), out_buf.data(), geom, fft_length,
                           FftDirection::Inverse);
    // The interface returns unnormalised IDFT – divide by N
    float inv_n = 1.0f / static_cast<float>(fft_length);
    for (size_t i = 0; i < out_elems; ++i)
      out_buf[i] *= inv_n;
    auto &res_arr = result->data().emplace<FlatArray<std::complex<float>>>();
    res_arr.resize(out_elems);
    std::memcpy(res_arr.data(), out_buf.data(),
                out_elems * sizeof(std::complex<float>));
  } else {
    throw std::runtime_error("IFFT input must be complex (c64 or c128)");
  }

  return result;
}
FINE_NIF(ifft_nif, 0);

// Helper function to parse convolution options
struct ConvOptions {
  std::vector<int64_t> strides;
  std::vector<std::pair<int64_t, int64_t>> padding;
  std::vector<int64_t> input_dilation;
  std::vector<int64_t> kernel_dilation;
  int64_t feature_group_size = 1;
  int64_t batch_group_size = 1;
  std::vector<int64_t> input_permutation;
  std::vector<int64_t> kernel_permutation;
  std::vector<int64_t> output_permutation;
};

static ConvOptions parse_conv_options(ErlNifEnv *env, ERL_NIF_TERM opts_term) {
  ConvOptions opts;

  // Helper to get a key from keyword list
  auto get_keyword = [env, opts_term](const char *key) -> ERL_NIF_TERM {
    ERL_NIF_TERM value;
    ERL_NIF_TERM atom = enif_make_atom(env, key);
    if (enif_get_map_value(env, opts_term, atom, &value)) {
      return value;
    }
    // Try as list (keyword list)
    ERL_NIF_TERM list = opts_term;
    ERL_NIF_TERM head, tail;
    while (enif_get_list_cell(env, list, &head, &tail)) {
      const ERL_NIF_TERM *tuple;
      int arity;
      if (enif_get_tuple(env, head, &arity, &tuple) && arity == 2) {
        char atom_buf[256];
        if (enif_get_atom(env, tuple[0], atom_buf, sizeof(atom_buf),
                          ERL_NIF_LATIN1)) {
          if (strcmp(atom_buf, key) == 0) {
            return tuple[1];
          }
        }
      }
      list = tail;
    }
    return 0;
  };

  // Helper to parse list of integers
  auto parse_int_list = [env](ERL_NIF_TERM term) -> std::vector<int64_t> {
    std::vector<int64_t> result;
    ERL_NIF_TERM list = term;
    ERL_NIF_TERM head, tail;
    while (enif_get_list_cell(env, list, &head, &tail)) {
      long val;
      if (enif_get_long(env, head, &val)) {
        result.push_back(static_cast<int64_t>(val));
      }
      list = tail;
    }
    return result;
  };

  // Helper to parse list of tuples (for padding)
  auto parse_padding_list =
      [env](ERL_NIF_TERM term) -> std::vector<std::pair<int64_t, int64_t>> {
    std::vector<std::pair<int64_t, int64_t>> result;
    ERL_NIF_TERM list = term;
    ERL_NIF_TERM head, tail;
    while (enif_get_list_cell(env, list, &head, &tail)) {
      const ERL_NIF_TERM *tuple;
      int arity;
      if (enif_get_tuple(env, head, &arity, &tuple) && arity == 2) {
        long left, right;
        if (enif_get_long(env, tuple[0], &left) &&
            enif_get_long(env, tuple[1], &right)) {
          result.push_back(
              {static_cast<int64_t>(left), static_cast<int64_t>(right)});
        }
      }
      list = tail;
    }
    return result;
  };

  // Parse each option
  ERL_NIF_TERM term;

  if ((term = get_keyword("strides"))) {
    opts.strides = parse_int_list(term);
  }

  if ((term = get_keyword("padding"))) {
    opts.padding = parse_padding_list(term);
  }

  if ((term = get_keyword("input_dilation"))) {
    opts.input_dilation = parse_int_list(term);
  }

  if ((term = get_keyword("kernel_dilation"))) {
    opts.kernel_dilation = parse_int_list(term);
  }

  if ((term = get_keyword("feature_group_size"))) {
    long val;
    if (enif_get_long(env, term, &val)) {
      opts.feature_group_size = static_cast<int64_t>(val);
    }
  }

  if ((term = get_keyword("batch_group_size"))) {
    long val;
    if (enif_get_long(env, term, &val)) {
      opts.batch_group_size = static_cast<int64_t>(val);
    }
  }

  if ((term = get_keyword("input_permutation"))) {
    opts.input_permutation = parse_int_list(term);
  }

  if ((term = get_keyword("kernel_permutation"))) {
    opts.kernel_permutation = parse_int_list(term);
  }

  if ((term = get_keyword("output_permutation"))) {
    opts.output_permutation = parse_int_list(term);
  }

  return opts;
}

// Helper to transpose a flat tensor according to a permutation
// perm[i] tells us which source dimension goes to destination dimension i
template <typename Scalar>
auto transpose_tensor(const FlatArray<Scalar> &src_arr,
                      const std::vector<int64_t> &src_shape,
                      const std::vector<int64_t> &perm)
    -> std::pair<FlatArray<Scalar>, std::vector<int64_t>> {
  // Compute destination shape
  std::vector<int64_t> dst_shape(src_shape.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    dst_shape[i] = src_shape[perm[i]];
  }

  // Compute source and destination strides
  int rank = src_shape.size();
  std::vector<size_t> src_strides(rank), dst_strides(rank);
  size_t src_stride = 1, dst_stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    src_strides[i] = src_stride;
    dst_strides[i] = dst_stride;
    src_stride *= src_shape[i];
    dst_stride *= dst_shape[i];
  }

  size_t total = src_arr.size();
  FlatArray<Scalar> dst_arr;
  dst_arr.resize(total);

  // Iterate through all elements
  std::vector<int64_t> src_coords(rank);
  std::function<void(int)> iterate_dims;
  iterate_dims = [&](int dim) {
    if (dim == rank) {
      // Compute source index
      size_t src_idx = 0;
      for (int i = 0; i < rank; ++i) {
        src_idx += src_coords[i] * src_strides[i];
      }

      // Compute destination index by applying permutation
      size_t dst_idx = 0;
      for (int i = 0; i < rank; ++i) {
        // dst dimension i gets value from src dimension perm[i]
        dst_idx += src_coords[perm[i]] * dst_strides[i];
      }

      dst_arr[dst_idx] = src_arr[src_idx];
      return;
    }

    for (int64_t i = 0; i < src_shape[dim]; ++i) {
      src_coords[dim] = i;
      iterate_dims(dim + 1);
    }
  };

  iterate_dims(0);
  return std::make_pair(dst_arr, dst_shape);
}

// Convolution implementation
static ERL_NIF_TERM conv_nif(ErlNifEnv *env, int argc,
                             const ERL_NIF_TERM argv[]) {
  if (argc != 3) {
    return enif_make_badarg(env);
  }

  try {
    // Decode tensor resources using Fine's decoder
    auto tensor = fine::decode<fine::ResourcePtr<EigenTensor>>(env, argv[0]);
    auto kernel = fine::decode<fine::ResourcePtr<EigenTensor>>(env, argv[1]);

    // Parse options
    ConvOptions opts = parse_conv_options(env, argv[2]);

    auto result = fine::make_resource<EigenTensor>();

    int rank = tensor->shape.size();
    int kernel_rank = kernel->shape.size();

    // Validate inputs
    if (rank < 3 || kernel_rank < 3) {
      throw std::runtime_error("conv requires at least 3D tensors");
    }

    // Helper to compute inverse permutation (used for output permutation)
    auto invert_permutation =
        [](const std::vector<int64_t> &perm) -> std::vector<int64_t> {
      std::vector<int64_t> inv(perm.size());
      for (size_t i = 0; i < perm.size(); ++i) {
        inv[perm[i]] = i;
      }
      return inv;
    };

    // Helper to apply permutation to shape
    auto permute_shape =
        [](const std::vector<int64_t> &shape,
           const std::vector<int64_t> &perm) -> std::vector<int64_t> {
      std::vector<int64_t> result(shape.size());
      for (size_t i = 0; i < perm.size(); ++i) {
        result[i] = shape[perm[i]];
      }
      return result;
    };

    // Get logical shapes by applying permutations to physical shapes
    // Physical shapes are what's stored in tensor->shape
    std::vector<int64_t> logical_in_shape =
        opts.input_permutation.empty()
            ? tensor->shape
            : permute_shape(tensor->shape, opts.input_permutation);

    std::vector<int64_t> logical_kernel_shape =
        opts.kernel_permutation.empty()
            ? kernel->shape
            : permute_shape(kernel->shape, opts.kernel_permutation);

    // Extract dimensions from logical shapes
    // Input: [batch, in_channels, spatial_dims...]
    // Kernel: [out_channels, in_channels/feature_groups, spatial_dims...]
    int64_t batch_size = logical_in_shape[0];
    int64_t out_channels = logical_kernel_shape[0];

    int spatial_dims = rank - 2;

    // Calculate output spatial dimensions (in logical space)
    std::vector<int64_t> logical_out_shape = {batch_size / opts.batch_group_size,
                                              out_channels};

    for (int i = 0; i < spatial_dims; ++i) {
      int64_t in_size = logical_in_shape[i + 2];
      int64_t kernel_size = logical_kernel_shape[i + 2];
      int64_t stride = opts.strides.empty() ? 1 : opts.strides[i];
      int64_t input_dil =
          opts.input_dilation.empty() ? 1 : opts.input_dilation[i];
      int64_t kernel_dil =
          opts.kernel_dilation.empty() ? 1 : opts.kernel_dilation[i];
      int64_t pad_left = opts.padding.empty() ? 0 : opts.padding[i].first;
      int64_t pad_right = opts.padding.empty() ? 0 : opts.padding[i].second;

      // Effective input/kernel sizes with dilation
      int64_t dilated_in_size = (in_size - 1) * input_dil + 1;
      int64_t dilated_kernel_size = (kernel_size - 1) * kernel_dil + 1;

      // Output size formula
      int64_t out_size =
          (dilated_in_size + pad_left + pad_right - dilated_kernel_size) /
              stride +
          1;

      // Validate output dimension
      if (out_size <= 0) {
        throw std::runtime_error(
            "Invalid convolution output dimension " + std::to_string(out_size) +
            " (spatial dim " + std::to_string(i) +
            "): " + "input=" + std::to_string(in_size) +
            ", kernel=" + std::to_string(kernel_size) +
            ", stride=" + std::to_string(stride) + ", padding=(" +
            std::to_string(pad_left) + "," + std::to_string(pad_right) + ")");
      }

      logical_out_shape.push_back(out_size);
    }

    // Convert logical output shape to physical output shape
    std::vector<int64_t> physical_out_shape;
    if (opts.output_permutation.empty()) {
      physical_out_shape = logical_out_shape;
    } else {
      // Apply inverse of output permutation to get physical shape
      std::vector<int64_t> inv_output_perm =
          invert_permutation(opts.output_permutation);
      physical_out_shape = permute_shape(logical_out_shape, inv_output_perm);
    }

    result->shape = physical_out_shape;

    // Transpose input and kernel to canonical layout if needed
    // Canonical layout: Input [batch, channels, spatial...], Kernel [out_ch,
    // in_ch, spatial...]
    std::visit(
        [&](auto &tensor_arr) {
          using InputScalar =
              typename std::decay_t<decltype(tensor_arr)>::Scalar;

          // Transpose input to canonical layout if permuted
          FlatArray<InputScalar> canonical_input_arr;
          std::vector<int64_t> canonical_input_shape;
          if (opts.input_permutation.empty()) {
            canonical_input_arr = tensor_arr;
            canonical_input_shape = tensor->shape;
          } else {
            auto [transposed_arr, transposed_shape] = transpose_tensor(
                tensor_arr, tensor->shape, opts.input_permutation);
            canonical_input_arr = std::move(transposed_arr);
            canonical_input_shape = std::move(transposed_shape);
          }

          // Transpose kernel to canonical layout if permuted
          auto &kernel_arr = std::get<FlatArray<InputScalar>>(kernel->data());
          FlatArray<InputScalar> canonical_kernel_arr;
          std::vector<int64_t> canonical_kernel_shape;
          if (opts.kernel_permutation.empty()) {
            canonical_kernel_arr = kernel_arr;
            canonical_kernel_shape = kernel->shape;
          } else {
            auto [transposed_arr, transposed_shape] = transpose_tensor(
                kernel_arr, kernel->shape, opts.kernel_permutation);
            canonical_kernel_arr = std::move(transposed_arr);
            canonical_kernel_shape = std::move(transposed_shape);
          }

          // NOW WORKING ON CANONICAL LAYOUT
          // canonical_input_arr and canonical_kernel_arr are already transposed
          // to canonical layout

          // Extract canonical dimensions
          int64_t batch_size_can = canonical_input_shape[0];
          int64_t out_channels_can = canonical_kernel_shape[0];
          int64_t kernel_channels_can = canonical_kernel_shape[1];

          // Determine output type (floating point version of input)
          using OutputScalar = typename std::conditional<
              std::is_same_v<InputScalar, std::complex<float>> ||
                  std::is_same_v<InputScalar, std::complex<double>>,
              InputScalar, // Complex types stay complex
              typename std::conditional<(sizeof(InputScalar) > 4 ||
                                         std::is_same_v<InputScalar, double>),
                                        double, // Use double for large or
                                                // double inputs
                                        float   // Use float for everything else
                                        >::type>::type;

          // Calculate canonical output shape
          const int64_t out_batch_size =
              batch_size_can / opts.batch_group_size;
          std::vector<int64_t> canonical_out_shape = {out_batch_size,
                                                      out_channels_can};
          for (int i = 0; i < spatial_dims; ++i) {
            canonical_out_shape.push_back(logical_out_shape[i + 2]);
          }

          size_t canonical_out_size = 1;
          for (auto dim : canonical_out_shape) {
            if (dim > 0 && canonical_out_size > SIZE_MAX / dim) {
              throw std::runtime_error(
                  "Convolution output size overflow: result tensor too large");
            }
            canonical_out_size *= dim;
          }

          if (canonical_out_size >
              static_cast<size_t>(std::numeric_limits<Eigen::Index>::max())) {
            throw std::runtime_error(
                "Convolution output size exceeds maximum: " +
                std::to_string(canonical_out_size));
          }

          FlatArray<OutputScalar> canonical_out_arr;
          canonical_out_arr.resize(canonical_out_size);
          canonical_out_arr.setZero();

          // Compute strides for canonical layout
          std::vector<size_t> in_strides(rank);
          in_strides[rank - 1] = 1;
          for (int i = rank - 2; i >= 0; --i) {
            in_strides[i] = in_strides[i + 1] * canonical_input_shape[i + 1];
          }

          std::vector<size_t> kernel_strides(kernel_rank);
          kernel_strides[kernel_rank - 1] = 1;
          for (int i = kernel_rank - 2; i >= 0; --i) {
            kernel_strides[i] =
                kernel_strides[i + 1] * canonical_kernel_shape[i + 1];
          }

          std::vector<size_t> out_strides(rank);
          out_strides[rank - 1] = 1;
          for (int i = rank - 2; i >= 0; --i) {
            out_strides[i] = out_strides[i + 1] * canonical_out_shape[i + 1];
          }

          // Simplified convolution on canonical layout - no permutation logic
          // needed
          // Output channels are split evenly among the groups. Each batch
          // group reads its own slice of the batch and each feature group its
          // own slice of the input channels.
          for (int64_t b = 0; b < out_batch_size; ++b) {
            for (int64_t oc = 0; oc < out_channels_can; ++oc) {
              const int64_t in_batch =
                  oc / (out_channels_can / opts.batch_group_size) *
                      out_batch_size +
                  b;
              const int64_t channel_offset =
                  oc / (out_channels_can / opts.feature_group_size) *
                  kernel_channels_can;
              // Iterate over output spatial dimensions
              std::function<void(int, std::vector<int64_t> &)>
                  iterate_out_spatial;
              iterate_out_spatial = [&](int dim,
                                        std::vector<int64_t> &out_spatial) {
                if (dim == spatial_dims) {
                  // Compute output index
                  size_t out_idx = b * out_strides[0] + oc * out_strides[1];
                  for (int i = 0; i < spatial_dims; ++i) {
                    out_idx += out_spatial[i] * out_strides[i + 2];
                  }

                  // Sum over input channels and kernel spatial dimensions
                  for (int64_t ic = 0; ic < kernel_channels_can; ++ic) {
                    // Iterate over kernel spatial dimensions
                    std::function<void(int, std::vector<int64_t> &)>
                        iterate_kernel;
                    iterate_kernel = [&](int kdim,
                                         std::vector<int64_t> &k_spatial) {
                      if (kdim == spatial_dims) {
                        // Compute input spatial position
                        std::vector<int64_t> in_spatial(spatial_dims);
                        bool valid = true;

                        for (int i = 0; i < spatial_dims; ++i) {
                          int64_t stride =
                              opts.strides.empty() ? 1 : opts.strides[i];
                          int64_t input_dil = opts.input_dilation.empty()
                                                  ? 1
                                                  : opts.input_dilation[i];
                          int64_t kernel_dil = opts.kernel_dilation.empty()
                                                   ? 1
                                                   : opts.kernel_dilation[i];
                          int64_t pad_left =
                              opts.padding.empty() ? 0 : opts.padding[i].first;

                          int64_t in_pos = out_spatial[i] * stride +
                                           k_spatial[i] * kernel_dil - pad_left;

                          // Apply input dilation
                          if (input_dil > 1) {
                            if (in_pos % input_dil != 0) {
                              valid = false;
                              break;
                            }
                            in_pos /= input_dil;
                          }

                          if (in_pos < 0 ||
                              in_pos >= canonical_input_shape[i + 2]) {
                            valid = false;
                            break;
                          }
                          in_spatial[i] = in_pos;
                        }

                        if (valid) {
                          // Compute input index
                          size_t in_idx =
                              in_batch * in_strides[0] +
                              (channel_offset + ic) * in_strides[1];
                          for (int i = 0; i < spatial_dims; ++i) {
                            in_idx += in_spatial[i] * in_strides[i + 2];
                          }

                          // Compute kernel index
                          size_t kernel_idx =
                              oc * kernel_strides[0] + ic * kernel_strides[1];
                          for (int i = 0; i < spatial_dims; ++i) {
                            kernel_idx += k_spatial[i] * kernel_strides[i + 2];
                          }

                          canonical_out_arr[out_idx] +=
                              static_cast<OutputScalar>(
                                  canonical_input_arr[in_idx]) *
                              static_cast<OutputScalar>(
                                  canonical_kernel_arr[kernel_idx]);
                        }
                        return;
                      }

                      for (int64_t k = 0; k < canonical_kernel_shape[kdim + 2];
                           ++k) {
                        k_spatial[kdim] = k;
                        iterate_kernel(kdim + 1, k_spatial);
                      }
                    };

                    std::vector<int64_t> k_spatial(spatial_dims);
                    iterate_kernel(0, k_spatial);
                  }
                  return;
                }

                for (int64_t i = 0; i < canonical_out_shape[dim + 2]; ++i) {
                  out_spatial[dim] = i;
                  iterate_out_spatial(dim + 1, out_spatial);
                }
              };

              std::vector<int64_t> out_spatial(spatial_dims);
              iterate_out_spatial(0, out_spatial);
            }
          }

          // Transpose output back to desired layout if needed
          auto &out_arr = result->data().emplace<FlatArray<OutputScalar>>();
          if (opts.output_permutation.empty()) {
            out_arr = std::move(canonical_out_arr);
          } else {
            // Compute inverse output permutation
            std::vector<int64_t> inv_output_perm =
                invert_permutation(opts.output_permutation);
            auto [transposed_arr, transposed_shape] = transpose_tensor(
                canonical_out_arr, canonical_out_shape, inv_output_perm);
            out_arr = std::move(transposed_arr);
          }
        },
        tensor->data());

    return fine::Encoder<fine::ResourcePtr<EigenTensor>>::encode(env, result);
  } catch (const std::exception &e) {
    return enif_raise_exception(
        env, enif_make_string(
                 env, (std::string("conv_nif error: ") + e.what()).c_str(),
                 ERL_NIF_LATIN1));
  }
}

// Register the manual NIF
static auto __nif_registration_conv =
    fine::Registration::register_nif({"conv_nif", 3, conv_nif, 0});

// Helper to check for complex type
template <typename T> struct is_complex : std::false_type {};
template <typename T> struct is_complex<std::complex<T>> : std::true_type {};
template <typename T> inline constexpr bool is_complex_v = is_complex<T>::value;

// Helper to get value type safely
template <typename T> struct complex_value_type {
  using type = T;
};

template <typename T> struct complex_value_type<std::complex<T>> {
  using type = T;
};

// Constant/Eye/Iota
fine::ResourcePtr<EigenTensor>
constant_nif(ErlNifEnv *env, ScalarType type, std::vector<int64_t> shape,
             fine::ResourcePtr<EigenTensor> value_tensor) {
  auto tensor = fine::make_resource<EigenTensor>();
  tensor->shape = shape;

  // Validate shape dimensions
  for (auto dim : shape) {
    if (dim < 0) {
      throw std::runtime_error("Shape dimensions must be non-negative, got: " +
                               std::to_string(dim));
    }
  }

  // Calculate total elements with overflow checking
  size_t num_elements = 1;
  for (auto dim : shape) {
    if (dim > 0 && num_elements > SIZE_MAX / dim) {
      throw std::runtime_error("Shape dimensions overflow: tensor too large");
    }
    num_elements *= dim;
  }

  if (num_elements >
      static_cast<size_t>(std::numeric_limits<Eigen::Index>::max())) {
    throw std::runtime_error("Tensor size exceeds maximum: " +
                             std::to_string(num_elements));
  }

  auto init = [&](auto scalar_ptr) {
    using Scalar = std::decay_t<decltype(*scalar_ptr)>;
    auto &arr = tensor->data().emplace<FlatArray<Scalar>>();
    arr.resize(num_elements);

    // Get value from scalar tensor
    std::visit(
        [&](auto &val_arr) {
          using ValScalar = typename std::decay_t<decltype(val_arr)>::Scalar;

          if (val_arr.size() != 1) {
            throw std::runtime_error("constant value must be a scalar tensor");
          }

          Scalar val;
          if constexpr (std::is_same_v<Scalar, ValScalar>) {
            val = val_arr[0];
          } else if constexpr (std::is_arithmetic_v<Scalar> &&
                               std::is_arithmetic_v<ValScalar>) {
            val = static_cast<Scalar>(val_arr[0]);
          } else {
            if constexpr (is_complex_v<Scalar>) {
              if constexpr (is_complex_v<ValScalar>) {
                using T = typename complex_value_type<Scalar>::type;
                T r = static_cast<T>(val_arr[0].real());
                T i = static_cast<T>(val_arr[0].imag());
                val = Scalar(r, i);
              } else {
                // Complex from Real
                using T = typename complex_value_type<Scalar>::type;
                val = Scalar(static_cast<T>(val_arr[0]));
              }
            } else {
              // Scalar is Real
              if constexpr (is_complex_v<ValScalar>) {
                // Real from Complex
                val = static_cast<Scalar>(val_arr[0].real());
              } else {
                // Real from Real
                if constexpr (std::is_constructible_v<Scalar, ValScalar>) {
                  val = static_cast<Scalar>(val_arr[0]);
                } else {
                  val = {};
                }
              }
            }
          }

          arr.setConstant(val);
        },
        value_tensor->data());
  };

  switch (type) {
  case ScalarType::U8:
    init((uint8_t *)nullptr);
    break;
  case ScalarType::U16:
    init((uint16_t *)nullptr);
    break;
  case ScalarType::U32:
    init((uint32_t *)nullptr);
    break;
  case ScalarType::U64:
    init((uint64_t *)nullptr);
    break;
  case ScalarType::S8:
    init((int8_t *)nullptr);
    break;
  case ScalarType::S16:
    init((int16_t *)nullptr);
    break;
  case ScalarType::S32:
    init((int32_t *)nullptr);
    break;
  case ScalarType::S64:
    init((int64_t *)nullptr);
    break;
  case ScalarType::F32:
    init((float *)nullptr);
    break;
  case ScalarType::F64:
    init((double *)nullptr);
    break;
  case ScalarType::C64:
    init((std::complex<float> *)nullptr);
    break;
  case ScalarType::C128:
    init((std::complex<double> *)nullptr);
    break;
  }
  return tensor;
}
FINE_NIF(constant_nif, 0);

fine::ResourcePtr<EigenTensor> eye_nif(ErlNifEnv *env, ScalarType type,
                                       std::vector<int64_t> shape) {
  if (shape.size() < 2)
    throw std::runtime_error("Eye requires at least 2 dimensions");

  // Validate shape dimensions
  for (auto dim : shape) {
    if (dim < 0) {
      throw std::runtime_error("Shape dimensions must be non-negative, got: " +
                               std::to_string(dim));
    }
  }

  auto tensor = fine::make_resource<EigenTensor>();
  tensor->shape = shape;

  // Last 2 dimensions define the identity matrix
  int rows = shape[shape.size() - 2];
  int cols = shape[shape.size() - 1];

  // Calculate batch size from all preceding dimensions with overflow checking
  size_t batch_size = 1;
  for (size_t i = 0; i < shape.size() - 2; ++i) {
    if (shape[i] > 0 && batch_size > SIZE_MAX / shape[i]) {
      throw std::runtime_error("Shape dimensions overflow: tensor too large");
    }
    batch_size *= shape[i];
  }

  // Check matrix_elements overflow before multiplication
  if (cols > 0 &&
      static_cast<size_t>(rows) > SIZE_MAX / static_cast<size_t>(cols)) {
    throw std::runtime_error("Matrix dimensions overflow: too large");
  }
  size_t matrix_elements =
      static_cast<size_t>(rows) * static_cast<size_t>(cols);

  // Check total_elements overflow before multiplication
  if (matrix_elements > 0 && batch_size > SIZE_MAX / matrix_elements) {
    throw std::runtime_error("Total tensor size overflow: too large");
  }
  size_t total_elements = batch_size * matrix_elements;

  if (total_elements >
      static_cast<size_t>(std::numeric_limits<Eigen::Index>::max())) {
    throw std::runtime_error("Tensor size exceeds maximum: " +
                             std::to_string(total_elements));
  }

  auto init = [&](auto scalar_ptr) {
    using Scalar = std::decay_t<decltype(*scalar_ptr)>;
    auto &arr = tensor->data().emplace<FlatArray<Scalar>>();
    arr.resize(total_elements);

    // Create identity matrix template
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> mat(
        rows, cols);
    mat.setIdentity();

    // Copy identity matrix to each batch
    for (size_t batch = 0; batch < batch_size; ++batch) {
      std::memcpy(arr.data() + batch * matrix_elements, mat.data(),
                  matrix_elements * sizeof(Scalar));
    }
  };

  switch (type) {
  case ScalarType::U8:
    init((uint8_t *)nullptr);
    break;
  case ScalarType::U16:
    init((uint16_t *)nullptr);
    break;
  case ScalarType::U32:
    init((uint32_t *)nullptr);
    break;
  case ScalarType::U64:
    init((uint64_t *)nullptr);
    break;
  case ScalarType::S8:
    init((int8_t *)nullptr);
    break;
  case ScalarType::S16:
    init((int16_t *)nullptr);
    break;
  case ScalarType::S32:
    init((int32_t *)nullptr);
    break;
  case ScalarType::S64:
    init((int64_t *)nullptr);
    break;
  case ScalarType::F32:
    init((float *)nullptr);
    break;
  case ScalarType::F64:
    init((double *)nullptr);
    break;
  case ScalarType::C64:
    init((std::complex<float> *)nullptr);
    break;
  case ScalarType::C128:
    init((std::complex<double> *)nullptr);
    break;
  }
  return tensor;
}
FINE_NIF(eye_nif, 0);

fine::ResourcePtr<EigenTensor> iota_nif(ErlNifEnv *env, ScalarType type,
                                        std::vector<int64_t> shape,
                                        int64_t axis) {
  auto tensor = fine::make_resource<EigenTensor>();
  tensor->shape = shape;

  // Validate shape dimensions
  for (auto dim : shape) {
    if (dim < 0) {
      throw std::runtime_error("Shape dimensions must be non-negative, got: " +
                               std::to_string(dim));
    }
  }

  // Calculate total elements with overflow checking
  size_t num_elements = 1;
  for (auto dim : shape) {
    if (dim > 0 && num_elements > SIZE_MAX / dim) {
      throw std::runtime_error("Shape dimensions overflow: tensor too large");
    }
    num_elements *= dim;
  }

  if (num_elements >
      static_cast<size_t>(std::numeric_limits<Eigen::Index>::max())) {
    throw std::runtime_error("Tensor size exceeds maximum: " +
                             std::to_string(num_elements));
  }

  // Validate axis
  if (axis != -1 && (axis < 0 || axis >= static_cast<int64_t>(shape.size()))) {
    throw std::runtime_error("iota_nif: axis " + std::to_string(axis) +
                             " out of range for shape with rank " +
                             std::to_string(shape.size()));
  }

  auto init = [&](auto scalar_ptr) {
    using Scalar = std::decay_t<decltype(*scalar_ptr)>;
    auto &arr = tensor->data().emplace<FlatArray<Scalar>>();
    arr.resize(num_elements);

    if (axis == -1) {
      for (size_t i = 0; i < num_elements; ++i)
        arr[i] = static_cast<Scalar>(i);
    } else {
      std::vector<size_t> strides(shape.size());
      size_t current_stride = 1;
      for (int i = shape.size() - 1; i >= 0; --i) {
        strides[i] = current_stride;
        current_stride *= shape[i];
      }

      for (size_t i = 0; i < num_elements; ++i) {
        size_t idx = (i / strides[axis]) % shape[axis];
        arr[i] = static_cast<Scalar>(idx);
      }
    }
  };

  switch (type) {
  case ScalarType::U8:
    init((uint8_t *)nullptr);
    break;
  case ScalarType::U16:
    init((uint16_t *)nullptr);
    break;
  case ScalarType::U32:
    init((uint32_t *)nullptr);
    break;
  case ScalarType::U64:
    init((uint64_t *)nullptr);
    break;
  case ScalarType::S8:
    init((int8_t *)nullptr);
    break;
  case ScalarType::S16:
    init((int16_t *)nullptr);
    break;
  case ScalarType::S32:
    init((int32_t *)nullptr);
    break;
  case ScalarType::S64:
    init((int64_t *)nullptr);
    break;
  case ScalarType::F32:
    init((float *)nullptr);
    break;
  case ScalarType::F64:
    init((double *)nullptr);
    break;
  case ScalarType::C64:
    init((std::complex<float> *)nullptr);
    break;
  case ScalarType::C128:
    init((std::complex<double> *)nullptr);
    break;
  }
  return tensor;
}
FINE_NIF(iota_nif, 0);

FINE_INIT("Elixir.NxEigen.NIF");
// reshape
fine::ResourcePtr<EigenTensor>
reshape_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
            std::vector<int64_t> new_shape) {
  auto result = fine::make_resource<EigenTensor>();

  // Validate shape dimensions
  for (auto dim : new_shape) {
    if (dim < 0) {
      throw std::runtime_error("Shape dimensions must be non-negative, got: " +
                               std::to_string(dim));
    }
  }

  // Validate size
  size_t current_size = 1;
  for (auto d : tensor->shape)
    current_size *= d;

  size_t new_size = 1;
  for (auto d : new_shape)
    new_size *= d;

  if (current_size != new_size) {
    throw std::runtime_error("Reshape size mismatch");
  }

  // Callers only read this array, so the new tensor shares it.
  result->storage = tensor->storage;
  result->shape = new_shape;
  return result;
}
FINE_NIF(reshape_nif, 0);

// transpose
fine::ResourcePtr<EigenTensor>
transpose_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
              std::vector<int64_t> axes) {
  auto result = fine::make_resource<EigenTensor>();

  std::vector<int64_t> input_shape = tensor->shape;
  int rank = input_shape.size();

  if (axes.size() != rank) {
    throw std::runtime_error("Transpose axes rank mismatch");
  }

  std::vector<int64_t> output_shape(rank);
  for (int i = 0; i < rank; ++i) {
    output_shape[i] = input_shape[axes[i]];
  }
  result->shape = output_shape;

  // Calculate strides for input and output
  std::vector<size_t> input_strides(rank);
  std::vector<size_t> output_strides(rank);

  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    input_strides[i] = stride;
    stride *= input_shape[i];
  }

  stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    output_strides[i] = stride;
    stride *= output_shape[i];
  }

  // We need to iterate over the *output* tensor linearly, and find source index
  size_t num_elements = stride; // total size

  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        auto &out_arr = result->data().emplace<FlatArray<T>>();
        out_arr.resize(num_elements);

        // For each element in output (linear index i)
        for (size_t i = 0; i < num_elements; ++i) {
          size_t temp = i;
          size_t input_idx = 0;

          // Convert linear output index 'i' to multi-dim output coords
          // Then map those coords back to input coords via 'axes'
          // Then convert input coords to linear input index

          // Optimization: Pre-calculate the permuted input strides
          // corresponding to output dims? The input coordinate for output
          // dimension 'd' corresponds to input dimension 'axes[d]'. So if we
          // are at coord[d] in output, we add coord[d] * input_strides[axes[d]]
          // to input_idx.

          for (int d = 0; d < rank; ++d) {
            // Coordinate in output dimension d
            size_t coord = temp / output_strides[d];
            temp %= output_strides[d];

            input_idx += coord * input_strides[axes[d]];
          }

          // Bounds check
          if (input_idx >= in_arr.size()) {
            throw std::runtime_error(
                "transpose_nif: computed input index " +
                std::to_string(input_idx) +
                " out of bounds (size: " + std::to_string(in_arr.size()) + ")");
          }

          out_arr[i] = in_arr[input_idx];
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(transpose_nif, 0);

// broadcast - naive implementation
// broadcast(tensor, shape, axes) -> repeats tensor along axes to match shape
fine::ResourcePtr<EigenTensor>
broadcast_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
              std::vector<int64_t> shape, std::vector<int64_t> axes) {
  auto result = fine::make_resource<EigenTensor>();

  // Validate shape dimensions
  for (auto dim : shape) {
    if (dim < 0) {
      throw std::runtime_error("Shape dimensions must be non-negative, got: " +
                               std::to_string(dim));
    }
  }

  result->shape = shape;

  // logic similar to transpose but with modulo for broadcasting dims?
  // Nx broadcast semantics:
  // 'axes' maps input dimensions to output dimensions.
  // Dimensions NOT in 'axes' are new broadcasted dimensions (input didn't have
  // them). Dimensions IN 'axes' must match input shape (or be 1? Nx usually
  // expands 1s)

  // Let's rely on standard stride logic.
  int out_rank = shape.size();
  int in_rank = tensor->shape.size();

  std::vector<size_t> output_strides(out_rank);
  size_t total_elements = 1;
  for (int i = out_rank - 1; i >= 0; --i) {
    output_strides[i] = total_elements;
    total_elements *= shape[i];
  }

  // Map output dims to input strides.
  // If an output dim 'd' is in 'axes', we use input stride for that axis.
  // If not, stride is 0 (broadcast/repeat).
  std::vector<size_t> effective_input_strides(out_rank, 0);

  std::vector<size_t> raw_input_strides(in_rank);
  size_t in_stride = 1;
  for (int i = in_rank - 1; i >= 0; --i) {
    raw_input_strides[i] = in_stride;
    in_stride *= tensor->shape[i];
  }

  // Also track which input dimension each output dimension maps to
  std::vector<int> output_to_input_dim(out_rank, -1);
  for (int i = 0; i < in_rank; ++i) {
    // axes[i] is the dimension in OUTPUT that corresponds to input dimension i
    effective_input_strides[axes[i]] = raw_input_strides[i];
    output_to_input_dim[axes[i]] = i;
  }

  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        auto &out_arr = result->data().emplace<FlatArray<T>>();
        out_arr.resize(total_elements);

        for (size_t i = 0; i < total_elements; ++i) {
          size_t temp = i;
          size_t input_idx = 0;

          for (int d = 0; d < out_rank; ++d) {
            size_t coord = temp / output_strides[d];
            temp %= output_strides[d];

            // If this output dimension maps to an input dimension,
            // use modulo to handle broadcasting within the dimension
            if (output_to_input_dim[d] >= 0) {
              int in_dim = output_to_input_dim[d];
              // Wrap coord to input dimension size (handles broadcasting of
              // size-1 dims)
              coord = coord % tensor->shape[in_dim];
            }
            // If effective stride is 0, this adds 0 (repeating value for new
            // broadcasted dims)
            input_idx += coord * effective_input_strides[d];
          }

          // Bounds check for input_idx
          if (input_idx >= in_arr.size()) {
            throw std::runtime_error(
                "broadcast_nif: computed input index " +
                std::to_string(input_idx) + " out of bounds (size: " +
                std::to_string(in_arr.size()) + "). Output element " +
                std::to_string(i) + "/" + std::to_string(total_elements));
          }

          out_arr[i] = in_arr[input_idx];
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(broadcast_nif, 0);

// pad
fine::ResourcePtr<EigenTensor>
pad_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
        ConstantValue pad_val, std::vector<std::vector<int64_t>> config) {
  // config is list of [edge_low, edge_high, interior] per dimension
  auto result = fine::make_resource<EigenTensor>();

  int rank = tensor->shape.size();
  std::vector<int64_t> output_shape(rank);

  for (int i = 0; i < rank; ++i) {
    int64_t low = config[i][0];
    int64_t high = config[i][1];
    int64_t interior = config[i][2];
    // Output dim = low + high + (dim-1)*interior + dim
    output_shape[i] =
        low + high + (tensor->shape[i] - 1) * interior + tensor->shape[i];

    // Validate computed dimension
    if (output_shape[i] < 0) {
      throw std::runtime_error(
          "Computed output shape dimension must be non-negative, got: " +
          std::to_string(output_shape[i]) + " at dimension " +
          std::to_string(i));
    }
  }
  result->shape = output_shape;

  std::vector<size_t> input_strides(rank);
  std::vector<size_t> output_strides(rank);
  size_t in_stride = 1, out_stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    input_strides[i] = in_stride;
    in_stride *= tensor->shape[i];
    output_strides[i] = out_stride;
    out_stride *= output_shape[i];
  }
  size_t total_out = out_stride;

  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        auto &out_arr = result->data().emplace<FlatArray<T>>();
        out_arr.resize(total_out);

        // Handle complex vs real pad values
        T pad_value;
        if constexpr (Eigen::NumTraits<T>::IsComplex) {
          pad_value = T(pad_val.real, pad_val.imag);
        } else {
          pad_value = static_cast<T>(pad_val.real);
        }

        // Initialize with pad value
        out_arr.setConstant(pad_value);

        // Iterate over INPUT and place into OUTPUT
        // This is sparse writing, easier than dense reading
        size_t total_in = in_arr.size();
        for (size_t i = 0; i < total_in; ++i) {
          size_t temp = i;
          size_t out_idx = 0;
          bool skip_element = false;

          for (int d = 0; d < rank; ++d) {
            size_t coord = temp / input_strides[d];
            temp %= input_strides[d];

            int64_t low = config[d][0];
            int64_t interior = config[d][2];

            // Map input coord to output coord
            int64_t out_coord = low + coord * (interior + 1);

            // Check if this coordinate is within the output bounds
            if (out_coord < 0 || out_coord >= output_shape[d]) {
              skip_element = true;
              break;
            }

            out_idx += out_coord * output_strides[d];
          }

          // Skip if element is outside output bounds
          if (skip_element) {
            continue;
          }

          if (out_idx >= total_out) {
            throw std::runtime_error(
                "pad_nif: computed output index " + std::to_string(out_idx) +
                " out of bounds (size: " + std::to_string(total_out) + ")");
          }
          out_arr[out_idx] = in_arr[i];
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(pad_nif, 0);

// Reduction operations - separate reducers for each operation
template <typename T> static T lowest_value() {
  if constexpr (std::numeric_limits<T>::has_infinity)
    return -std::numeric_limits<T>::infinity();
  else
    return std::numeric_limits<T>::lowest();
}

template <typename T> static T highest_value() {
  if constexpr (std::numeric_limits<T>::has_infinity)
    return std::numeric_limits<T>::infinity();
  else
    return std::numeric_limits<T>::max();
}

// Reduction helper macro for common setup
#define REDUCE_SETUP()                                                         \
  auto result = fine::make_resource<EigenTensor>();                            \
  std::vector<bool> keep_dim(tensor->shape.size(), true);                      \
  for (auto ax : axes)                                                         \
    keep_dim[ax] = false;                                                      \
  std::vector<int64_t> output_shape;                                           \
  if (axes.empty()) {                                                          \
    output_shape = tensor->shape;                                              \
  } else {                                                                     \
    for (size_t i = 0; i < tensor->shape.size(); ++i) {                        \
      if (keep_dim[i])                                                         \
        output_shape.push_back(tensor->shape[i]);                              \
    }                                                                          \
  }                                                                            \
  result->shape = output_shape;                                                \
  int in_rank = tensor->shape.size();                                          \
  std::vector<size_t> input_strides(in_rank);                                  \
  size_t stride = 1;                                                           \
  for (int i = in_rank - 1; i >= 0; --i) {                                     \
    input_strides[i] = stride;                                                 \
    stride *= tensor->shape[i];                                                \
  }                                                                            \
  std::vector<size_t> output_strides_map(in_rank, 0);                          \
  size_t out_stride = 1;                                                       \
  for (int i = in_rank - 1; i >= 0; --i) {                                     \
    if (keep_dim[i]) {                                                         \
      output_strides_map[i] = out_stride;                                      \
      out_stride *= tensor->shape[i];                                          \
    } else {                                                                   \
      output_strides_map[i] = 0;                                               \
    }                                                                          \
  }                                                                            \
  size_t total_out = out_stride;                                               \
  if (total_out == 0)                                                          \
    total_out = 1;

fine::ResourcePtr<EigenTensor> sum_nif(ErlNifEnv *env,
                                       fine::ResourcePtr<EigenTensor> tensor,
                                       std::vector<int64_t> axes) {
  REDUCE_SETUP();
  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        auto &out_arr = result->data().emplace<FlatArray<T>>();
        out_arr.resize(total_out);
        // One output value, so every element adds into it. Kept dimensions
        // of size 1 still take this path. An empty axis list is not a reduction.
        if (!axes.empty() && total_out == 1) {
          out_arr[0] = in_arr.sum();
        } else {
          for (size_t i = 0; i < total_out; ++i)
            out_arr[i] = static_cast<T>(0);
          for (size_t i = 0; i < in_arr.size(); ++i) {
            size_t out_idx = 0;
            for (int d = 0; d < in_rank; ++d) {
              size_t coord = (i / input_strides[d]) % tensor->shape[d];
              out_idx += coord * output_strides_map[d];
            }
            if (out_idx >= total_out) {
              throw std::runtime_error(
                  "sum_nif: computed output index " + std::to_string(out_idx) +
                  " out of bounds (size: " + std::to_string(total_out) + ")");
            }
            out_arr[out_idx] += in_arr[i];
          }
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(sum_nif, 0);

fine::ResourcePtr<EigenTensor>
product_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
            std::vector<int64_t> axes) {
  REDUCE_SETUP();
  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        auto &out_arr = result->data().emplace<FlatArray<T>>();
        out_arr.resize(total_out);
        for (size_t i = 0; i < total_out; ++i)
          out_arr[i] = static_cast<T>(1);
        for (size_t i = 0; i < in_arr.size(); ++i) {
          size_t out_idx = 0;
          for (int d = 0; d < in_rank; ++d) {
            size_t coord = (i / input_strides[d]) % tensor->shape[d];
            out_idx += coord * output_strides_map[d];
          }
          if (out_idx >= total_out) {
            throw std::runtime_error(
                "product_nif: computed output index " +
                std::to_string(out_idx) +
                " out of bounds (size: " + std::to_string(total_out) + ")");
          }
          out_arr[out_idx] *= in_arr[i];
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(product_nif, 0);

fine::ResourcePtr<EigenTensor>
reduce_max_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
               std::vector<int64_t> axes) {
  REDUCE_SETUP();
  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        if constexpr (Eigen::NumTraits<T>::IsComplex) {
          throw std::runtime_error(
              "Max reduction not supported for complex types");
        } else {
          auto &out_arr = result->data().emplace<FlatArray<T>>();
          out_arr.resize(total_out);
          for (size_t i = 0; i < total_out; ++i)
            out_arr[i] = lowest_value<T>();
          for (size_t i = 0; i < in_arr.size(); ++i) {
            size_t out_idx = 0;
            for (int d = 0; d < in_rank; ++d) {
              size_t coord = (i / input_strides[d]) % tensor->shape[d];
              out_idx += coord * output_strides_map[d];
            }
            if (out_idx >= total_out) {
              throw std::runtime_error(
                  "reduce_max_nif: computed output index " +
                  std::to_string(out_idx) +
                  " out of bounds (size: " + std::to_string(total_out) + ")");
            }
            // A NaN is taken and then never replaced.
            if (std::isnan(in_arr[i]) || in_arr[i] > out_arr[out_idx])
              out_arr[out_idx] = in_arr[i];
          }
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(reduce_max_nif, 0);

fine::ResourcePtr<EigenTensor>
reduce_min_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
               std::vector<int64_t> axes) {
  REDUCE_SETUP();
  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        if constexpr (Eigen::NumTraits<T>::IsComplex) {
          throw std::runtime_error(
              "Min reduction not supported for complex types");
        } else {
          auto &out_arr = result->data().emplace<FlatArray<T>>();
          out_arr.resize(total_out);
          for (size_t i = 0; i < total_out; ++i)
            out_arr[i] = highest_value<T>();
          for (size_t i = 0; i < in_arr.size(); ++i) {
            size_t out_idx = 0;
            for (int d = 0; d < in_rank; ++d) {
              size_t coord = (i / input_strides[d]) % tensor->shape[d];
              out_idx += coord * output_strides_map[d];
            }
            if (out_idx >= total_out) {
              throw std::runtime_error(
                  "reduce_min_nif: computed output index " +
                  std::to_string(out_idx) +
                  " out of bounds (size: " + std::to_string(total_out) + ")");
            }
            if (std::isnan(in_arr[i]) || in_arr[i] < out_arr[out_idx])
              out_arr[out_idx] = in_arr[i];
          }
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(reduce_min_nif, 0);

fine::ResourcePtr<EigenTensor> all_nif(ErlNifEnv *env,
                                       fine::ResourcePtr<EigenTensor> tensor,
                                       std::vector<int64_t> axes) {
  REDUCE_SETUP();
  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        // All/any always return u8
        auto &out_arr = result->data().emplace<FlatArray<uint8_t>>();
        out_arr.resize(total_out);
        for (size_t i = 0; i < total_out; ++i)
          out_arr[i] = 1;
        for (size_t i = 0; i < in_arr.size(); ++i) {
          size_t out_idx = 0;
          for (int d = 0; d < in_rank; ++d) {
            size_t coord = (i / input_strides[d]) % tensor->shape[d];
            out_idx += coord * output_strides_map[d];
          }
          if (out_idx >= total_out) {
            throw std::runtime_error(
                "all_nif: computed output index " + std::to_string(out_idx) +
                " out of bounds (size: " + std::to_string(total_out) + ")");
          }
          // AND operation: if any element is 0, result is 0
          if (in_arr[i] == static_cast<T>(0)) {
            out_arr[out_idx] = 0;
          }
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(all_nif, 0);

fine::ResourcePtr<EigenTensor> any_nif(ErlNifEnv *env,
                                       fine::ResourcePtr<EigenTensor> tensor,
                                       std::vector<int64_t> axes) {
  REDUCE_SETUP();
  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        // All/any always return u8
        auto &out_arr = result->data().emplace<FlatArray<uint8_t>>();
        out_arr.resize(total_out);
        for (size_t i = 0; i < total_out; ++i)
          out_arr[i] = 0;
        for (size_t i = 0; i < in_arr.size(); ++i) {
          size_t out_idx = 0;
          for (int d = 0; d < in_rank; ++d) {
            size_t coord = (i / input_strides[d]) % tensor->shape[d];
            out_idx += coord * output_strides_map[d];
          }
          if (out_idx >= total_out) {
            throw std::runtime_error(
                "any_nif: computed output index " + std::to_string(out_idx) +
                " out of bounds (size: " + std::to_string(total_out) + ")");
          }
          // OR operation: if any element is non-zero, result is 1
          if (in_arr[i] != static_cast<T>(0)) {
            out_arr[out_idx] = 1;
          }
        }
      },
      tensor->data());
  return result;
}
FINE_NIF(any_nif, 0);

// ArgMax / ArgMin helpers
struct ArgMaxOp {
  template <typename T> static T init() { return lowest_value<T>(); }
  template <typename T>
  static bool should_update(const T &val, const T &current, bool tie_break_high) {
    // The last NaN wins, whatever the tie break, as in Nx.BinaryBackend.
    if (std::isnan(val)) return true;
    if (std::isnan(current)) return false;

    if (tie_break_high) {
      return val >= current;  // >= to prefer higher index on ties
    } else {
      return val > current;   // > to prefer lower index on ties
    }
  }
};

struct ArgMinOp {
  template <typename T> static T init() { return highest_value<T>(); }
  template <typename T>
  static bool should_update(const T &val, const T &current, bool tie_break_high) {
    // The last NaN wins, whatever the tie break, as in Nx.BinaryBackend.
    if (std::isnan(val)) return true;
    if (std::isnan(current)) return false;

    if (tie_break_high) {
      return val <= current;  // <= to prefer higher index on ties
    } else {
      return val < current;   // < to prefer lower index on ties
    }
  }
};

// Generic arg reduce implementation
template <typename ArgOp>
fine::ResourcePtr<EigenTensor>
arg_reduce_impl(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
                int64_t axis, int64_t tie_break) { // -1 for flat, tie_break: 0=low, 1=high
  auto result = fine::make_resource<EigenTensor>();

  // Output shape
  std::vector<int64_t> output_shape;
  if (axis == -1) {
    // Scalar output (flat index)
    // Actually Nx.argmax without axis returns a 0-D scalar tensor
    // result->shape is empty? or [1]?
    // standard is scalar tensor.
  } else {
    // Remove axis dimension
    for (size_t i = 0; i < tensor->shape.size(); ++i) {
      if ((int64_t)i != axis)
        output_shape.push_back(tensor->shape[i]);
    }
  }
  result->shape = output_shape;

  // ... Strides ...
  int in_rank = tensor->shape.size();
  std::vector<size_t> input_strides(in_rank);
  size_t stride = 1;
  for (int i = in_rank - 1; i >= 0; --i) {
    input_strides[i] = stride;
    stride *= tensor->shape[i];
  }

  size_t total_out = 1;
  for (auto d : output_shape)
    total_out *= d;

  // Pre-calculate output strides
  std::vector<size_t> output_strides(output_shape.size());
  size_t out_stride = 1;
  for (int i = (int)output_shape.size() - 1; i >= 0; --i) {
    output_strides[i] = out_stride;
    out_stride *= output_shape[i];
  }

  // For argmax, output is indices, so usually S64 or U64.
  // Nx default is S64.
  auto &out_arr = result->data().emplace<FlatArray<int64_t>>();
  out_arr.resize(total_out);
  // Initialize all indices to 0
  std::fill(out_arr.begin(), out_arr.end(), 0);

  // We also need a "values" array to track current max value for comparison
  // We can't store it in result->data() because result is int64.
  // We need a temp buffer of type T.

  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;

        if constexpr (Eigen::NumTraits<T>::IsComplex) {
          throw std::runtime_error(
              "ArgMax/Min not supported for complex types");
        } else {
          // Temp values buffer
          std::vector<T> val_buffer(total_out);
          // Initialize val_buffer
          T init_val = ArgOp::template init<T>();
          for (auto &v : val_buffer)
            v = init_val;

          // Iterate input
          size_t total_in = in_arr.size();
          for (size_t i = 0; i < total_in; ++i) {
            size_t temp = i;
            size_t out_idx = 0;

            // Calculate out_idx and also "index along reduced axis"
            int64_t current_axis_idx = 0;

            if (axis == -1) {
              out_idx = 0;
              current_axis_idx = i; // Flat index
            } else {
              // Calculate all input coords
              std::vector<size_t> coords(in_rank);
              size_t t = i;
              for (int d = in_rank - 1; d >= 0; --d) {
                coords[d] = t % tensor->shape[d];
                t /= tensor->shape[d];
              }

              current_axis_idx = coords[axis];

              // Map from input coords to output coords (excluding reduced axis)
              int out_dim = 0;
              for (int d = 0; d < in_rank; ++d) {
                if (d != axis) {
                  out_idx += coords[d] * output_strides[out_dim];
                  out_dim++;
                }
              }
            }

            // Bounds check
            if (out_idx >= total_out) {
              throw std::runtime_error(
                  "arg_reduce: computed output index " +
                  std::to_string(out_idx) +
                  " out of bounds (size: " + std::to_string(total_out) + ")");
            }

            // Compare and update
            T val = in_arr[i];
            bool tie_break_high = (tie_break == 1);
            if (ArgOp::should_update(val, val_buffer[out_idx], tie_break_high)) {
              val_buffer[out_idx] = val;
              out_arr[out_idx] = current_axis_idx;
            }
          }
        }
      },
      tensor->data());

  return result;
}

// Separate argmax and argmin NIFs
fine::ResourcePtr<EigenTensor> argmax_nif(ErlNifEnv *env,
                                          fine::ResourcePtr<EigenTensor> tensor,
                                          int64_t axis,
                                          int64_t tie_break) {
  return arg_reduce_impl<ArgMaxOp>(env, tensor, axis, tie_break);
}
FINE_NIF(argmax_nif, 0);

fine::ResourcePtr<EigenTensor> argmin_nif(ErlNifEnv *env,
                                          fine::ResourcePtr<EigenTensor> tensor,
                                          int64_t axis,
                                          int64_t tie_break) {
  return arg_reduce_impl<ArgMinOp>(env, tensor, axis, tie_break);
}
FINE_NIF(argmin_nif, 0);

// Slice operation
// Extract a slice from a tensor
fine::ResourcePtr<EigenTensor> slice_nif(ErlNifEnv *env,
                                         fine::ResourcePtr<EigenTensor> tensor,
                                         std::vector<int64_t> start_indices,
                                         std::vector<int64_t> lengths,
                                         std::vector<int64_t> strides) {
  auto result = fine::make_resource<EigenTensor>();

  // Calculate output shape: ceil(lengths[i] / strides[i])
  // lengths is the input length before stride application
  int rank = tensor->shape.size();
  result->shape.resize(rank);
  for (int i = 0; i < rank; ++i) {
    result->shape[i] = (lengths[i] + strides[i] - 1) / strides[i];
  }

  // Calculate input and output strides for indexing
  std::vector<size_t> in_strides(rank);
  size_t stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    in_strides[i] = stride;
    stride *= tensor->shape[i];
  }

  std::vector<size_t> out_strides(rank);
  stride = 1;
  for (int i = rank - 1; i >= 0; --i) {
    out_strides[i] = stride;
    stride *= result->shape[i];
  }
  size_t total_out = stride;

  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        auto &out_arr = result->data().emplace<FlatArray<T>>();
        out_arr.resize(total_out);

        // Iterate through output elements
        for (size_t out_idx = 0; out_idx < total_out; ++out_idx) {
          // Convert output linear index to coordinates
          size_t temp = out_idx;
          size_t in_idx = 0;

          for (int d = rank - 1; d >= 0; --d) {
            int64_t out_coord = temp % result->shape[d];
            temp /= result->shape[d];

            // Map to input coordinate using start + out_coord * stride
            int64_t in_coord = start_indices[d] + out_coord * strides[d];

            // Bounds check
            if (in_coord < 0 || in_coord >= tensor->shape[d]) {
              throw std::runtime_error(
                  "Slice: index out of bounds at dimension " +
                  std::to_string(d) + ": " + std::to_string(in_coord) +
                  " not in [0, " + std::to_string(tensor->shape[d]) + ")");
            }

            in_idx += in_coord * in_strides[d];
          }

          // Final bounds check
          if (in_idx >= in_arr.size()) {
            throw std::runtime_error(
                "Slice: computed index " + std::to_string(in_idx) +
                " out of bounds (size: " + std::to_string(in_arr.size()) + ")");
          }

          out_arr[out_idx] = in_arr[in_idx];
        }
      },
      tensor->data());

  return result;
}
FINE_NIF(slice_nif, 0);

// Put Slice operation
// Insert a slice tensor into a larger tensor at specified position
fine::ResourcePtr<EigenTensor>
put_slice_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
              fine::ResourcePtr<EigenTensor> slice,
              std::vector<int64_t> start_indices) {
  try {
    auto result = fine::make_resource<EigenTensor>();
    result->shape = tensor->shape;

    // Calculate strides
    int rank = tensor->shape.size();
    std::vector<size_t> tensor_strides(rank);
    size_t stride = 1;
    for (int i = rank - 1; i >= 0; --i) {
      tensor_strides[i] = stride;
      stride *= tensor->shape[i];
    }
    size_t total_size = stride;

    std::vector<size_t> slice_strides(rank);
    stride = 1;
    for (int i = rank - 1; i >= 0; --i) {
      slice_strides[i] = stride;
      stride *= slice->shape[i];
    }
    size_t slice_size = stride;

    std::visit(
        [&](auto &tensor_arr) {
          using T = typename std::decay_t<decltype(tensor_arr)>::Scalar;
          auto &out_arr = result->data().emplace<FlatArray<T>>();
          out_arr.resize(total_size);

          // Copy original tensor
          out_arr = tensor_arr;

          // Get slice data (must be same type)
          auto &slice_arr = std::get<FlatArray<T>>(slice->data());

          // Overwrite the slice region
          for (size_t slice_idx = 0; slice_idx < slice_size; ++slice_idx) {
            // Convert slice linear index to coordinates
            size_t temp = slice_idx;
            size_t tensor_idx = 0;

            for (int d = rank - 1; d >= 0; --d) {
              int64_t slice_coord = temp % slice->shape[d];
              temp /= slice->shape[d];

              // Map to tensor coordinate
              int64_t tensor_coord = start_indices[d] + slice_coord;

              // Bounds check
              if (tensor_coord < 0 || tensor_coord >= tensor->shape[d]) {
                throw std::runtime_error(
                    "put_slice_nif: tensor coordinate " +
                    std::to_string(tensor_coord) +
                    " out of bounds at dimension " + std::to_string(d) +
                    " (size: " + std::to_string(tensor->shape[d]) + ")");
              }

              tensor_idx += tensor_coord * tensor_strides[d];
            }

            // Bounds check on computed index
            if (tensor_idx >= total_size) {
              throw std::runtime_error(
                  "put_slice_nif: computed index " + std::to_string(tensor_idx) +
                  " out of bounds (size: " + std::to_string(total_size) + ")");
            }

            out_arr[tensor_idx] = slice_arr[slice_idx];
          }
        },
        tensor->data());

    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("put_slice_nif error: ") + e.what());
  }
}
FINE_NIF(put_slice_nif, 0);

// Select operation
// Select elements from on_true or on_false based on predicate
fine::ResourcePtr<EigenTensor>
select_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> pred,
           fine::ResourcePtr<EigenTensor> on_true,
           fine::ResourcePtr<EigenTensor> on_false) {
  try {
    auto result = fine::make_resource<EigenTensor>();
    result->shape = on_true->shape; // Output shape matches on_true/on_false

    size_t total_size = 1;
    for (auto dim : result->shape)
      total_size *= dim;

    // Pred could be various integer types, not just u8
    // Extract it as a vector of bools
    std::vector<uint8_t> pred_vec;
    std::visit(
        [&](auto &pred_arr) {
          using Scalar = typename std::decay_t<decltype(pred_arr)>::Scalar;
          pred_vec.resize(pred_arr.size());
          for (size_t i = 0; i < pred_arr.size(); ++i) {
            pred_vec[i] = (pred_arr[i] != static_cast<Scalar>(0)) ? 1 : 0;
          }
        },
        pred->data());

    // Verify that on_true and on_false have the same variant type
    if (on_true->data().index() != on_false->data().index()) {
      throw std::runtime_error(
          "select_nif: on_true and on_false must have the same type");
    }

    std::visit(
        [&](auto &true_arr) {
          using T = typename std::decay_t<decltype(true_arr)>::Scalar;
          auto &out_arr = result->data().emplace<FlatArray<T>>();
          out_arr.resize(total_size);

          // Safe get with type checking
          if (!std::holds_alternative<FlatArray<T>>(on_false->data())) {
            throw std::runtime_error(
                "select_nif: type mismatch between on_true and on_false");
          }
          auto &false_arr = std::get<FlatArray<T>>(on_false->data());

          // All inputs should have same size after backend broadcasting
          if (pred_vec.size() != total_size || true_arr.size() != total_size ||
              false_arr.size() != total_size) {
            throw std::runtime_error(
                "select_nif: size mismatch - expected all inputs to be "
                "broadcast to same size " +
                std::to_string(total_size) +
                ", got pred: " + std::to_string(pred_vec.size()) +
                ", true: " + std::to_string(true_arr.size()) +
                ", false: " + std::to_string(false_arr.size()));
          }

          for (size_t i = 0; i < total_size; ++i) {
            // Non-zero predicate means true
            out_arr[i] = (pred_vec[i] != 0) ? true_arr[i] : false_arr[i];
          }
        },
        on_true->data());

    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("select_nif error: ") + e.what());
  }
}
FINE_NIF(select_nif, 0);

// Gather operation
// Gather elements from tensor using multi-dimensional indices
// When indices has shape [..., num_axes], the last dimension specifies
// coordinates
fine::ResourcePtr<EigenTensor>
gather_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor,
           fine::ResourcePtr<EigenTensor> indices, int64_t axis) {
  try {
    auto result = fine::make_resource<EigenTensor>();

    int tensor_rank = tensor->shape.size();
    int indices_rank = indices->shape.size();

    // Extract indices as vector
    std::vector<int64_t> idx_vec;
    std::visit(
        [&](auto &idx_arr) {
          using Scalar = typename std::decay_t<decltype(idx_arr)>::Scalar;
          if constexpr (std::is_integral_v<Scalar>) {
            idx_vec.resize(idx_arr.size());
            for (size_t i = 0; i < idx_arr.size(); ++i) {
              idx_vec[i] = static_cast<int64_t>(idx_arr[i]);
            }
          } else {
            throw std::runtime_error(
                "gather_nif: indices must be integer type");
          }
        },
        indices->data());

    // Check if this is multi-dimensional gather (last dim of indices = num
    // axes) or single-axis gather
    int num_index_axes = indices->shape[indices_rank - 1];
    bool is_multi_dim_gather = (num_index_axes == tensor_rank);

    if (is_multi_dim_gather && num_index_axes > 1) {
      // Multi-dimensional gather when gathering ALL axes (axis must be 0)
      // indices shape [..., tensor_rank]
      // Output shape is indices.shape[0:-1] (no non-gathered dims)
      std::vector<int64_t> output_shape;
      for (int i = 0; i < indices_rank - 1; ++i) {
        output_shape.push_back(indices->shape[i]);
      }
      result->shape = output_shape;

      size_t num_gathers = idx_vec.size() / num_index_axes;

      // Calculate tensor strides
      std::vector<size_t> tensor_strides(tensor_rank);
      size_t stride = 1;
      for (int i = tensor_rank - 1; i >= 0; --i) {
        tensor_strides[i] = stride;
        stride *= tensor->shape[i];
      }

      std::visit(
          [&](auto &tensor_arr) {
            using T = typename std::decay_t<decltype(tensor_arr)>::Scalar;
            auto &out_arr = result->data().emplace<FlatArray<T>>();
            out_arr.resize(num_gathers);

            for (size_t i = 0; i < num_gathers; ++i) {
              // Get coordinates from indices (these should be for axes starting
              // at 'axis')
              size_t in_linear = 0;
              for (int ax = 0; ax < num_index_axes; ++ax) {
                int64_t coord = idx_vec[i * num_index_axes + ax];
                int tensor_ax = axis + ax;

                // Bounds check
                if (coord < 0 || coord >= tensor->shape[tensor_ax]) {
                  throw std::runtime_error(
                      "gather_nif: index " + std::to_string(coord) +
                      " out of bounds for tensor axis " +
                      std::to_string(tensor_ax) + " with size " +
                      std::to_string(tensor->shape[tensor_ax]));
                }

                in_linear += coord * tensor_strides[tensor_ax];
              }

              // Bounds check
              if (in_linear >= tensor_arr.size()) {
                throw std::runtime_error(
                    "gather_nif: computed input index " +
                    std::to_string(in_linear) + " out of bounds (size: " +
                    std::to_string(tensor_arr.size()) + ")");
              }

              out_arr[i] = tensor_arr[in_linear];
            }
          },
          tensor->data());

    } else {
      // General gather: indices shape is [..., num_gather_axes]
      // Output shape is: indices.shape[:-1] +
      // tensor.shape[axis+num_gather_axes:]

      // Validate axis
      if (axis < 0 || axis >= tensor_rank) {
        throw std::runtime_error("gather_nif: axis " + std::to_string(axis) +
                                 " out of range for tensor with rank " +
                                 std::to_string(tensor_rank));
      }

      // Build output shape: indices dimensions (except last) + ALL non-gathered
      // tensor dimensions
      std::vector<int64_t> output_shape;
      for (int i = 0; i < indices_rank - 1; ++i) {
        output_shape.push_back(indices->shape[i]);
      }
      // Add non-gathered tensor dimensions (before gathered axes)
      for (int i = 0; i < axis; ++i) {
        output_shape.push_back(tensor->shape[i]);
      }
      // Add non-gathered tensor dimensions (after gathered axes)
      for (int i = axis + num_index_axes; i < tensor_rank; ++i) {
        output_shape.push_back(tensor->shape[i]);
      }
      result->shape = output_shape;

      size_t total_out = 1;
      for (auto dim : output_shape)
        total_out *= dim;

      // Calculate tensor strides
      std::vector<size_t> tensor_strides(tensor_rank);
      size_t stride = 1;
      for (int i = tensor_rank - 1; i >= 0; --i) {
        tensor_strides[i] = stride;
        stride *= tensor->shape[i];
      }

      // Calculate output strides
      int output_rank = output_shape.size();
      std::vector<size_t> output_strides(output_rank);
      stride = 1;
      for (int i = output_rank - 1; i >= 0; --i) {
        output_strides[i] = stride;
        stride *= output_shape[i];
      }

      // Number of index tuples
      size_t num_index_tuples = idx_vec.size() / num_index_axes;

      // Collect non-gathered tensor dimensions and their sizes
      std::vector<int64_t> non_gathered_dims;
      std::vector<int> non_gathered_axes;
      for (int i = 0; i < tensor_rank; ++i) {
        if (i < axis || i >= axis + num_index_axes) {
          non_gathered_dims.push_back(tensor->shape[i]);
          non_gathered_axes.push_back(i);
        }
      }

      size_t non_gathered_size = 1;
      for (auto dim : non_gathered_dims) {
        non_gathered_size *= dim;
      }

      std::visit(
          [&](auto &tensor_arr) {
            using T = typename std::decay_t<decltype(tensor_arr)>::Scalar;
            auto &out_arr = result->data().emplace<FlatArray<T>>();
            out_arr.resize(total_out);

            // Iterate through all output elements
            for (size_t idx_tuple_idx = 0; idx_tuple_idx < num_index_tuples;
                 ++idx_tuple_idx) {
              // Extract coordinates from this index tuple
              std::vector<int64_t> gather_coords(num_index_axes);
              for (int ax = 0; ax < num_index_axes; ++ax) {
                gather_coords[ax] =
                    idx_vec[idx_tuple_idx * num_index_axes + ax];

                // Bounds check
                int tensor_ax = axis + ax;
                if (gather_coords[ax] < 0 ||
                    gather_coords[ax] >= tensor->shape[tensor_ax]) {
                  throw std::runtime_error(
                      "gather_nif: index " + std::to_string(gather_coords[ax]) +
                      " out of bounds for tensor axis " +
                      std::to_string(tensor_ax) + " with size " +
                      std::to_string(tensor->shape[tensor_ax]));
                }
              }

              // For each combination of non-gathered dimensions
              for (size_t ng_linear = 0; ng_linear < non_gathered_size;
                   ++ng_linear) {
                // Build full tensor coordinates
                std::vector<int64_t> tensor_coords(tensor_rank);

                // Decode non-gathered linear index to coordinates for
                // non-gathered axes
                size_t temp = ng_linear;
                for (int i = (int)non_gathered_dims.size() - 1; i >= 0; --i) {
                  int tensor_ax = non_gathered_axes[i];
                  tensor_coords[tensor_ax] = temp % non_gathered_dims[i];
                  temp /= non_gathered_dims[i];
                }

                // Set gathered coordinates
                for (int ax = 0; ax < num_index_axes; ++ax) {
                  tensor_coords[axis + ax] = gather_coords[ax];
                }

                // Encode to input linear index
                size_t in_linear = 0;
                for (int d = 0; d < tensor_rank; ++d) {
                  in_linear += tensor_coords[d] * tensor_strides[d];
                }

                // Bounds check
                if (in_linear >= tensor_arr.size()) {
                  throw std::runtime_error(
                      "gather_nif: computed input index " +
                      std::to_string(in_linear) + " out of bounds (size: " +
                      std::to_string(tensor_arr.size()) + ")");
                }

                size_t out_idx = idx_tuple_idx * non_gathered_size + ng_linear;
                if (out_idx >= total_out) {
                  throw std::runtime_error(
                      "gather_nif: computed output index " +
                      std::to_string(out_idx) + " out of bounds (size: " +
                      std::to_string(total_out) + ")");
                }

                out_arr[out_idx] = tensor_arr[in_linear];
              }
            }
          },
          tensor->data());
    }

    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("gather_nif error: ") + e.what());
  }
}
FINE_NIF(gather_nif, 0);

// dot - generalized tensor contraction
// For simple 2D case, use Eigen Matrix multiplication for performance
// For general case with batch/contract axes, use manual index calculation
fine::ResourcePtr<EigenTensor>
dot_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> left,
        std::vector<int64_t> contract_axes1, std::vector<int64_t> batch_axes1,
        fine::ResourcePtr<EigenTensor> right,
        std::vector<int64_t> contract_axes2, std::vector<int64_t> batch_axes2) {
  auto result = fine::make_resource<EigenTensor>();

  int left_rank = left->shape.size();
  int right_rank = right->shape.size();

  // Special case: 1D x 1D vector dot product (inner product)
  if (left_rank == 1 && right_rank == 1 && batch_axes1.empty() &&
      batch_axes2.empty() && contract_axes1.size() == 1 &&
      contract_axes2.size() == 1 && contract_axes1[0] == 0 &&
      contract_axes2[0] == 0) {
    // This is a simple dot product: sum(left[i] * right[i])
    int64_t N = left->shape[0];

    result->shape = {}; // Scalar result

    try {
      std::visit(
          [&](auto &left_arr) {
            using T = typename std::decay_t<decltype(left_arr)>::Scalar;
            auto &right_arr = std::get<FlatArray<T>>(right->data());
            auto &out_arr = result->data().emplace<FlatArray<T>>();
            out_arr.resize(1);

            // Use Eigen's dot product
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>> left_vec(
                left_arr.data(), N);
            Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>> right_vec(
                right_arr.data(), N);

            out_arr[0] = left_vec.dot(right_vec);
          },
          left->data());
    } catch (const std::bad_variant_access &e) {
      throw std::runtime_error(
          "Type mismatch in dot product - tensors must have the same type");
    }

    return result;
  }

  // Simple case: 2D x 2D matrix multiplication with no batch dimensions
  if (left_rank == 2 && right_rank == 2 && batch_axes1.empty() &&
      batch_axes2.empty() && contract_axes1.size() == 1 &&
      contract_axes2.size() == 1 && contract_axes1[0] == 1 &&
      contract_axes2[0] == 0) {
    // This is standard matrix multiplication: (M, K) x (K, N) -> (M, N)
    int64_t M = left->shape[0];
    int64_t K = left->shape[1];
    int64_t N = right->shape[1];

    result->shape = {M, N};

    std::visit(
        [&](auto &left_arr) {
          using T = typename std::decay_t<decltype(left_arr)>::Scalar;
          auto &right_arr = std::get<FlatArray<T>>(right->data());
          auto &out_arr = result->data().emplace<FlatArray<T>>();
          out_arr.resize(M * N);

          // Map flat arrays to Eigen matrices and use optimized multiplication
          Eigen::Map<
              Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
              left_mat(left_arr.data(), M, K);
          Eigen::Map<
              Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
              right_mat(right_arr.data(), K, N);
          Eigen::Map<
              Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
              out_mat(out_arr.data(), M, N);

          out_mat.noalias() = left_mat * right_mat;
        },
        left->data());

    return result;
  }

  // General case: Transpose and reshape to use Eigen matrix multiplication
  // Strategy: Reorder axes to [batch, free, contract] for left and [batch,
  // contract, free] for right Then use efficient batched matrix multiplication

  // Categorize dimensions
  std::vector<bool> left_is_batch(left_rank, false);
  std::vector<bool> left_is_contract(left_rank, false);
  std::vector<bool> right_is_batch(right_rank, false);
  std::vector<bool> right_is_contract(right_rank, false);

  for (auto ax : batch_axes1)
    left_is_batch[ax] = true;
  for (auto ax : contract_axes1)
    left_is_contract[ax] = true;
  for (auto ax : batch_axes2)
    right_is_batch[ax] = true;
  for (auto ax : contract_axes2)
    right_is_contract[ax] = true;

  // Collect axes in the desired order: batch, free, contract
  std::vector<int> left_perm, right_perm;
  std::vector<int64_t> batch_shape, left_free_shape, right_free_shape,
      contract_shape;

  // Left: batch axes first
  for (int i = 0; i < left_rank; ++i) {
    if (left_is_batch[i]) {
      left_perm.push_back(i);
      batch_shape.push_back(left->shape[i]);
    }
  }
  // Left: free axes second
  for (int i = 0; i < left_rank; ++i) {
    if (!left_is_batch[i] && !left_is_contract[i]) {
      left_perm.push_back(i);
      left_free_shape.push_back(left->shape[i]);
    }
  }
  // Left: contract axes last
  for (auto ax : contract_axes1) {
    left_perm.push_back(ax);
    contract_shape.push_back(left->shape[ax]);
  }

  // Right: batch axes first
  for (int i = 0; i < right_rank; ++i) {
    if (right_is_batch[i]) {
      right_perm.push_back(i);
    }
  }
  // Right: contract axes second
  for (auto ax : contract_axes2) {
    right_perm.push_back(ax);
  }
  // Right: free axes last
  for (int i = 0; i < right_rank; ++i) {
    if (!right_is_batch[i] && !right_is_contract[i]) {
      right_perm.push_back(i);
      right_free_shape.push_back(right->shape[i]);
    }
  }

  // Calculate sizes
  size_t batch_size = 1;
  for (auto s : batch_shape)
    batch_size *= s;
  if (batch_size == 0)
    batch_size = 1;

  size_t left_free_size = 1;
  for (auto s : left_free_shape)
    left_free_size *= s;
  if (left_free_size == 0)
    left_free_size = 1;

  size_t right_free_size = 1;
  for (auto s : right_free_shape)
    right_free_size *= s;
  if (right_free_size == 0)
    right_free_size = 1;

  size_t contract_size = 1;
  for (auto s : contract_shape)
    contract_size *= s;
  if (contract_size == 0)
    contract_size = 1;

  // Build output shape: batch + left_free + right_free
  result->shape = batch_shape;
  result->shape.insert(result->shape.end(), left_free_shape.begin(),
                       left_free_shape.end());
  result->shape.insert(result->shape.end(), right_free_shape.begin(),
                       right_free_shape.end());

  std::visit(
      [&](auto &left_arr) {
        using T = typename std::decay_t<decltype(left_arr)>::Scalar;
        auto &right_arr = std::get<FlatArray<T>>(right->data());
        auto &out_arr = result->data().emplace<FlatArray<T>>();

        size_t total_out = batch_size * left_free_size * right_free_size;
        out_arr.resize(total_out);

        // When an operand's axes are already in [batch, free, contract] (left)
        // or [batch, contract, free] (right) order, its row-major buffer is
        // the matrix the multiply needs, so it is used in place. This covers
        // matrix-vector {m, k} . {k}, vector-matrix {k} . {k, n} and batched
        // matmul in the standard layout, which otherwise paid for a full copy
        // of the matrix on every call.
        auto is_identity = [](const std::vector<int> &perm) {
          for (size_t i = 0; i < perm.size(); ++i) {
            if (perm[i] != static_cast<int>(i))
              return false;
          }
          return true;
        };
        const bool left_in_place = is_identity(left_perm);
        const bool right_in_place = is_identity(right_perm);

        FlatArray<T> left_transposed;
        FlatArray<T> right_transposed;
        if (!left_in_place)
          left_transposed.resize(left_arr.size());
        if (!right_in_place)
          right_transposed.resize(right_arr.size());

        // Transpose left: apply permutation to get [batch, free, contract]
        // order
        if (!left_in_place) {
          std::vector<size_t> left_src_strides(left_rank);
          size_t stride = 1;
          for (int i = left_rank - 1; i >= 0; --i) {
            left_src_strides[i] = stride;
            stride *= left->shape[i];
          }

          std::vector<int64_t> left_transposed_shape(left_rank);
          for (int i = 0; i < left_rank; ++i) {
            left_transposed_shape[i] = left->shape[left_perm[i]];
          }

          std::vector<size_t> left_dst_strides(left_rank);
          stride = 1;
          for (int i = left_rank - 1; i >= 0; --i) {
            left_dst_strides[i] = stride;
            stride *= left_transposed_shape[i];
          }

          std::vector<size_t> coords(left_rank);
          for (size_t src_idx = 0; src_idx < left_arr.size(); ++src_idx) {
            // Decode src_idx to coordinates
            size_t temp = src_idx;
            for (int d = left_rank - 1; d >= 0; --d) {
              coords[d] = temp % left->shape[d];
              temp /= left->shape[d];
            }

            // Apply permutation and encode to dst_idx
            size_t dst_idx = 0;
            for (int d = 0; d < left_rank; ++d) {
              dst_idx += coords[left_perm[d]] * left_dst_strides[d];
            }

            left_transposed[dst_idx] = left_arr[src_idx];
          }
        }

        // Transpose right: apply permutation to get [batch, contract, free]
        // order
        if (!right_in_place) {
          std::vector<size_t> right_src_strides(right_rank);
          size_t stride = 1;
          for (int i = right_rank - 1; i >= 0; --i) {
            right_src_strides[i] = stride;
            stride *= right->shape[i];
          }

          std::vector<int64_t> right_transposed_shape(right_rank);
          for (int i = 0; i < right_rank; ++i) {
            right_transposed_shape[i] = right->shape[right_perm[i]];
          }

          std::vector<size_t> right_dst_strides(right_rank);
          stride = 1;
          for (int i = right_rank - 1; i >= 0; --i) {
            right_dst_strides[i] = stride;
            stride *= right_transposed_shape[i];
          }

          std::vector<size_t> coords(right_rank);
          for (size_t src_idx = 0; src_idx < right_arr.size(); ++src_idx) {
            // Decode src_idx to coordinates
            size_t temp = src_idx;
            for (int d = right_rank - 1; d >= 0; --d) {
              coords[d] = temp % right->shape[d];
              temp /= right->shape[d];
            }

            // Apply permutation and encode to dst_idx
            size_t dst_idx = 0;
            for (int d = 0; d < right_rank; ++d) {
              dst_idx += coords[right_perm[d]] * right_dst_strides[d];
            }

            right_transposed[dst_idx] = right_arr[src_idx];
          }
        }

        T *left_data = left_in_place ? left_arr.data() : left_transposed.data();
        T *right_data =
            right_in_place ? right_arr.data() : right_transposed.data();

        // Now perform batched matrix multiplication
        // For each batch element: (left_free_size x contract_size) *
        // (contract_size x right_free_size)
        for (size_t b = 0; b < batch_size; ++b) {
          size_t left_offset = b * left_free_size * contract_size;
          size_t right_offset = b * contract_size * right_free_size;
          size_t out_offset = b * left_free_size * right_free_size;

          // Map to Eigen matrices for this batch element
          Eigen::Map<
              Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
              left_mat(left_data + left_offset, left_free_size, contract_size);
          Eigen::Map<
              Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
              right_mat(right_data + right_offset, contract_size,
                        right_free_size);
          Eigen::Map<
              Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
              out_mat(out_arr.data() + out_offset, left_free_size,
                      right_free_size);

          // Use Eigen's optimized matrix multiplication
          out_mat.noalias() = left_mat * right_mat;
        }
      },
      left->data());

  return result;
}
FINE_NIF(dot_nif, 0);

// Triangular Solve operation
// Solves the system A*X = B or X*A = B where A is triangular
fine::ResourcePtr<EigenTensor>
triangular_solve_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> a,
                     fine::ResourcePtr<EigenTensor> b, bool lower,
                     bool left_side, int64_t transform_a) {
  try {
    auto result = fine::make_resource<EigenTensor>();
    result->shape = b->shape;

    // Get matrix dimensions
    size_t a_rows = a->shape[a->shape.size() - 2];
    size_t a_cols = a->shape[a->shape.size() - 1];
    size_t b_rows = b->shape[b->shape.size() - 2];
    size_t b_cols = b->shape[b->shape.size() - 1];

    // Validate that A is square
    if (a_rows != a_cols) {
      throw std::runtime_error("triangular_solve: matrix A must be square");
    }

    // Calculate batch info
    size_t a_matrix_size = a_rows * a_cols;
    size_t b_matrix_size = b_rows * b_cols;
    size_t a_total_size = 1;
    for (auto s : a->shape)
      a_total_size *= s;
    size_t b_total_size = 1;
    for (auto s : b->shape)
      b_total_size *= s;

    if (a_total_size == 0 || b_total_size == 0) {
      std::visit(
          [&](auto &b_arr) {
            using T = typename std::decay_t<decltype(b_arr)>::Scalar;
            result->data().emplace<FlatArray<T>>();
          },
          b->data());
      return result;
    }

    size_t num_batches = a_total_size / a_matrix_size;
    if (b_total_size / b_matrix_size != num_batches) {
      throw std::runtime_error("triangular_solve: batch size mismatch");
    }

    std::visit(
        [&](auto &a_arr) {
          using T = typename std::decay_t<decltype(a_arr)>::Scalar;

          std::visit(
              [&](auto &b_arr) {
                using BT = typename std::decay_t<decltype(b_arr)>::Scalar;

                // Ensure both matrices have the same scalar type
                if constexpr (std::is_same_v<T, BT>) {
                  auto &res_arr = result->data().emplace<FlatArray<T>>();
                  res_arr.resize(b_total_size);

                  using Matrix = Eigen::Matrix<T, Eigen::Dynamic,
                                               Eigen::Dynamic, Eigen::RowMajor>;

                  for (size_t batch_idx = 0; batch_idx < num_batches;
                       ++batch_idx) {
                    size_t a_offset = batch_idx * a_matrix_size;
                    size_t b_offset = batch_idx * b_matrix_size;

                    Eigen::Map<const Matrix> a_mat(a_arr.data() + a_offset,
                                                   a_rows, a_cols);
                    Eigen::Map<const Matrix> b_mat(b_arr.data() + b_offset,
                                                   b_rows, b_cols);

                    Matrix x;

                    if (left_side) {
                      // Solve A*X = B
                      if (transform_a == 0) {
                        // No transformation
                        if (lower) {
                          x = a_mat.template triangularView<Eigen::Lower>()
                                  .solve(b_mat);
                        } else {
                          x = a_mat.template triangularView<Eigen::Upper>()
                                  .solve(b_mat);
                        }
                      } else if (transform_a == 1) {
                        // Transpose
                        if (lower) {
                          x = a_mat.transpose()
                                  .template triangularView<Eigen::Upper>()
                                  .solve(b_mat);
                        } else {
                          x = a_mat.transpose()
                                  .template triangularView<Eigen::Lower>()
                                  .solve(b_mat);
                        }
                      } else if (transform_a == 2) {
                        // Adjoint (conjugate transpose)
                        if (lower) {
                          x = a_mat.adjoint()
                                  .template triangularView<Eigen::Upper>()
                                  .solve(b_mat);
                        } else {
                          x = a_mat.adjoint()
                                  .template triangularView<Eigen::Lower>()
                                  .solve(b_mat);
                        }
                      }
                    } else {
                      // Solve X*A = B, which is equivalent to A^T*X^T = B^T
                      Matrix b_t = b_mat.transpose();
                      Matrix x_t;

                      if (transform_a == 0) {
                        // No transformation
                        if (lower) {
                          x_t = a_mat.transpose()
                                    .template triangularView<Eigen::Upper>()
                                    .solve(b_t);
                        } else {
                          x_t = a_mat.transpose()
                                    .template triangularView<Eigen::Lower>()
                                    .solve(b_t);
                        }
                      } else if (transform_a == 1) {
                        // Transpose
                        if (lower) {
                          x_t = a_mat.template triangularView<Eigen::Lower>()
                                    .solve(b_t);
                        } else {
                          x_t = a_mat.template triangularView<Eigen::Upper>()
                                    .solve(b_t);
                        }
                      } else if (transform_a == 2) {
                        // Adjoint (conjugate transpose)
                        if (lower) {
                          x_t = a_mat.conjugate()
                                    .template triangularView<Eigen::Lower>()
                                    .solve(b_t);
                        } else {
                          x_t = a_mat.conjugate()
                                    .template triangularView<Eigen::Upper>()
                                    .solve(b_t);
                        }
                      }

                      x = x_t.transpose();
                    }

                    // Copy result to flat array
                    Eigen::Map<Matrix>(res_arr.data() + b_offset, b_rows,
                                       b_cols) = x;
                  }
                } else {
                  throw std::runtime_error(
                      "triangular_solve: type mismatch between A and B");
                }
              },
              b->data());
        },
        a->data());

    return result;
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("triangular_solve_nif error: ") +
                             e.what());
  }
}
FINE_NIF(triangular_solve_nif, 0);

template <typename T>
bool matrix_is_positive_hermitian(const T *data, int64_t n) {
  for (int64_t i = 0; i < n; ++i) {
    const T diag = data[i * n + i];

    if constexpr (std::is_floating_point_v<T>) {
      if (!(diag > static_cast<T>(0))) {
        return false;
      }
    } else if (!(diag.real() > 0) || diag.imag() != 0) {
      return false;
    }

    for (int64_t j = 0; j < i; ++j) {
      const T lower = data[i * n + j];
      const T upper = data[j * n + i];

      if constexpr (std::is_floating_point_v<T>) {
        if (lower != upper) {
          return false;
        }
      } else if (lower != std::conj(upper)) {
        return false;
      }
    }
  }

  return true;
}

// LLT factors a Hermitian positive-definite matrix. A failed factorization
// returns :error and the caller keeps the generic implementation.
std::variant<fine::Ok<fine::ResourcePtr<EigenTensor>>, fine::Error<>>
cholesky_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  const auto rank = tensor->shape.size();
  if (rank < 2) {
    return fine::Error<>{};
  }

  const int64_t n = tensor->shape[rank - 1];
  if (n <= 0 || tensor->shape[rank - 2] != n) {
    return fine::Error<>{};
  }

  int64_t total = 1;
  for (auto dim : tensor->shape) {
    total *= dim;
  }

  const int64_t matrix_size = n * n;
  const int64_t batches = total / matrix_size;
  auto result = fine::make_resource<EigenTensor>();
  result->shape = tensor->shape;
  bool ok = true;

  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        constexpr bool supported = std::is_floating_point_v<T> ||
                                   std::is_same_v<T, std::complex<float>> ||
                                   std::is_same_v<T, std::complex<double>>;
        if constexpr (supported) {
          auto &out_arr = result->data().emplace<FlatArray<T>>();
          out_arr.resize(static_cast<size_t>(total));

          using Col =
              Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
          using Row =
              Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

          for (int64_t batch = 0; batch < batches && ok; ++batch) {
            const auto offset = batch * matrix_size;
            Eigen::Map<const Row> input(in_arr.data() + offset, n, n);
            Col column_major = input;
            Eigen::LLT<Col> factorization(column_major);

            if (factorization.info() != Eigen::Success) {
              ok = false;
              break;
            }

            Eigen::Map<Row> output(out_arr.data() + offset, n, n);
            output.setZero();
            output.template triangularView<Eigen::Lower>() =
                factorization.matrixL();
          }
        } else {
          ok = false;
        }
      },
      tensor->data());

  if (!ok) {
    return fine::Error<>{};
  }

  return fine::Ok(result);
}
FINE_NIF(cholesky_nif, 0);

// A failed LLT walks the matrix. Callers skip it when this is false.
bool positive_hermitian_nif(ErlNifEnv *env, fine::ResourcePtr<EigenTensor> tensor) {
  const auto rank = tensor->shape.size();
  if (rank < 2) {
    return false;
  }

  const int64_t n = tensor->shape[rank - 1];
  if (n <= 0 || tensor->shape[rank - 2] != n) {
    return false;
  }

  int64_t total = 1;
  for (auto dim : tensor->shape) {
    total *= dim;
  }

  const int64_t matrix_size = n * n;
  const int64_t batches = total / matrix_size;
  bool ok = true;

  std::visit(
      [&](auto &in_arr) {
        using T = typename std::decay_t<decltype(in_arr)>::Scalar;
        constexpr bool supported = std::is_floating_point_v<T> ||
                                   std::is_same_v<T, std::complex<float>> ||
                                   std::is_same_v<T, std::complex<double>>;
        if constexpr (supported) {
          for (int64_t batch = 0; batch < batches && ok; ++batch) {
            ok = matrix_is_positive_hermitian<T>(in_arr.data() + batch * matrix_size, n);
          }
        } else {
          ok = false;
        }
      },
      tensor->data());

  return ok;
}
FINE_NIF(positive_hermitian_nif, 0);
