defmodule NxEigen.Conformance do
  @moduledoc false

  # NxEigen rounds in a different order from Nx.BinaryBackend, which computes in
  # double precision and rounds once. Each entry is the smallest `ulps` that
  # passes on both the FFTW and the Eigen FFT builds.
  @one_ulp [
    # Sums, products and divisions accumulated in the output precision.
    {"Nx.covariance/1", "calculates the covariance of a tensor"},
    {"Nx.covariance/1", "with tensor batch"},
    {"Nx.covariance/2", "complex values"},
    {"Nx.covariance/2", "population covariance"},
    {"Nx.covariance/2", "promotes integers to floats"},
    {"Nx.covariance/2", "sample covariance"},
    {"Nx.covariance/2", "uses optional ddof"},
    {"Nx.variance/2", "promotes integers to floats"},
    # libc++ complex functions evaluated in single precision, or in double
    # precision with different intermediate rounding.
    {"Nx.pow/2", "complex scalars"},
    {"Nx.acos/1", "complex scalar"},
    {"Nx.acosh/1", "complex values"},
    {"Nx.atanh/1", "complex scalar"},
    {"Nx.cbrt/1", "complex scalar"},
    {"Nx.cos/1", "complex scalar"},
    {"Nx.cosh/1", "complex scalar"},
    {"Nx.sigmoid/1", "complex scalar"},
    {"Nx.sinh/1", "complex scalar"},
    {"Nx.sqrt/1", "complex scalar"},
    {"Nx.tan/1", "complex scalar"},
    {"Nx.tanh/1", "complex scalar"},
    # atan2f rounds pi down where the double result rounds up.
    {"Nx.atan2/2", "broadcasts a scalar over named axes"},
    # More accurate than the reference value, which is off in the last digits.
    {"Nx.erf_inv/1", "named tensor"},
    {"Nx.erf_inv/1", "scalar"},
    # Eigen's vectorized exp differs from libm in the last bit.
    {"Nx.exp/1", "double precision"},
    # Eigen decompositions and solvers order their operations differently.
    {"Nx.LinAlg.least_squares/3", "overdetermined system"},
    {"Nx.LinAlg.lu/1", "factors of batched matrices multiply back"},
    {"Nx.LinAlg.solve/2", "batched matrix right-hand sides"},
    {"Nx.LinAlg.triangular_solve/3", "integer upper matrix"}
  ]

  @two_ulps [
    # Accumulated in single precision over larger magnitudes.
    {"Nx.covariance/2", "batched input"},
    # std::asin in single precision.
    {"Nx.asin/1", "complex scalar"},
    # Single-precision solve of a rank deficient system.
    {"Nx.LinAlg.least_squares/3", "underdetermined system"}
  ]

  # NxEigen supports neither f8, f16 and bf16 nor sub-byte types.
  # test/nx_eigen/supported_dtypes_test.exs keeps the supported types of the
  # tests that also loop over those.
  @unsupported_dtypes [
    # bf16
    {"Nx.argmax/1", "compiled across types"},
    {"Nx.argmin/1", "compiled across types"},
    {"Nx.imag/1", "bf16 input"},
    {"Nx.real/1", "bf16 input"},
    {"Nx.concatenate/2", "compiled mixed types"},
    # f16
    {"Nx.as_type/2", "non-finite values to f16"},
    {"Nx.log2/1", "equals log/2 with base 2"},
    {"Nx.log10/1", "equals log/2 with base 10"},
    {"Nx.LinAlg.qr/2", "wide and rank deficient f16 matrices"},
    {"Nx.LinAlg.triangular_solve/3", "f16 matrices"},
    # f8, f16, bf16 and 2 and 4 bit integers
    {"Nx.pad/3", "pad value of a wider type"},
    # bf16 and f16
    {"Nx.LinAlg.determinant/1", "linearly dependent rows give 0"},
    {"Nx.LinAlg.invert/1", "keeps the input type"},
    # 2 and 4 bit integers
    {"Nx.indexed_add/3", "all integer types in indices"},
    {"Nx.from_binary/2", "round-trips sub-byte tensors whose binary is not byte-aligned"}
  ]

  # Precision exclusion: after its tolerance-aware assertion the test bounds the
  # zero bins by 1.0e-9 and the round trip by 1.0e-8, which a single-precision
  # FFT does not reach. test/nx_eigen/fft_bluestein_test.exs keeps every check.
  @unreachable_precision [
    {"Nx.fft/2", "Bluestein clause"}
  ]

  # On Linux, glibc rounds the last bit differently from the macOS libm the
  # reference values come from, on both x86_64 and aarch64.
  @linux_one_ulp [
    {"Nx.acos/1", "named tensor"},
    {"Nx.acosh/1", "compiled"},
    {"Nx.asin/1", "named tensor"},
    {"Nx.atan/1", "named tensor"},
    {"Nx.atanh/1", "named tensor"},
    {"Nx.cbrt/1", "named tensor"},
    {"Nx.erf/1", "named tensor"},
    {"Nx.erf/1", "scalar"},
    {"Nx.erfc/1", "named tensor"},
    {"Nx.erfc/1", "scalar"},
    {"Nx.expm1/1", "NaN and infinity"},
    {"Nx.expm1/1", "compiled"},
    {"Nx.expm1/1", "keeps axis names"},
    {"Nx.expm1/1", "promotes integers to floats"},
    {"Nx.expm1/1", "real values"},
    {"Nx.expm1/1", "vectorized input"},
    {"Nx.log1p/1", "double precision"},
    {"Nx.sinh/1", "named tensor"},
    {"Nx.tan/1", "named tensor"},
    {"Nx.tan/1", "scalar"}
  ]

  # Eigen's vectorized f64 log on x86_64 differs from libm in the last bit, on
  # both Linux and macOS.
  @x86_64_one_ulp [
    {"Nx.log/1", "near zero or one"}
  ]

  # Apple's x86_64 libm rounds atanh differently from its arm64 one.
  @macos_x86_64_one_ulp [
    {"Nx.atanh/1", "named tensor"},
    {"Nx.atanh/1", "scalar"}
  ]

  def configure do
    platform_one_ulp =
      case {:os.type(), x86_64?()} do
        {{:unix, :linux}, true} -> @linux_one_ulp ++ @x86_64_one_ulp
        {{:unix, :linux}, false} -> @linux_one_ulp
        {{:unix, :darwin}, true} -> @x86_64_one_ulp ++ @macos_x86_64_one_ulp
        _ -> []
      end

    tolerances =
      for {tests, ulps} <- [{@one_ulp ++ platform_one_ulp, 1}, {@two_ulps, 2}],
          {describe, test} <- tests do
        {describe, test, ulps: ulps}
      end

    Nx.Testing.conformance(tolerances, backend: NxEigen.Backend)
    Nx.Testing.conformance_exclude(@unsupported_dtypes ++ @unreachable_precision)
  end

  defp x86_64? do
    :system_architecture |> :erlang.system_info() |> List.starts_with?(~c"x86_64")
  end
end
