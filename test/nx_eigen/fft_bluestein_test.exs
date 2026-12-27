defmodule NxEigen.FFTBluesteinTest do
  # Every check of the excluded "Nx.fft/2 Bluestein clause" conformance test. The
  # bounds are the largest errors measured on the FFTW and Eigen FFT builds. FFTW
  # on x86_64 Linux has the largest zero bin error.
  use ExUnit.Case, async: true

  import Nx.Testing

  test "single-precision FFT of a length that is not a power of two" do
    Nx.default_backend(NxEigen.Backend)

    input = Nx.tile(Nx.tensor([1, 1, 1, 0, 0, 0], type: :f32), [400])
    spectrum = Nx.fft(input)

    non_zero_idx = Nx.tensor([0, 400, 1200, 2000])
    result = Nx.take(spectrum, non_zero_idx)

    expected = [
      1200,
      Complex.new(400, -692.820323),
      400,
      Complex.new(400, 692.820323)
    ]

    assert_all_close(result, Nx.tensor(expected, type: :c64), ulps: 1)
    assert Nx.type(result) == {:c, 64}
    assert Nx.shape(result) == {4}

    zeros_check =
      Nx.indexed_put(
        spectrum,
        Nx.new_axis(non_zero_idx, 1),
        Nx.tensor([0, 0, 0, 0], type: :c64)
      )

    round_trip = Nx.ifft(spectrum)

    # Measured together so that one failing run reports every error.
    max_abs = fn tensor -> tensor |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number() end

    errors = [
      zero_bins_real: max_abs.(Nx.real(zeros_check)),
      zero_bins_imag: max_abs.(Nx.imag(zeros_check)),
      round_trip_real: max_abs.(Nx.subtract(Nx.real(round_trip), input)),
      round_trip_imag: max_abs.(Nx.imag(round_trip))
    ]

    bounds = [
      zero_bins_real: 3.0518e-5,
      zero_bins_imag: 3.0518e-5,
      round_trip_real: 1.1921e-7,
      round_trip_imag: 1.1921e-7
    ]

    assert Enum.all?(errors, fn {name, error} -> error <= bounds[name] end), inspect(errors)
    assert Nx.shape(zeros_check) == {2400}
    assert Nx.shape(round_trip) == {2400}
  end
end
