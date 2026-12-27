defmodule NxEigen.FFTBluesteinTest do
  # Every check of the upstream "Nx.fft/2 Bluestein clause" test. Upstream bounds
  # the zero bins and the round trip below what a single-precision FFT reaches,
  # so these bounds are the errors measured on the FFTW and Eigen FFT builds.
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

    zeros = Nx.broadcast(0, spectrum)
    assert_all_close(Nx.real(zeros_check), zeros, atol: 3.0e-5, rtol: 0.0)
    assert_all_close(Nx.imag(zeros_check), zeros, atol: 3.0e-5, rtol: 0.0)

    round_trip = Nx.ifft(spectrum)
    assert_all_close(input, Nx.real(round_trip), atol: 1.2e-7, rtol: 0.0)
    assert_all_close(zeros, Nx.imag(round_trip), atol: 1.2e-7, rtol: 0.0)
  end
end
