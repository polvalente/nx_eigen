defmodule NxEigen.MathEdgesTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_all_close: 3]

  setup do
    Nx.default_backend(NxEigen.Backend)
    :ok
  end

  test "cbrt returns the real root of a negative number" do
    for type <- [:f32, :f64] do
      assert_all_close(
        Nx.cbrt(Nx.tensor([-8.0, 27.0, :neg_infinity], type: type)),
        Nx.tensor([-2.0, 3.0, :neg_infinity], type: type),
        ulps: 1
      )
    end
  end

  test "erf_inv inverts erf up to the edges of the domain" do
    values = [-0.9999999, -0.9, -0.5, -1.0e-8, 1.0e-8, 0.3, 0.75, 0.999999999]
    input = Nx.tensor(values, type: :f64)

    assert_all_close(Nx.erf(Nx.erf_inv(input)), input, atol: 0.0, rtol: 1.0e-14)
  end
end
