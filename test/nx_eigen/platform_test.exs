defmodule NxEigen.PlatformTest do
  # Behaviour that x86_64 and ARM hardware do not give for free.
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_equal: 2]

  setup do
    Nx.default_backend(NxEigen.Backend)
    :ok
  end

  test "as_type from float to integer" do
    for type <- [:f32, :f64] do
      input = Nx.tensor([:infinity, :nan, :neg_infinity, -1.0, 300.0], type: type)

      for {target, expected} <- [
            u8: [255, 0, 0, 255, 44],
            u64: [18_446_744_073_709_551_615, 0, 0, 18_446_744_073_709_551_615, 300],
            s64: [9_223_372_036_854_775_807, 0, -9_223_372_036_854_775_808, -1, 300]
          ] do
        assert_equal(Nx.as_type(input, target), Nx.tensor(expected, type: target))
      end
    end
  end

  test "as_type wraps large finite floats like the binary backend" do
    values = [1.0e20, -1.0e20, 9.223372036854775807e18, -1.5e19, 2.5e9, -129.7]

    for type <- [:f32, :f64], target <- [:s8, :s32, :s64, :u8, :u32, :u64] do
      input = Nx.tensor(values, type: type)
      reference = Nx.backend_copy(input, Nx.BinaryBackend)

      expected =
        Nx.with_default_backend(Nx.BinaryBackend, fn -> Nx.as_type(reference, target) end)

      assert Nx.to_binary(Nx.as_type(input, target)) == Nx.to_binary(expected)
    end
  end

  test "pow matches libm at any size" do
    for size <- [1, 33] do
      base = Nx.broadcast(Nx.tensor(4 - 7 / 3, type: :f32), {size})

      assert_equal(Nx.pow(base, 2), Nx.multiply(base, base))
    end
  end

  test "sqrt is exact and keeps infinity at any size" do
    for type <- [:f32, :f64], size <- [1, 33] do
      for {input, expected} <- [{1.0, 1.0}, {4.0, 2.0}, {:infinity, :infinity}] do
        tensor = Nx.broadcast(Nx.tensor(input, type: type), {size})

        assert_equal(Nx.sqrt(tensor), Nx.broadcast(Nx.tensor(expected, type: type), {size}))
      end
    end
  end
end
