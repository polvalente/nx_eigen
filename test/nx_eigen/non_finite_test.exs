defmodule NxEigen.NonFiniteTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_equal: 2]

  setup do
    Nx.default_backend(NxEigen.Backend)
    :ok
  end

  describe "arg reductions" do
    test "tie_break: :high picks the last index when every value is the starting limit" do
      for type <- [:f32, :f64] do
        low = Nx.tensor([:neg_infinity, :neg_infinity], type: type)
        high = Nx.tensor([:infinity, :infinity], type: type)

        assert_equal(Nx.argmax(low, tie_break: :high), Nx.tensor(1))
        assert_equal(Nx.argmin(high, tie_break: :high), Nx.tensor(1))
      end
    end
  end

  describe "element-wise max and min" do
    test "propagate a NaN from either argument at any size" do
      for type <- [:f32, :f64], size <- [1, 2, 33] do
        nan = Nx.broadcast(Nx.tensor(:nan, type: type), {size})
        one = Nx.broadcast(Nx.tensor(1.0, type: type), {size})

        for {left, right} <- [{nan, one}, {one, nan}], fun <- [&Nx.max/2, &Nx.min/2] do
          assert_equal(fun.(left, right), nan)
        end
      end
    end
  end
end
