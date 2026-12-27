defmodule NxEigen.ReduceTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_equal: 2]

  setup do
    Nx.default_backend(NxEigen.Backend)
    :ok
  end

  test "reduce/4 and window_reduce/5 accept a reducer that closes over a tensor" do
    tensor = Nx.tensor([[1, 2, 3], [4, 5, 6]])
    offset = Nx.tensor(10)
    fun = fn x, acc -> Nx.add(acc, Nx.add(x, offset)) end

    reduced = Nx.reduce(tensor, 0, [axes: [1]], fun)
    windowed = Nx.window_reduce(tensor, 0, {1, 2}, fun)

    assert reduced.data.__struct__ == NxEigen.Backend
    assert windowed.data.__struct__ == NxEigen.Backend
    assert_equal(reduced, Nx.tensor([36, 45]))
    assert_equal(windowed, Nx.tensor([[23, 25], [29, 31]]))
    assert Nx.default_backend() == {NxEigen.Backend, []}
  end

  test "reduce/4 returns the accumulator type when it is wider than the input" do
    result = Nx.reduce(Nx.tensor([1, 2, 3], type: :u8), Nx.tensor(0.5, type: :f64), &Nx.add/2)

    assert_equal(result, Nx.tensor(6.5, type: :f64))
  end
end
