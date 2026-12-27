defmodule NxEigen.SupportedDtypesTest do
  # The supported dtypes of conformance tests that are excluded because they
  # also loop over unsupported ones.
  use ExUnit.Case, async: true

  import Nx.Testing

  setup do
    Nx.default_backend(NxEigen.Backend)
    :ok
  end

  test "compiled argmax and argmin" do
    for type <- [:s32, :s64, :s8, :u8, :f32, :f64] do
      input = Nx.tensor([1, 2, 3], type: type)

      assert_equal(Nx.Defn.jit(&Nx.argmax/1).(input), Nx.tensor(2, type: :s32))
      assert_equal(Nx.Defn.jit(&Nx.argmin/1).(input), Nx.tensor(0, type: :s32))
    end

    matrix = Nx.tensor([[1, 2, 3], [4, 5, 6]])

    assert_equal(Nx.Defn.jit(&Nx.argmax/1).(matrix), Nx.tensor(5, type: :s32))
    assert_equal(Nx.Defn.jit(&Nx.argmin/1).(matrix), Nx.tensor(0, type: :s32))
  end

  test "log2 and log10 match log with a base" do
    for type <- [f: 64, c: 64], {fun, base} <- [{&Nx.log2/1, 2}, {&Nx.log10/1, 10}] do
      input = Nx.tensor([base, base ** 2, base ** 3], type: type)
      result = fun.(input)

      assert Nx.type(result) == type
      assert_all_close(result, Nx.log(input, base), ulps: 2)
    end
  end

  test "pad with a value of a wider type" do
    for type <- [:f32, :f64] do
      result = Nx.pad(Nx.tensor([1.0, 2.0], type: type), Nx.tensor(0.5, type: :f64), [{1, 0, 0}])

      assert_equal(result, Nx.tensor([0.5, 1.0, 2.0], type: :f64))
    end

    for kind <- [:s, :u], width <- [8, 16, 32, 64] do
      result = Nx.pad(Nx.tensor([0, 1], type: {kind, width}), 0.5, [{1, 0, 0}])

      assert_equal(result, Nx.tensor([0.5, 0.0, 1.0]))
    end

    assert_equal(Nx.pad(Nx.tensor(1), 0.5, []), Nx.tensor(1.0))

    assert_equal(
      Nx.pad(Nx.tensor([[1, 2], [3, 4]]), 0.5, [{1, 0, 0}, {0, 1, 1}]),
      Nx.tensor([[0.5, 0.5, 0.5, 0.5], [1.0, 0.5, 2.0, 0.5], [3.0, 0.5, 4.0, 0.5]])
    )

    assert_equal(
      Nx.pad(Nx.tensor([1, 2], type: :u8), -1, [{1, 1, 0}]),
      Nx.tensor([-1, 1, 2, -1], type: :s16)
    )
  end

  test "indexed_add with every supported index type" do
    for kind <- [:u, :s], width <- [8, 16, 32, 64] do
      indices = Nx.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], type: {kind, width})
      result = Nx.indexed_add(Nx.broadcast(0, {2, 2}), indices, Nx.tensor([1, 2, 3, 4]))

      assert_equal(result, Nx.tensor([[1, 2], [3, 4]]))
    end
  end

  test "determinant of linearly dependent rows is 0" do
    for type <- [:f32, :f64],
        rows <- [
          [[1.0, 0.0], [3.0, 0.0]],
          [[1.0, 2.0, 3.0], [-1.0, -2.0, -3.0], [4.0, 5.0, 6.0]],
          [[1.0, 2.0, 3.0, 0], [-1.0, -2.0, -3.0, 0], [4.0, 5.0, 6.0, 0], [4.0, 5.0, 6.0, 0]],
          List.duplicate([1.0, 2.0, 3.0, 4.0], 4)
        ] do
      determinant = Nx.LinAlg.determinant(Nx.tensor(rows, type: type))

      assert_all_close(determinant, 0, atol: 1.0e-4, rtol: 1.0e-4)
    end
  end

  test "invert keeps the input type" do
    for type <- [:f32, :f64] do
      result = Nx.LinAlg.invert(Nx.tensor([[2, 0], [0, 4]], type: type))

      assert_equal(result, Nx.tensor([[0.5, 0], [0, 0.25]], type: type))
    end
  end

  test "compiled concatenate of mixed types" do
    t1 = Nx.iota({2, 2, 2}, type: :f32)
    t2 = Nx.iota({1, 2, 2}, type: :u8)
    result = Nx.Defn.jit(fn a, b -> Nx.concatenate([a, b], axis: 0) end).(t1, t2)

    assert_equal(
      result,
      Nx.tensor(
        [[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[0, 1], [2, 3]]],
        type: :f32
      )
    )
  end

  test "qr of wide and rank deficient matrices" do
    for type <- [:f32, :f64],
        t <- [
          Nx.iota({3, 4}, type: type),
          Nx.tensor([[1, 0, 2], [3, 0, 4], [5, 0, 6]], type: type)
        ] do
      {q, r} = Nx.LinAlg.qr(t)

      assert Nx.type(q) == Nx.type(t)
      assert_all_close(Nx.dot(q, r), t, atol: 1.0e-5)
    end
  end
end
