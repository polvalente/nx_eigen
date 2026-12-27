defmodule NxEigen.FFTConcurrencyTest do
  # NIFs run on several schedulers at once, and FFTW's planner is not thread safe.
  use ExUnit.Case, async: true

  test "concurrent transforms of many lengths" do
    results =
      1..32
      |> Task.async_stream(
        fn worker ->
          Nx.default_backend(NxEigen.Backend)

          for i <- 1..100, type <- [:c64, :c128] do
            length = 2 + rem(worker * 131 + i * 17, 500)
            input = Nx.broadcast(Nx.tensor(1, type: type), {length})
            result = input |> Nx.fft() |> Nx.ifft()

            assert result.data.__struct__ == NxEigen.Backend
            Nx.Testing.assert_all_close(result, input, atol: 1.0e-3)
          end

          :done
        end,
        max_concurrency: 32,
        timeout: :infinity
      )
      |> Enum.to_list()

    assert results == List.duplicate({:ok, :done}, 32)
  end
end
