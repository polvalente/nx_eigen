defmodule NxEigen.ConvTest do
  use ExUnit.Case, async: true

  import Nx.Testing, only: [assert_equal: 2]

  test "batch and feature groups match the binary backend" do
    for opts <- [
          [feature_group_size: 2],
          [batch_group_size: 2],
          [feature_group_size: 2, padding: :same, strides: [2, 1]],
          [batch_group_size: 3, input_dilation: [2, 1], kernel_dilation: [1, 2]]
        ] do
      groups = Keyword.get(opts, :feature_group_size, 1)
      batch = 2 * Keyword.get(opts, :batch_group_size, 1)

      [result, expected] =
        for backend <- [NxEigen.Backend, Nx.BinaryBackend] do
          input = Nx.iota({batch, 4, 4, 5}, type: :f32, backend: backend)
          kernel = Nx.iota({6, div(4, groups), 2, 2}, type: :f32, backend: backend)

          Nx.with_default_backend(backend, fn -> Nx.conv(input, kernel, opts) end)
          |> Nx.backend_copy(Nx.BinaryBackend)
        end

      assert_equal(result, expected)
    end
  end
end
