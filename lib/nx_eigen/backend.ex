defmodule NxEigen.Backend do
  @moduledoc """
  Nx.Backend implementation using the Eigen C++ library for high-performance numerical computing.

  This module implements all required callbacks from the `Nx.Backend` behavior, providing
  efficient tensor operations backed by the Eigen library. Operations are executed through
  NIFs (Native Implemented Functions) that call optimized C++ code.

  ## Implementation Details

  - **Tensor storage**: Flat 1D arrays using `Eigen::Array<Scalar, Dynamic, 1>`
  - **Type system**: All Nx types supported via `std::variant` with runtime dispatch
  - **Memory management**: Automatic resource cleanup via BEAM garbage collection
  - **Matrix operations**: Leverages Eigen's BLAS-like optimized routines
  - **FFT operations**: Pluggable interface with FFTW3 as the default implementation

  ## Type Support

  All Nx types are fully supported:
  - Unsigned integers: u8, u16, u32, u64
  - Signed integers: s8, s16, s32, s64
  - Floating point: f32, f64
  - Complex: c64, c128

  ## Performance

  NxEigen is optimized for embedded systems with special tuning for platforms like
  Arduino Uno Q. Matrix operations use Eigen's optimized routines which provide
  BLAS-like performance without external dependencies.

  You typically don't need to interact with this module directly. Use `NxEigen.tensor/2`
  to create tensors with this backend, or set it as your default backend:

      Nx.default_backend(NxEigen.Backend)
  """

  @behaviour Nx.Backend

  defstruct [:state]

  @impl true
  def init(_opts) do
    # Return empty options - this backend doesn't need any configuration
    []
  end

  @impl true
  def block(%Nx.Block.LinAlg.Cholesky{} = block, output, [tensor] = args, default_impl) do
    typed = maybe_upcast(tensor, output.type)

    # A failed LLT walks the matrix. Skip it unless every batch is
    # Hermitian and the diagonal is positive.
    if NxEigen.NIF.positive_hermitian?(typed.data.state) do
      case NxEigen.NIF.cholesky(typed.data.state) do
        {:ok, state} ->
          %{output | data: %__MODULE__{state: state}}

        :error ->
          apply(default_impl, [block | args])
      end
    else
      apply(default_impl, [block | args])
    end
  end

  @impl true
  def block(block, _output, args, default_impl) do
    apply(default_impl, [block | args])
  end

  @impl true
  def from_binary(tensor, binary, _backend_opts) do
    state = NxEigen.NIF.from_binary(binary, tensor.type, tensor.shape)
    %{tensor | data: %__MODULE__{state: state}}
  end

  @impl true
  def to_binary(%Nx.Tensor{data: %__MODULE__{state: state}}, limit) do
    NxEigen.NIF.to_binary(state, limit)
  end

  @impl true
  def as_type(out, tensor) do
    if out.type == tensor.type do
      %{out | data: tensor.data}
    else
      state = NxEigen.NIF.as_type(tensor.data.state, out.type)
      %{out | data: %__MODULE__{state: state}}
    end
  end

  @impl true
  def constant(out, value, _backend_opts) do
    # TODO: create from value directly
    scalar_tensor = Nx.tensor(value, type: out.type, backend: Nx.BinaryBackend)
    scalar_state = NxEigen.NIF.from_binary(Nx.to_binary(scalar_tensor), scalar_tensor.type, {})
    state = NxEigen.NIF.constant(out.type, out.shape, scalar_state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def eye(out, _backend_opts) do
    state = NxEigen.NIF.eye(out.type, out.shape)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def iota(out, axis, _backend_opts) do
    axis = if axis, do: axis, else: -1
    state = NxEigen.NIF.iota(out.type, out.shape, axis)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def reshape(out, tensor) do
    state = NxEigen.NIF.reshape(tensor.data.state, out.shape)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def transpose(out, tensor, axes) do
    state = NxEigen.NIF.transpose(tensor.data.state, axes)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def broadcast(out, tensor, shape, axes) do
    state = NxEigen.NIF.broadcast(tensor.data.state, shape, axes)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def pad(out, tensor, pad_value, config) do
    # Convert pad_value tensor to a number or complex
    val =
      case Nx.to_number(pad_value) do
        %Complex{re: r, im: i} -> {r, i}
        n when is_number(n) -> n
      end

    # Convert config tuples to lists for NIF
    config_lists = Enum.map(config, &Tuple.to_list/1)
    tensor = maybe_upcast(tensor, out.type)
    state = NxEigen.NIF.pad(tensor.data.state, val, config_lists)
    %{out | data: %__MODULE__{state: state}}
  end

  # Reductions
  @reduce_ops [:sum, :product, :reduce_max, :reduce_min]
  for op <- @reduce_ops do
    @impl true
    def unquote(op)(out, tensor, opts) do
      # If axes is nil, reduce over all dimensions
      axes = opts[:axes] || Nx.axes(tensor)
      # Upcast to output type if needed (e.g., s8 -> s32 for sum)
      tensor = maybe_upcast(tensor, out.type)
      state = apply(NxEigen.NIF, unquote(op), [tensor.data.state, axes])
      # If keep_axes is true, the NIF returns a tensor with reduced dimensions,
      # but we need to reshape it to match out.shape (which has size-1 dimensions)
      state = if opts[:keep_axes], do: NxEigen.NIF.reshape(state, out.shape), else: state
      %{out | data: %__MODULE__{state: state}}
    end
  end

  # Logical reductions (all/any) always return u8
  @logical_reduce_ops [:all, :any]
  for op <- @logical_reduce_ops do
    @impl true
    def unquote(op)(out, tensor, opts) do
      # If axes is nil, reduce over all dimensions
      axes = opts[:axes] || Nx.axes(tensor)
      state = apply(NxEigen.NIF, unquote(op), [tensor.data.state, axes])
      # If keep_axes is true, reshape to match out.shape
      state = if opts[:keep_axes], do: NxEigen.NIF.reshape(state, out.shape), else: state
      %{out | data: %__MODULE__{state: state}}
    end
  end

  # Arg reductions
  @arg_reduce_ops [:argmax, :argmin]
  for op <- @arg_reduce_ops do
    @impl true
    def unquote(op)(out, tensor, opts) do
      axis = opts[:axis]
      axis_val = if axis, do: axis, else: -1
      tie_break = opts[:tie_break] || :low
      tie_break_val = if tie_break == :high, do: 1, else: 0
      state = apply(NxEigen.NIF, unquote(op), [tensor.data.state, axis_val, tie_break_val])
      # If keep_axes is true, reshape to match out.shape
      state = if opts[:keep_axes], do: NxEigen.NIF.reshape(state, out.shape), else: state
      # NIF returns int64, but we need to convert to the requested output type
      result = %{out | data: %__MODULE__{state: state}, type: {:s, 64}}

      if out.type != {:s, 64} do
        as_type(out, result)
      else
        result
      end
    end
  end

  # Slicing & Indexing
  @impl true
  def slice(out, tensor, start_indices, lengths, strides) do
    # Convert tensor indices to integers and clamp them
    start_indices = clamp_indices(start_indices, tensor.shape, lengths)
    state = NxEigen.NIF.slice(tensor.data.state, start_indices, lengths, strides)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def put_slice(out, tensor, start_indices, slice) do
    # Upcast inputs to output type to handle mixed types (e.g., s32 tensor + f32 slice)
    tensor = maybe_upcast(tensor, out.type)
    slice = maybe_upcast(slice, out.type)
    # Convert tensor indices to integers and clamp them
    start_indices = clamp_indices(start_indices, tensor.shape, Tuple.to_list(slice.shape))
    state = NxEigen.NIF.put_slice(tensor.data.state, slice.data.state, start_indices)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def select(out, pred, on_true, on_false) do
    # Ensure all inputs are on NxEigen backend
    pred = ensure_backend(pred)
    on_true = ensure_backend(on_true)
    on_false = ensure_backend(on_false)
    # Ensure on_true and on_false have the same type
    on_true = maybe_upcast(on_true, out.type)
    on_false = maybe_upcast(on_false, out.type)
    # Broadcast all inputs to output shape
    pred = maybe_broadcast(pred, out.shape)
    on_true = maybe_broadcast(on_true, out.shape)
    on_false = maybe_broadcast(on_false, out.shape)

    state = NxEigen.NIF.select(pred.data.state, on_true.data.state, on_false.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def gather(out, tensor, indices, opts) do
    # Ensure both tensors are on NxEigen backend
    tensor = ensure_backend(tensor)
    indices = ensure_backend(indices)

    axes = opts[:axes] || [0]

    # Extract the axis to gather from
    # When indices shape is [..., num_axes], we gather using multi-dimensional coordinates
    # Otherwise it's a single-axis gather
    [first_axis | _] = axes

    state = NxEigen.NIF.gather(tensor.data.state, indices.data.state, first_axis)
    %{out | data: %__MODULE__{state: state}}
  end

  # Linear Algebra
  @impl true
  def dot(out, left, contract_axes1, batch_axes1, right, contract_axes2, batch_axes2) do
    # Ensure both tensors are on NxEigen backend
    left = ensure_backend(left)
    right = ensure_backend(right)
    # Convert inputs to output type if needed
    left = if left.type != out.type, do: Nx.as_type(left, out.type), else: left
    right = if right.type != out.type, do: Nx.as_type(right, out.type), else: right

    state =
      NxEigen.NIF.dot(
        left.data.state,
        contract_axes1,
        batch_axes1,
        right.data.state,
        contract_axes2,
        batch_axes2
      )

    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def triangular_solve(out, a, b, opts) do
    # Ensure both tensors are on NxEigen backend
    a = ensure_backend(a)
    b = ensure_backend(b)

    # Cast to output type (which is float) to ensure NIF works with floats
    a = maybe_upcast(a, out.type)
    b = maybe_upcast(b, out.type)

    # Broadcast b to output shape (handles batch broadcasting)
    b = maybe_broadcast(b, out.shape)

    # Determine if B is vector-like (rank difference of 1) or matrix-like (rank difference of 0)
    # We compare ranks of A and OUT.
    rank_diff = tuple_size(a.shape) - tuple_size(out.shape)
    is_vector_b = rank_diff == 1

    num_matrix_dims = if is_vector_b, do: 1, else: 2

    # Calculate batch dimensions from output shape
    batch_dims =
      Tuple.to_list(out.shape) |> Enum.reverse() |> Enum.drop(num_matrix_dims) |> Enum.reverse()

    a_matrix_dims = Tuple.to_list(a.shape) |> Enum.reverse() |> Enum.take(2) |> Enum.reverse()
    target_a_shape = List.to_tuple(batch_dims ++ a_matrix_dims)
    a = maybe_broadcast(a, target_a_shape)

    lower = Keyword.get(opts, :lower, true)
    left_side = Keyword.get(opts, :left_side, true)

    # Conjugation keeps the triangle, so :conjugate is a plain solve on conj(a).
    {a, transform_a} =
      case Keyword.get(opts, :transform_a, :none) do
        :none -> {a, 0}
        :transpose -> {a, 1}
        :adjoint -> {a, 2}
        :conjugate -> {maybe_conjugate(a), 0}
      end

    # Reshape B if it is a vector to make it compatible with C++ NIF (which expects matrix)
    {b_state, out_needs_reshape} =
      if is_vector_b do
        new_shape =
          if left_side do
            Tuple.insert_at(out.shape, tuple_size(out.shape), 1)
          else
            Tuple.insert_at(out.shape, tuple_size(out.shape) - 1, 1)
          end

        {NxEigen.NIF.reshape(b.data.state, new_shape), true}
      else
        {b.data.state, false}
      end

    state = NxEigen.NIF.triangular_solve(a.data.state, b_state, lower, left_side, transform_a)

    state =
      if out_needs_reshape do
        NxEigen.NIF.reshape(state, out.shape)
      else
        state
      end

    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def inspect(%Nx.Tensor{} = tensor, inspect_opts) do
    limit = if inspect_opts.limit == :infinity, do: :infinity, else: inspect_opts.limit + 1

    binary = to_binary(tensor, limit)
    Nx.Backend.inspect(tensor, binary, inspect_opts)
  end

  # Binary ops
  @arithmetic_ops [:add, :subtract, :multiply, :divide, :pow, :min, :max]
  for op <- @arithmetic_ops do
    @impl true
    def unquote(op)(out, l, r) do
      l = maybe_upcast(l, out.type)
      r = maybe_upcast(r, out.type)
      # Broadcast to output shape if needed
      l = maybe_broadcast(l, out.shape)
      r = maybe_broadcast(r, out.shape)
      state = apply(NxEigen.NIF, unquote(op), [l.data.state, r.data.state])
      %{out | data: %__MODULE__{state: state}}
    end
  end

  # Bitwise ops (integer types only)
  @bitwise_ops [:bitwise_and, :bitwise_or, :bitwise_xor, :left_shift, :right_shift]
  for op <- @bitwise_ops do
    @impl true
    def unquote(op)(out, l, r) do
      # Ensure both tensors are on NxEigen backend
      l = ensure_backend(l)
      r = ensure_backend(r)
      # Broadcast to output shape
      l = maybe_broadcast(l, out.shape)
      r = maybe_broadcast(r, out.shape)
      state = apply(NxEigen.NIF, unquote(op), [l.data.state, r.data.state])
      %{out | data: %__MODULE__{state: state}}
    end
  end

  @impl true
  def bitwise_not(out, tensor) do
    state = NxEigen.NIF.bitwise_not(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  # Logical ops (element-wise boolean operations)
  @logical_ops [:logical_and, :logical_or, :logical_xor]
  for op <- @logical_ops do
    @impl true
    def unquote(op)(out, l, r) do
      # Ensure both have the same type (logical ops work on any integer/float type)
      common_type = Nx.Type.merge(l.type, r.type)
      l = maybe_upcast(l, common_type)
      r = maybe_upcast(r, common_type)
      # Broadcast to output shape
      l = maybe_broadcast(l, out.shape)
      r = maybe_broadcast(r, out.shape)
      state = apply(NxEigen.NIF, unquote(op), [l.data.state, r.data.state])
      %{out | data: %__MODULE__{state: state}}
    end
  end

  @comparison_ops [:equal, :not_equal, :greater, :less, :greater_equal, :less_equal]
  for op <- @comparison_ops do
    @impl true
    def unquote(op)(out, l, r) do
      common_type = Nx.Type.merge(l.type, r.type)
      l = maybe_upcast(l, common_type)
      r = maybe_upcast(r, common_type)
      # Broadcast to output shape
      l = maybe_broadcast(l, out.shape)
      r = maybe_broadcast(r, out.shape)
      state = apply(NxEigen.NIF, unquote(op), [l.data.state, r.data.state])
      %{out | data: %__MODULE__{state: state}}
    end
  end

  defp maybe_upcast(tensor, type) do
    # First ensure tensor is on NxEigen backend
    tensor = ensure_backend(tensor)

    if tensor.type == type do
      tensor
    else
      out = Nx.template(tensor.shape, type)
      as_type(out, tensor)
    end
  end

  defp maybe_conjugate(tensor) do
    if Nx.Type.complex?(tensor.type), do: conjugate(tensor, tensor), else: tensor
  end

  defp ensure_backend(%Nx.Tensor{data: %__MODULE__{}} = tensor), do: tensor

  defp ensure_backend(tensor) do
    # Convert tensor from other backend to NxEigen backend
    binary = Nx.to_binary(tensor)
    from_binary(%{tensor | data: %__MODULE__{}}, binary, [])
  end

  defp maybe_broadcast(tensor, target_shape) do
    if tensor.shape == target_shape do
      tensor
    else
      # Need to broadcast - calculate broadcast axes and call our backend's broadcast
      axes = Nx.Shape.broadcast_axes(tensor.shape, target_shape)
      out = %{tensor | shape: target_shape}
      broadcast(out, tensor, target_shape, axes)
    end
  end

  # Unary ops - math operations that require float types
  @float_math_ops [
    :exp,
    :log,
    :sin,
    :cos,
    :tan,
    :asin,
    :acos,
    :atan,
    :sinh,
    :cosh,
    :tanh,
    :asinh,
    :acosh,
    :atanh,
    :sqrt,
    :cbrt,
    :log1p,
    :rsqrt,
    :erf,
    :erfc
  ]
  for op <- @float_math_ops do
    @impl true
    def unquote(op)(out, tensor) do
      # Auto-upcast integers to output float type
      tensor = maybe_upcast(tensor, out.type)
      state = apply(NxEigen.NIF, unquote(op), [tensor.data.state])
      %{out | data: %__MODULE__{state: state}}
    end
  end

  # Unary ops that work on any type
  @general_unary_ops [:abs, :ceil, :floor, :round, :negate, :sign]
  for op <- @general_unary_ops do
    @impl true
    def unquote(op)(out, tensor) do
      state = apply(NxEigen.NIF, unquote(op), [tensor.data.state])
      %{out | data: %__MODULE__{state: state}}
    end
  end

  # Complex operations that may need type conversion
  @impl true
  def conjugate(out, tensor) do
    # Upcast to output type (may convert real to complex)
    tensor = maybe_upcast(tensor, out.type)
    state = NxEigen.NIF.conjugate(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def real(out, tensor) do
    state = NxEigen.NIF.real(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def imag(out, tensor) do
    state = NxEigen.NIF.imag(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  # Special handling for erf_inv, expm1, sigmoid (precision-sensitive, handled separately)
  @impl true
  def erf_inv(out, tensor) do
    tensor = maybe_upcast(tensor, out.type)
    state = NxEigen.NIF.erf_inv(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def expm1(out, tensor) do
    tensor = maybe_upcast(tensor, out.type)
    state = NxEigen.NIF.expm1(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def sigmoid(out, tensor) do
    tensor = maybe_upcast(tensor, out.type)
    state = NxEigen.NIF.sigmoid(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  # Binary math ops
  @impl true
  def atan2(out, l, r) do
    # Auto-upcast to output float type
    l = maybe_upcast(l, out.type)
    r = maybe_upcast(r, out.type)
    # Broadcast to output shape
    l = maybe_broadcast(l, out.shape)
    r = maybe_broadcast(r, out.shape)
    state = NxEigen.NIF.atan2(l.data.state, r.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  # Integer division ops
  @impl true
  def quotient(out, l, r) do
    # Ensure both have the same type
    common_type = Nx.Type.merge(l.type, r.type)
    l = maybe_upcast(l, common_type)
    r = maybe_upcast(r, common_type)
    # Broadcast to output shape
    l = maybe_broadcast(l, out.shape)
    r = maybe_broadcast(r, out.shape)
    state = NxEigen.NIF.quotient(l.data.state, r.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def remainder(out, l, r) do
    # Ensure both have the same type
    common_type = Nx.Type.merge(l.type, r.type)
    l = maybe_upcast(l, common_type)
    r = maybe_upcast(r, common_type)
    # Broadcast to output shape
    l = maybe_broadcast(l, out.shape)
    r = maybe_broadcast(r, out.shape)
    state = NxEigen.NIF.remainder(l.data.state, r.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  # Predicates
  @impl true
  def is_nan(out, tensor) do
    state = NxEigen.NIF.is_nan(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def is_infinity(out, tensor) do
    state = NxEigen.NIF.is_infinity(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  # Utility operations
  # Composed from max and min so that a NaN in any argument propagates.
  @impl true
  def clip(out, tensor, min, max) do
    lower_bounded = __MODULE__.max(out, tensor, min)
    __MODULE__.min(out, lower_bounded, max)
  end

  @impl true
  def squeeze(out, tensor, _axes) do
    # Squeeze is just a reshape with size-1 dimensions removed
    state = NxEigen.NIF.reshape(tensor.data.state, out.shape)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def reverse(out, tensor, axes) do
    state = NxEigen.NIF.reverse(tensor.data.state, axes)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def concatenate(out, tensors, axis) do
    # Ensure all tensors have the same type
    tensors = Enum.map(tensors, &maybe_upcast(&1, out.type))
    states = Enum.map(tensors, & &1.data.state)
    state = NxEigen.NIF.concatenate(states, axis)
    %{out | data: %__MODULE__{state: state}}
  end

  # Sorting
  @impl true
  def sort(out, tensor, opts) do
    axis = opts[:axis] || -1
    direction = if opts[:direction] == :desc, do: 1, else: 0
    state = NxEigen.NIF.sort(tensor.data.state, axis, direction)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def argsort(out, tensor, opts) do
    axis = opts[:axis] || -1
    direction = if opts[:direction] == :desc, do: 1, else: 0
    state = NxEigen.NIF.argsort(tensor.data.state, out.type, axis, direction)
    %{out | data: %__MODULE__{state: state}}
  end

  # Bit manipulation
  @impl true
  def population_count(out, tensor) do
    state = NxEigen.NIF.population_count(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def count_leading_zeros(out, tensor) do
    state = NxEigen.NIF.count_leading_zeros(tensor.data.state)
    %{out | data: %__MODULE__{state: state}}
  end

  # Backend infrastructure
  @impl true
  def backend_copy(tensor, backend, opts) do
    backend.from_binary(tensor, to_binary(tensor, :infinity), opts)
  end

  @impl true
  def backend_deallocate(%__MODULE__{}) do
    # Resources are automatically deallocated by BEAM
    :ok
  end

  @impl true
  def backend_transfer(tensor, backend, opts) do
    backend_copy(tensor, backend, opts)
  end

  @impl true
  def to_batched(out, tensor, opts) do
    leftover = opts[:leftover]

    batch_size = elem(out.shape, 0)
    axis_size = elem(tensor.shape, 0)

    remainder = rem(axis_size, batch_size)
    num_full_batches = div(axis_size, batch_size)

    range =
      if remainder != 0 and leftover == :repeat do
        0..num_full_batches
      else
        0..(num_full_batches - 1)
      end

    Stream.map(range, fn batch_idx ->
      if batch_idx == num_full_batches do
        # Last incomplete batch with :repeat - pad with repeated elements
        slice = Nx.slice_along_axis(tensor, batch_idx * batch_size, remainder, axis: 0)
        # Pad to full batch size by repeating
        padding_size = batch_size - remainder
        padding = Nx.slice_along_axis(tensor, 0, padding_size, axis: 0)
        Nx.concatenate([slice, padding], axis: 0)
      else
        # Full batch
        Nx.slice_along_axis(tensor, batch_idx * batch_size, batch_size, axis: 0)
      end
    end)
  end

  @impl true
  def to_pointer(_tensor, _limit) do
    raise "to_pointer/2 not supported for NxEigen backend"
  end

  @impl true
  def from_pointer(_out, _pointer, _opts, _fun, _fun_arg) do
    raise "from_pointer/5 not supported for NxEigen backend"
  end

  # Simple operations
  @impl true
  def bitcast(out, tensor) do
    state = NxEigen.NIF.bitcast(tensor.data.state, out.type)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def stack(out, tensors, axis) do
    tensors = Enum.map(tensors, &maybe_upcast(&1, out.type))
    states = Enum.map(tensors, & &1.data.state)
    state = NxEigen.NIF.stack(states, axis)
    %{out | data: %__MODULE__{state: state}}
  end

  # Advanced indexing
  @impl true
  def indexed_add(out, tensor, indices, updates, opts) do
    # Extract axes from opts keyword list
    axes = Keyword.get(opts, :axes, [])
    # Ensure all tensors are on NxEigen backend
    indices = ensure_backend(indices)
    # Ensure tensor and updates have the same type as output
    tensor = maybe_upcast(tensor, out.type)
    updates = maybe_upcast(updates, out.type)

    state =
      NxEigen.NIF.indexed_add(tensor.data.state, indices.data.state, updates.data.state, axes)

    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def indexed_put(out, tensor, indices, updates, opts) do
    # Extract axes from opts keyword list
    axes = Keyword.get(opts, :axes, [])
    # Ensure all tensors are on NxEigen backend
    indices = ensure_backend(indices)
    # Ensure tensor and updates have the same type as output
    tensor = maybe_upcast(tensor, out.type)
    updates = maybe_upcast(updates, out.type)

    state =
      NxEigen.NIF.indexed_put(tensor.data.state, indices.data.state, updates.data.state, axes)

    %{out | data: %__MODULE__{state: state}}
  end

  # Custom reducers are arbitrary Elixir functions, so both reductions run on
  # Nx.BinaryBackend and copy the result back.
  @impl true
  def reduce(out, tensor, acc, opts, fun) do
    on_binary_backend(out, tensor, acc, fun, fn tensor, acc, fun ->
      Nx.reduce(tensor, acc, [type: out.type] ++ opts, fun)
    end)
  end

  # Window operations
  @impl true
  def window_sum(out, tensor, window_dimensions, opts) do
    opts_list = convert_window_opts(opts)
    state = NxEigen.NIF.window_sum(tensor.data.state, window_dimensions, opts_list)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def window_product(out, tensor, window_dimensions, opts) do
    opts_list = convert_window_opts(opts)
    state = NxEigen.NIF.window_product(tensor.data.state, window_dimensions, opts_list)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def window_max(out, tensor, window_dimensions, opts) do
    opts_list = convert_window_opts(opts)
    state = NxEigen.NIF.window_max(tensor.data.state, window_dimensions, opts_list)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def window_min(out, tensor, window_dimensions, opts) do
    opts_list = convert_window_opts(opts)
    state = NxEigen.NIF.window_min(tensor.data.state, window_dimensions, opts_list)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def window_reduce(out, tensor, acc, window_dimensions, opts, fun) do
    on_binary_backend(out, tensor, acc, fun, fn tensor, acc, fun ->
      Nx.window_reduce(tensor, acc, window_dimensions, opts, fun)
    end)
  end

  @impl true
  def window_scatter_max(out, tensor, source, init_value, window_dimensions, opts) do
    opts_list = convert_window_opts(opts)

    state =
      NxEigen.NIF.window_scatter_max(
        tensor.data.state,
        source.data.state,
        Nx.to_number(init_value),
        window_dimensions,
        opts_list
      )

    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def window_scatter_min(out, tensor, source, init_value, window_dimensions, opts) do
    opts_list = convert_window_opts(opts)

    state =
      NxEigen.NIF.window_scatter_min(
        tensor.data.state,
        source.data.state,
        Nx.to_number(init_value),
        window_dimensions,
        opts_list
      )

    %{out | data: %__MODULE__{state: state}}
  end

  # FFT operations
  @impl true
  def fft(out, tensor, opts) do
    length = opts[:length]
    axis = opts[:axis] || -1
    # Upcast to complex type before passing to NIF
    tensor = Nx.as_type(tensor, Nx.Type.to_complex(tensor.type))
    state = NxEigen.NIF.fft(tensor.data.state, length, axis)
    %{out | data: %__MODULE__{state: state}}
  end

  @impl true
  def ifft(out, tensor, opts) do
    length = opts[:length]
    axis = opts[:axis] || -1
    # Upcast to complex type before passing to NIF
    tensor = Nx.as_type(tensor, Nx.Type.to_complex(tensor.type))
    state = NxEigen.NIF.ifft(tensor.data.state, length, axis)
    %{out | data: %__MODULE__{state: state}}
  end

  # Convolution
  @impl true
  def conv(out, tensor, kernel, opts) do
    # Ensure both tensors are on NxEigen backend
    # The NIF reads both operands with one type.
    tensor = maybe_upcast(tensor, out.type)
    kernel = maybe_upcast(kernel, out.type)
    state = NxEigen.NIF.conv(tensor.data.state, kernel.data.state, opts)
    %{out | data: %__MODULE__{state: state}}
  end

  # Helper functions
  defp on_binary_backend(out, tensor, acc, fun, reduction) do
    # A reducer that closes over an NxEigen tensor returns an NxEigen tensor.
    binary_fun = fn x, y ->
      case fun.(x, y) do
        %Nx.Tensor{} = result -> Nx.backend_copy(result, Nx.BinaryBackend)
        number -> number
      end
    end

    result =
      Nx.with_default_backend(Nx.BinaryBackend, fn ->
        reduction.(
          Nx.backend_copy(tensor, Nx.BinaryBackend),
          Nx.backend_copy(acc, Nx.BinaryBackend),
          binary_fun
        )
      end)

    from_binary(out, Nx.to_binary(result), [])
  end

  defp clamp_indices(start_indices, shape, lengths) do
    shape_list = Tuple.to_list(shape)

    Enum.zip_with([shape_list, start_indices, lengths], fn [dim_size, idx, len] ->
      idx = to_scalar_int(idx)
      min(max(idx, 0), dim_size - len)
    end)
  end

  defp to_scalar_int(n) when is_integer(n), do: n

  defp to_scalar_int(%Nx.Tensor{shape: {}} = t) do
    # Convert scalar tensor to integer
    t |> Nx.to_number() |> trunc()
  end

  # Helper to convert window options from keyword list to list of lists for NIF
  # C++ expects: [strides, padding_flat, window_dilations]
  # where padding_flat is [low1, high1, low2, high2, ...]
  defp convert_window_opts(opts) do
    strides = Keyword.get(opts, :strides, [])
    padding = Keyword.get(opts, :padding, [])
    window_dilations = Keyword.get(opts, :window_dilations, [])

    # Convert padding from list of tuples to flat list
    padding_flat = Enum.flat_map(padding, &Tuple.to_list/1)

    [strides, padding_flat, window_dilations]
  end
end
