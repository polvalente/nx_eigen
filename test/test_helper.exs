# The disabled-FFT case only exists in a build with NX_EIGEN_FFT_LIB=none.
exclude = if System.get_env("NX_EIGEN_FFT_LIB") == "none", do: [], else: [fft_disabled: true]

# Precision: Nx's eigh refines its result in the input type, and Eigen's native
# f32 arithmetic ends 1 ulp from the values printed in this doctest. The same
# example is asserted with a tolerance in lin_alg_test.exs. The index in the name
# belongs to the pinned Nx ref.
exclude = exclude ++ [test: :"doctest Nx.LinAlg.eigh/2 (16)"]

# glibc's cbrt differs in the last printed digit. The conformance test
# "Nx.cbrt/1 named tensor" checks the same values at 1 ulp.
exclude =
  if :os.type() == {:unix, :linux},
    do: exclude ++ [test: :"doctest Nx.cbrt/1 (368)"],
    else: exclude

# NxEigen is the default backend inside conformance tests only: a global default
# would also capture the BinaryBackend references in NxEigen's own tests.
conformance_exclude = NxEigen.Conformance.configure()

ExUnit.start(exclude: exclude ++ conformance_exclude)
