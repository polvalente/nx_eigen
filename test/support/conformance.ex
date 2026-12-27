defmodule NxEigen.Conformance do
  @moduledoc false

  # Each tolerance and exclusion carries a comment with its reason.
  @tolerances []
  @exclusions []

  def configure do
    Nx.Testing.conformance(@tolerances, backend: NxEigen.Backend)
    Nx.Testing.conformance_exclude(@exclusions)
  end
end
