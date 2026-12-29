(testing-and-validation)=

# Testing and scientific validation

Latents tests protect software behavior, numerical behavior, and scientific
interpretation. The test suite provides focused pass-or-fail checks for documented
requirements. The {doc}`benchmark suite <benchmarks/index>` complements those
checks by studying scientific recovery and computational performance across
broader experimental conditions.

## Run and select tests

Latents uses [pytest](https://docs.pytest.org/en/stable/). Run the smallest relevant
test while developing, then expand validation in proportion to the change:

```sh
# One module or one test class
uv run pytest tests/test_gfa/test_analysis.py
uv run pytest tests/test_gfa/test_analysis.py::TestAnalyzeDimensionality

# Fast tests, excluding convergence-oriented or expensive fits
uv run pytest -m "not fit"

# Complete suite with coverage
uv run pytest
```

Use the `@pytest.mark.fit` marker for tests that fit to convergence or otherwise perform
a materially expensive model fit. Apply the marker when fitting occurs inside a fixture
as well as when it occurs directly in a test. Small tests with a fixed, low iteration
limit remain in the fast suite even when they call `model.fit()`. See the
{doc}`development workflow <workflow>` for the complete set of validation commands.

### Inspect coverage

Each pytest run records line and branch coverage for both `src/latents/` and
`benchmarks/`. The terminal summary and the `coverage.xml` file sent to Codecov
cover only the Python package, so changes to the benchmark suite leave the
package coverage percentage comparable across runs.

To see which lines of benchmark code the tests missed, run the following command
from the repository root after `uv run pytest`:

```sh
uv run coverage report --include="benchmarks/*" -m
```

The command reads the coverage data from the most recent test run without
rerunning any tests. If you selected only a few tests, the report reflects
only those tests. Sphinx runs the Benchmark Gallery scripts during the
documentation build, so they are excluded from test coverage.

## Organize test code

The `tests/` directory mirrors `src/latents/` where practical. Place a test near the
package whose public or internal behavior it exercises. A higher-level integration test
can span several packages when the workflow itself is the behavior under test.

- Give each test a one-line docstring that states the protected behavior.
- Use `_make_*` helpers for small, deterministic objects that are cheap to construct.
- Use pytest fixtures for shared or expensive setup. Choose the narrowest practical
  scope, and do not leak mutable state between tests.
- Use `_compute_*` helpers for independent reference calculations. A reference helper
  must not call, or reproduce line for line, the implementation it checks.
- Group related tests in classes when the grouping makes a longer module easier to
  navigate. Test classes are organizational and should not share mutable state.

## Test observable behavior

Tests should focus on behavior that a caller or a neighboring component relies on. A
passing test should fail if that behavior regresses. Depending on the interface, useful
checks include:

- returned values and mathematical invariants;
- tensor shape, data type, and device;
- preservation or deliberate removal of autograd history;
- mutation and object-identity behavior;
- errors and warnings that distinguish supported from invalid use;
- callbacks, fitted-model lifecycle, and public imports;
- serialization round trips and exact checkpoint continuation.

Use `pytest.raises` and `pytest.warns` for public failure behavior. Match message text
when it distinguishes the failure mode or is itself documented behavior. Coverage is
evidence rather than a target by itself: use the report to find gaps, then assess each
gap by its likelihood and impact.

## Make numerical assertions meaningful

Use exact assertions for booleans, integers, masks, shapes, and values that are exact by
construction. Use `torch.testing.assert_close` for floating-point tensors.

Choose relative and absolute tolerances from the operation and the expected magnitude,
not solely from the data type. Near-zero expectations need a meaningful absolute
tolerance. Statistical checks and deliberately loose tolerances should include a short
comment explaining the observed or theoretical scale behind the threshold.

Check relevant invariants in addition to representative values. Examples include
finiteness, symmetry, positive definiteness, triangular structure, normalization,
structural masks, and convergence status. Test a convergence property only when the
algorithm documents it. In particular, do not require an objective to be strictly
monotonic when numerical error can produce negligible decreases.

Use `torch.float64` for finite-difference gradient checks and when a test needs a
high-precision algebraic reference. Parameterize over `torch.float32` and
`torch.float64` when support for both data types is required. Tests should
otherwise preserve the input data type rather than silently relying on the PyTorch
default.

## Verify differentiability

Differentiable numerical kernels need tests for both their forward result and their
gradient behavior. Use ordinary backward passes to verify that gradients reach the
intended inputs and remain absent where structural masks remove a dependency. Use
`torch.autograd.gradcheck` on small `torch.float64` inputs for sensitive kernels. The
finite-difference comparison used by `gradcheck` is not reliable at typical
single-precision tolerances.

Construct independent leaf tensors for gradient tests. When a tensor was produced by
earlier setup operations, `tensor.detach().requires_grad_()` creates a leaf with the
same value without backpropagating through the setup. Avoid detaching values inside the
production path unless detachment is part of its documented behavior.

## Control randomness and statistical checks

Random tests must be reproducible and independent of execution order. Pass a local
`torch.Generator` or seed through the public interface where supported. Do not depend on
PyTorch's global random-number generator or on draws performed by an earlier test.

Prefer deterministic identities and distributional invariants over exact sampled
values. When a statistical test is necessary:

- use a fixed seed;
- choose a sample size that keeps the test reliable without making it unnecessarily
  slow;
- derive the tolerance from expected sampling variation or from a validated numerical
  experiment; and
- record that rationale next to the assertion.

An exact-sample assertion is appropriate when reproducibility itself is required,
such as regenerating a simulation recipe from a stored seed.

## Test persistence and continuation

Use pytest's `tmp_path` fixture for model, checkpoint, and simulation artifacts. A
persistence change should usually test successful round trips, schema and metadata
validation, missing or unexpected tensors, and replacement of an existing artifact.
Failure-path tests should verify that an interrupted atomic write leaves the previous
artifact readable and removes any temporary file.

Checkpoint tests have an additional scientific requirement: loading and resuming from a
completed iteration must reproduce the same subsequent optimization trajectory as
continuing from the equivalent in-memory solver state.

## Validate scientific behavior

Scientific tests should target identifiable consequences of the model. Group factor
analysis (GFA), like other factor models, is not fully identifiable. Equivalent fits can
differ by latent ordering and sign, and dimensions with the same group-sparsity pattern
can differ by a rotation. Elementwise parameter equality is therefore often the wrong
criterion.

Depending on the scientific claim, prefer quantities such as:

- loading-column correspondence after explicit permutation and sign alignment;
- loading-subspace recovery when rotation should remain unconstrained;
- shared variance, dimensionality, and group-membership recovery;
- posterior moments and predictive performance; and
- convergence under a fixed simulation-and-fit configuration.

End-to-end recovery tests should use a documented fixed-seed case and tolerances with
margin for numerically equivalent fitting trajectories. Mark tests that fit to
convergence with `@pytest.mark.fit`. Focused tests should still verify the lower-level
mathematics independently so that one end-to-end example is not the sole correctness
oracle.

## Distinguish tests from benchmarks

The two evidence layers serve different purposes:

| Tests | Benchmarks |
| --- | --- |
| Fast or bounded pass-or-fail checks | Controlled experimental sweeps |
| Regression, edge-case, and failure-path coverage | Recovery as sample count, dimensionality, group structure, or signal-to-noise ratio changes |
| Numerical and differentiability checks | Runtime, memory, device, and compilation comparisons |
| Fixed cases suitable for continuous integration | Tables and figures for scientific interpretation |

The tests in `tests/test_benchmarks/` check the benchmark code itself. For
example, a small test can check that two fits at different numerical precisions
start from the same data. The benchmark then measures how changing precision
affects the results.

A benchmark can reveal scaling behavior or asymptotic recovery that would be too slow
or too qualitative for continuous integration. Its result is evidence over the studied
conditions, not a substitute for focused regression tests or a universal correctness
guarantee.
