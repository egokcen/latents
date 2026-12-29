# PyTorch efficiency

Optimize measured bottlenecks after establishing a correct eager implementation.

## Batching and allocation

- Prefer feature-last, batched tensor algebra over loops across independent samples,
  trials, observation dimensions, or latent dimensions.
- Keep unavoidable sequential or group-dependent loops clear until profiling supports
  a more complex formulation.
- Avoid repeated `.cpu()`, `.numpy()`, scalar extraction, and device transfers in hot
  paths.
- Create tensors from an existing tensor when possible so dtype and device propagate.
- Prefer broadcast views such as `expand` over materialized repetition when downstream
  operations support them. Confirm with profiling whether an operator later copies or
  materializes the view.
- Compute only the posterior moments that a calculation consumes. For example, obtain
  expected squares from squared means and covariance diagonals rather than constructing
  a complete second-moment matrix when its off-diagonal entries are unused.
- Rewrite traces and quadratic forms to avoid unnecessary matrix products. For example,
  `tr(L L.T A)` can be evaluated as `sum(L * (A @ L))` without materializing `L L.T`.
- Inspect repeated calculations for avoidable intermediates with shape
  `(n_samples, observation_dim)`. Sufficient statistics or direct tensor contractions
  can often produce the same result with less allocation.
- Do not choose processor or accelerator execution from fixed matrix-size thresholds.

Benchmark representative group counts, dimensions, sample counts, dtypes, and devices.
Accelerator launch overhead and small decompositions can dominate nominal parallelism.

## Repeated iterative calculations

Use typed posterior objects at public boundaries so shapes and probabilistic meaning
remain explicit. When profiling shows that repeated reconstruction is material, an
iterative solver may carry a compact, compiler-compatible collection of parameter
tensors between iterations and reconstruct the typed state only for a return value,
checkpoint, or callback that requests it.

Keep one tensor implementation for eager, compiled, and differentiable execution when
their mathematics is identical. Do not add a mutation-heavy fast path solely to improve
a microbenchmark. Lightweight progress callbacks should consume iteration metadata
without forcing reconstruction of the complete variational state.

## Profiling and timing

Start with the existing
[benchmark studies](../../../../docs/source/development/benchmarks/running.md).
For group factor analysis (GFA), use `scaling` for numerical iterations,
`fit-timing` for complete fits, `execution-comparison` for devices, threads, and
compilation, and `precision` for fit time, prediction, and selected dimensionality.
Use focused profiling to explain a measured difference.

When comparing implementations, hold the data, initialization, dtype, thread
settings, stopping policy, and measured work fixed except for the factor under
study. See [paired comparisons](reproducibility.md#paired-comparisons) for
matching inputs across devices and precisions.

- Time pure numerical kernels separately from solver orchestration and complete fits.
- For complete fits, compare elapsed time, iteration counts, and stopping reasons.
  If a faster fit stopped earlier, check how precision affects
  [convergence](probabilistic-inference.md#convergence-at-the-working-precision).
- Record central processing unit (CPU) thread counts and the numerical libraries used
  for linear algebra. Multithreading can help larger matrix operations while slowing
  small workloads through coordination overhead.
- Record matrix multiplication precision separately from tensor dtype. For example,
  the [timing settings](../../../../benchmarks/gfa/performance/_runtime.py) request
  full single precision for `float32` matrix products on NVIDIA graphics
  processing units. Restore process-wide thread and precision settings on exit,
  including after failures.
- Warm up libraries, devices, and compiled functions before steady-state timing.
- Use repeated measurements and report dispersion rather than one wall-clock sample.
- Synchronize accelerator work around host timers or use device events. Asynchronous
  launches otherwise let a host timer measure dispatch rather than completed device
  work.
- For differentiable workflows, identify the gradient target and measure forward and
  backward execution separately. Include memory retained for gradient calculation.
- Use `torch.profiler` to attribute operator time, device activity, allocation, and
  transfers. Treat profiler measurements as diagnostic because shape and stack
  recording can add overhead and retain tensor references.
- Distinguish cumulative allocation reported across operations from peak memory held at
  one time. Use the device-appropriate peak-memory measurement and reset its counters
  between cases.
- Distinguish Python object construction from tensor allocation and copying. Measure
  both before replacing clear immutable state transitions with mutation.
- Compare measured scaling across problem dimensions with the algorithm's expected
  structure. Fixed overhead and mixed-order terms can dominate a finite sweep.

## Compilation

Choose what to compile by measuring representative workloads. For iterative
inference, compare individual updates, a complete parameter step, and the step
with its objective evaluation. In compiled mode, GFA optimizes the updates
and objective together.

Callbacks, logging, scalar extraction, convergence checks, and data-dependent
model-selection decisions belong outside compiled regions. Test candidate library
regions with `fullgraph=True` to expose unsupported operations rather than silently
relying on graph breaks.

Check for recompilation when shapes, strides, dtype, device, gradient tracking,
or Python values change. Test successive iterations using the previous outputs
as inputs. Cholesky factors can have the same shape as their initial values but
different memory layouts. Measure the cost of any copy needed to stabilize strides.

Time the first compiled call separately. If later iterations are faster than
eager execution, estimate how many iterations it takes to recover the startup
cost. Compare that count with observed iterations to convergence and check
whether the compiled calculation is reused. Compilation can change operation
selection and reduction order, so compare outputs and any required gradients
at scientifically justified tolerances.

## Function transforms and memory

Use `torch.func.vmap`, `jacrev`, `jacfwd`, vector-Jacobian products, or
Jacobian-vector products based on actual input and output dimensions. Avoid forming a
full Jacobian when a product or linear solve is sufficient.

Use activation checkpointing only for measured memory pressure. Prefer
`use_reentrant=False` and verify outputs and gradients against the uncheckpointed
path. Avoid retaining graphs or materializing posterior moments and covariance forms
without a consumer.
