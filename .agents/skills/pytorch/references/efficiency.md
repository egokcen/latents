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

Profile before changing mathematical or state-management contracts. Match data,
initialization, dtype, thread settings, stopping policy, and measured work when
comparing implementations.

- Time pure numerical kernels separately from solver orchestration and complete fits.
- Record central processing unit (CPU) thread counts and the numerical libraries used
  for linear algebra. Multithreading can help larger matrix operations while slowing
  small workloads through coordination overhead.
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

Compile the largest cohesive numerical region that remains pure and avoids excessive
graph breaks or recompilation. For iterative inference, compare component updates, a
complete parameter step, and the parameter-step-plus-objective calculation rather than
assuming that the smallest or largest region will perform best.

Callbacks, logging, scalar extraction, convergence checks, and data-dependent
model-selection decisions belong outside compiled regions. Test candidate library
regions with `fullgraph=True` to expose unsupported operations rather than silently
relying on graph breaks.

Monitor recompilation when tensor shapes, dtype, device, gradient tracking, or Python
values vary. A compiled result is useful only if representative workloads reuse it
enough to amortize tracing and compilation.

Measure eager and compiled steady-state execution separately from compilation cost.
Report the amortization regime. Compilation can change operation selection and
reduction order, so compare outputs and gradients at scientifically justified
tolerances.

## Function transforms and memory

Use `torch.func.vmap`, `jacrev`, `jacfwd`, vector-Jacobian products, or
Jacobian-vector products based on actual input and output dimensions. Avoid forming a
full Jacobian when a product or linear solve is sufficient.

Use activation checkpointing only for measured memory pressure. Prefer
`use_reentrant=False` and verify outputs and gradients against the uncheckpointed
path. Avoid retaining graphs or materializing posterior moments and covariance forms
without a consumer.
