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
- Do not choose CPU or accelerator execution from fixed matrix-size thresholds.

Benchmark representative group counts, dimensions, sample counts, dtypes, and devices.
Accelerator launch overhead and small decompositions can dominate nominal parallelism.

## Profiling and timing

Profile before changing mathematical or state-management contracts. Match data,
initialization, dtype, thread settings, stopping policy, and measured work when
comparing implementations.

- Time pure numerical kernels separately from solver orchestration and complete fits.
- Warm up libraries, devices, and compiled functions before steady-state timing.
- Use repeated measurements and report dispersion rather than one wall-clock sample.
- Synchronize accelerator work around host timers or use device events. Asynchronous
  launches otherwise make elapsed time misleading.
- Use `torch.profiler` to attribute operator time, device activity, allocation, and
  transfers. Treat profiler measurements as diagnostic because shape and stack
  recording can add overhead and retain tensor references.
- Distinguish Python object construction from tensor allocation and copying. Measure
  both before replacing clear immutable state transitions with mutation.
- Report peak memory with the device-appropriate measurement and reset counters between
  cases.

## Compilation

Compile the highest useful numerical region that avoids excessive graph breaks or
shape-driven recompilation. For iterative inference, a pure update step is usually a
better initial target than the full solver loop.

Callbacks, logging, scalar extraction, convergence checks, and data-dependent
model-selection decisions belong outside compiled regions. Test candidate library
regions with `fullgraph=True` to expose unsupported operations rather than silently
relying on graph breaks.

Monitor recompilation when shapes or Python values vary. A compiled result is useful
only if representative workloads reuse it enough to amortize tracing and compilation.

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
