---
name: pytorch
description: Apply Latents-specific PyTorch practices when implementing, benchmarking, or reviewing tensor APIs, module state, inference, autograd, numerical linear algebra, batching, dtype or device propagation, compilation, or random-number generation. Use for performance profiling and numerical precision comparisons. Do not use for generic Python or NumPy-only work.
---

# PyTorch

Keep standalone fitting straightforward and the underlying calculations reusable
in differentiable workflows. Preserve probabilistic meaning, numerical behavior,
and gradient connectivity on differentiable paths.

Use the [package architecture](../../../docs/source/development/architecture.md)
for shared design decisions and the [testing guide](../../../docs/source/development/testing.md)
for validation requirements. The references below cover PyTorch implementation
choices and checks.

Read only the references relevant to the task:

- Modules, parameters, buffers, gradient modes, and graph integrity:
  [autograd.md](references/autograd.md).
- Variational state, solvers, convergence diagnostics, and covariance algebra:
  [probabilistic-inference.md](references/probabilistic-inference.md).
- Batching, allocation, compilation, profiling, and performance benchmarks:
  [efficiency.md](references/efficiency.md).
- Seeds, generators, sampling, simulation, and comparisons across devices or precisions:
  [reproducibility.md](references/reproducibility.md).

Use public PyTorch APIs. Treat beta or prototype APIs as experiments. Check them
against the installed PyTorch version and isolate them behind narrow internal
interfaces before recommending adoption.

The public tensor convention is feature-last. Static fitting data have shape
`(n_samples, observation_dim)`, batched simulated observations have shape
`(*sample_shape, n_samples, observation_dim)`, and static latent variables replace the
final dimension with `latent_dim`. Use `observation_dim` and `latent_dim` in public
interfaces. Follow the [extension guide](../../../docs/source/development/extending.md)
when designing a new method or solver.

Numerical kernels preserve the dtype and device of their tensor inputs without silent
casting. Scientific factories may deliberately default to `torch.float64`. Never
change PyTorch's global default dtype from library import code.
