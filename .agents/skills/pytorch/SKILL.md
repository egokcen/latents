---
name: pytorch
description: Apply Latents-specific PyTorch practices when work involves tensor APIs, module state, variational or gradient-based inference, autograd, numerical linear algebra, batching, dtype or device propagation, compilation, or random-number generation. Use for PyTorch migration, implementation, and review. Do not use for generic Python or NumPy-only work.
---

# PyTorch

Build Latents as a standalone scientific library whose simple fitting workflow also
supports differentiable composition. Preserve probabilistic meaning, numerical
behavior, and gradient connectivity rather than translating NumPy classes or
operations mechanically.

Read only the references relevant to the task:

- Modules, parameters, buffers, gradient modes, and graph integrity:
  [autograd.md](references/autograd.md).
- Variational state, solvers, covariance algebra, and probabilistic components:
  [probabilistic-inference.md](references/probabilistic-inference.md).
- Batching, allocation, compilation, and profiling:
  [efficiency.md](references/efficiency.md).
- Seeds, generators, sampling, simulation, and determinism:
  [reproducibility.md](references/reproducibility.md).

Use public PyTorch APIs. Treat beta or prototype APIs as experiments. Check them
against the installed PyTorch version and isolate them behind narrow internal
interfaces before recommending adoption.

The public tensor convention is feature-last. Static fitting data have shape
`(n_samples, observation_dim)`, batched simulated observations have shape
`(*sample_shape, n_samples, observation_dim)`, and static latent variables replace the
final dimension with `latent_dim`. Time-series tensors place time immediately before
the feature dimension. Use `observation_dim` and `latent_dim` in the public API rather
than the legacy `y_dim` and `x_dim` names.

Numerical kernels preserve the dtype and device of their tensor inputs without silent
casting. Scientific factories may deliberately default to `torch.float64`; never
change PyTorch's global default dtype from library import code.
