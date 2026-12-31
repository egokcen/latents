# PyTorch reproducibility

## Random-number ownership

Use a seed to repeat one operation and a caller-managed `torch.Generator` to
advance a stream across operations. When an interface accepts both, keep them
mutually exclusive. For example, `GFAModel.fit()` accepts either option for
fresh initialization. A warm start or continuation uses neither.

Document which generator supplies unseeded draws. For example, group factor
analysis (GFA) simulation uses PyTorch's default generator when `seed=None`.
Pass a caller-supplied generator through every draw without reseeding global
state.

Generator support is not uniform across `torch.distributions`. At the current minimum
supported PyTorch 2.14 release, `Gamma.rsample()` accepts a generator, while
`Normal.rsample()` and `MultivariateNormal.rsample()` do not. Check the supported
version's public signature before relying on generator control. Do not fall back
silently to global state. For Gaussian draws, explicit generator-aware base noise such
as `torch.randn(..., generator=generator)` also provides a direct reparameterization.

Create a generator on the tensor device used for the draw. A composed simulation may
advance one generator through parameter, latent-variable, and observation draws. That
gives one reproducible stream, but changing draw order changes every later value.

## Experiment streams

NumPy's `SeedSequence.spawn()` can derive independent child streams for local
generators, even when PyTorch performs every draw. Assign the children to tasks
in a stable order before dispatching work.

For benchmark tasks that must be reproducible in isolation, reuse
[`benchmarks._common.random`](../../../../benchmarks/_common/random.py).
It builds a `SeedSequence` with an explicit `spawn_key` from stable identifiers
and a `RandomStreamRole`. Preserve the identifier order and existing role values
so a resumed or parallel run can reconstruct each stream independently of worker
order. A single local generator is sufficient for most isolated tests.

## Paired comparisons

Decide which inputs to share and which to vary. For example, to vary only the
noise level in a simulated GFA dataset, rescale the same standardized noise
draws while keeping loadings, offsets, and latent variables fixed.

The same seed can produce different draws across devices or dtypes. To isolate
execution differences, generate observations and initial parameters once,
then transfer or cast those tensors for each case. When comparing predictions,
use the same held-out data and a common evaluation precision. See the
[GFA precision study](../../../../benchmarks/gfa/performance/precision.py).

## Sampling contracts

Follow the PyTorch `sample_shape` convention. It adds leading dimensions of
independent draws before a distribution's parameter batch dimensions and event
dimensions. It does not mean the number of observations within a simulated dataset.
When both concepts appear, use a separate name such as `n_samples` for observations
and document the complete returned shape.

In PyTorch distribution terminology:

- sample dimensions index requested independent draws;
- batch dimensions index independently parameterized distributions;
- event dimensions contain the coordinates treated jointly as one outcome.

Use Latents domain terms such as observation dimension and latent dimension in public
documentation, and explain their relationship to distribution event dimensions when
the distinction matters.

Use `sample()` for ordinary scientific draws that should not retain an autograd graph.
Use `rsample()` for a reparameterized draw that should remain differentiable with
respect to distribution parameters. For a custom distribution value object, a
`sample()` implementation may call its tested `rsample()` implementation under
`torch.no_grad()`.

## Simulation persistence

Distinguish a reproducibility recipe from a realized simulation result:

- A recipe stores configuration, prior inputs, and a seed. It can regenerate the
  configured random stream in a compatible environment.
- A result stores the realized parameter draws, latent variables, and observations.
  It restores those tensors without depending on random-number implementation details.

For GFA, `save_simulation_recipe()` requires a configured seed. Use
`save_simulation_result()` to preserve an unseeded realization. Follow the
[persistence conventions](../../../../docs/source/development/architecture.md#persistence-boundaries)
when changing either schema.

## Determinism

State reproducibility claims narrowly:

- Restoring a generator's state repeats its stream in a compatible environment.
  Reusing the generator without resetting it continues the stream.
- Deterministic-algorithm mode rejects or replaces nondeterministic operations.
- Exact agreement is not guaranteed across PyTorch versions, dtypes, devices, or
  all parallel execution orders. The same limitation applies to recipe replay.

Enable deterministic algorithms only when the workflow needs that guarantee, and
document performance or operation restrictions. Do not promise CPU and accelerator
bitwise equality.

## Tests

Follow the [testing guide](../../../../docs/source/development/testing.md#control-randomness-and-statistical-checks)
for statistical assertions. For reproducibility tests:

- Give each test a local seed or generator. If both NumPy and PyTorch draw
  random values, control each stream explicitly. Deriving a seed with NumPy's
  `SeedSequence` alone does not require a NumPy generator.
- Check that a seeded operation leaves the default generator unchanged. For
  a caller-managed generator, check that repeated calls advance its state
  and that restoring its initial state reproduces the sequence.
- Restore any global dtype, deterministic-mode, or backend setting changed by a test.
- Test reproducible initialization separately from reproducible posterior or
  observation sampling.
- Test recipe replay separately from exact persisted-result round trips.
