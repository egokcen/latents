# PyTorch reproducibility

## Random-number ownership

Use explicit `torch.Generator` instances for PyTorch factories, initialization,
posterior sampling, and simulation so draws do not depend on test order or unrelated
global state. Use a NumPy `Generator` when a workflow genuinely performs NumPy random
draws.

`torch.manual_seed` and NumPy global seeding mutate independent global random-number
generators. Setting one does not set the other.

A public convenience interface may accept either an integer `seed` or a
caller-managed `generator`. Keep them mutually exclusive. Use a seed to repeat one
operation and a generator to advance a random stream across operations.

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

Decide which inputs to share and which to vary. For example, to isolate the
effect of noise level in group factor analysis (GFA), rescale the same
standardized noise draws while keeping loadings, offsets, and latent variables
fixed.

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

A recipe with no seed cannot promise replay of the same realization. A stored result
remains useful in that case. Version recipe and result schemas independently when their
compatibility requirements differ.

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

- Give each randomized test its own generator.
- Avoid fixtures that share advanced generator state unless sharing is under test.
- Seed both NumPy and PyTorch when a mixed-framework path uses both.
- Assert statistical properties with a justified sample size and tolerance rather
  than treating one frozen realization as a general oracle.
- Use fixed-seed end-to-end cases for scientific regression properties such as
  structural recovery, not as substitutes for distribution-level statistical tests.
- Restore any global dtype, deterministic-mode, or backend setting changed by a test.
- Test reproducible initialization separately from reproducible posterior or
  observation sampling.
- Test recipe replay separately from exact persisted-result round trips.
