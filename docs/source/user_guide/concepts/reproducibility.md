(reproducibility)=
(reproducible-workflows)=

# Reproducibility

Group factor analysis (GFA) workflows consume random numbers during simulation, model
initialization, and posterior sampling. Reproducible analyses control each source
explicitly and record enough context to interpret what is expected to repeat.

Latents uses PyTorch random-number generators. Its high-level interfaces accept
integer seeds for common workflows, while fitting and lower-level sampling interfaces
also accept a `torch.Generator` when the caller needs direct control over a random
stream.

## Use integer seeds for common workflows

An integer seed is the simplest way to repeat a simulation or fresh model
initialization. Latents uses the seed to construct a local generator on the relevant
tensor device. This does not change PyTorch's global generator.

Given a configured observation prior, simulation and fitting can use separate seeds:

```python
import torch

from latents.gfa import GFAModel
from latents.gfa.simulation import GFASimulationConfiguration, simulate

simulation_configuration = GFASimulationConfiguration(
    n_samples=200,
    seed=5,
)
simulation_result = simulate(simulation_configuration, prior)

model = GFAModel(
    prior.group_layout,
    latent_dim=6,
    dtype=simulation_result.observations.dtype,
    device=simulation_result.observations.device,
)
fit_result = model.fit(simulation_result.observations, seed=0)
```

Calling {func}`~latents.gfa.simulation.simulate` again with the same configuration
and prior repeats the complete simulation stream in the same environment. Calling
{meth}`~latents.gfa.GFAModel.fit` with the same observations, model prior, solver
configuration, and seed repeats the random initialization. Coordinate ascent
variational inference (CAVI) does not draw additional random values after
initialization.

The simulation and fitting seeds above are deliberately different. Separate seeds
keep the two experimental choices separately controlled and allow either one to
change without implicitly reusing the other's stream.

## Seeds, generators, and default randomness

The available controls have different state-management behavior:

| Control | Behavior | Typical use |
| --- | --- | --- |
| `seed=integer` | Constructs a fresh local generator for the call. Repeating the call restarts the same stream. | Reproducible simulation and fitting. |
| `generator=generator` | Uses and advances a caller-owned stream. | Coordinating several random operations or repeated fits. |
| Neither | Uses PyTorch's default generator for the tensor device. Results depend on its current state. | Exploratory runs where exact replay is unnecessary. |

The `seed` and `generator` arguments to {meth}`~latents.gfa.GFAModel.fit` are mutually
exclusive. High-level simulation stores a seed in
{class}`~latents.gfa.simulation.GFASimulationConfiguration` so that its complete
recipe can be serialized. Prior and posterior `sample()` methods accept a generator
for lower-level sampling workflows.

Setting `seed=None` does not create a new private source of entropy for every call. It
uses the current default generator. Earlier or unrelated random operations can
therefore change the result.

## Manage a random stream directly

A local `torch.Generator` is useful when several operations should consume one
explicit stream:

```python
fit_generator = torch.Generator(
    device=observations.device,
).manual_seed(0)

model = GFAModel(
    group_layout,
    latent_dim=6,
    dtype=observations.dtype,
    device=observations.device,
)
fit_result = model.fit(observations, generator=fit_generator)
```

The generator device must match the tensors sampled by the operation. Reusing the
same generator object continues from its updated state; it does not repeat the first
draw. Construct a new generator with the same seed to restart the stream.

Reusing a generator can be helpful when several operations should share one stream.
The stream advances after every draw. Adding or reordering a draw therefore changes
all draws that follow.

## Separate experimental sources of randomness

Use distinct, recorded seeds for conceptually separate sources of randomness. For a
typical GFA study, these might include:

- simulated parameters, latent variables, and observation noise;
- model initialization for each fit;
- posterior samples used in an uncertainty analysis.

```python
SIMULATION_SEED = 5
FIT_SEED = 0
POSTERIOR_SEED = 11

configuration = GFASimulationConfiguration(
    n_samples=200,
    seed=SIMULATION_SEED,
)
simulation_result = simulate(configuration, prior)

model.fit(simulation_result.observations, seed=FIT_SEED)

posterior_generator = torch.Generator(
    device=model.device,
).manual_seed(POSTERIOR_SEED)
parameter_samples = model.observation_posterior.sample(
    (100,),
    generator=posterior_generator,
)
```

For a parameter sweep or repeated fit, assign and record one initialization seed for
each run identifier. Do not assign seeds according to the order in which parallel
workers execute, because that order may change between runs. The {doc}`benchmark
design guide </development/benchmarks/design>` explains how Latents assigns
separate random streams to different parts of a study.

## Preserve a simulation recipe or result

Latents provides two complementary persistence strategies for simulated data:

- A **simulation recipe** stores the configuration, prior, and seed. Loading the
  recipe and calling `simulate()` replays the random stream in a compatible
  environment. A recipe requires a configured seed.
- A **simulation result** stores the realized parameter draws, latent variables, and
  observations. Loading it restores those tensors without replaying random-number
  generation.

Save a recipe when compact regeneration instructions are sufficient. Save the
complete result when the exact realized tensors must remain available across software
updates or computing environments. The {ref}`simulation example
<sphx_glr_auto_examples_gfa_plot_1_simulation.py>` demonstrates both approaches.

(reproducibility-limits)=
## Understand the limits of reproducibility

A fixed seed or generator repeats a random stream under a given implementation. It
does not guarantee bitwise-identical results across PyTorch releases, devices,
hardware, or every parallel execution order. Even the initial parameter values
can differ when you reuse a seed on another device or switch between single and
double precision. To isolate the effect of precision during fitting, the
{ref}`fitting precision study <sphx_glr_auto_benchmarks_gfa_plot_4_execution.py>`
generates one set of initial values for each comparison and converts it to both
precisions.

PyTorch can require deterministic implementations where they are available:

```python
torch.use_deterministic_algorithms(True)
```

This process-wide setting can reduce performance, and PyTorch raises an error when an
operation has no deterministic implementation. Enable it deliberately for workflows
such as debugging or strict regression testing rather than treating it as a default
Latents requirement.

For durable scientific provenance, record the seeds together with the Latents and
PyTorch versions, device type, tensor dtype, model and solver settings, and data
splits.

## Further reading

- [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html)
  describe framework-level sources of randomness and nondeterminism.
- {ref}`Reliable fitting example
  <sphx_glr_auto_examples_gfa_plot_4_production.py>` demonstrates model checkpoints
  and persistence during a longer fitting workflow.
- {doc}`Probabilistic quantities and uncertainty <probabilistic_quantities>` explains
  prior and posterior sampling.
