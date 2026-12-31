(gfa-simulation-reproducibility)=

# Simulation and reproducibility

Simulating from group factor analysis (GFA) provides observations with known
generating structure. These datasets are useful for checking whether an analysis can
recover a chosen pattern of shared and group-specific variation, studying the effect
of noise or sample size, and building controlled benchmarks. They also make the model
assumptions concrete before GFA is applied to experimental data.

## Specify the generating distribution

A GFA simulation begins with a
{class}`~latents.observation.gaussian.BayesianGaussianObservationPrior`. In this
context, the prior describes the distribution that generates the synthetic parameters.
It need not match the prior later used to fit a model.

A homogeneous prior applies common hyperparameters across groups and latent variables.
A structured prior can instead use a loading mask to encode which latent variables
participate in which groups. A masked loading is exactly zero in every generated
dataset. That structural constraint is different from a fitted loading that is merely
small or scientifically insignificant. The {ref}`simulation example
<sphx_glr_auto_examples_gfa_plot_1_simulation.py>` constructs a structured prior
and shows how its mask shapes the sampled loading matrix.

## Generate one dataset

Once `simulation_prior` has been defined, a complete simulation requires only the
dataset size and any desired controls:

```python
from latents.gfa.simulation import GFASimulationConfiguration, simulate

simulation_configuration = GFASimulationConfiguration(
    n_samples=200,
    signal_to_noise_ratio=1.0,
    seed=5,
)
simulation = simulate(simulation_configuration, simulation_prior)

observations = simulation.observations
```

The result retains everything needed to inspect how the observations were generated:

- `prior` is the generating observation-model prior.
- `observation_parameters` contains the sampled loadings, offsets, automatic relevance
  determination (ARD) values, and noise precisions.
- `latent_variables` contains the sampled latent variables.
- `observations` contains the resulting synthetic data.
- `configuration` records the dataset design and random seed.

For a single dataset, `latent_variables` has shape `(n_samples, latent_dim)` and
`observations` has shape `(n_samples, observation_dim)`.

The optional `signal_to_noise_ratio` controls the noise level without changing the
sampled loadings, offsets, or latent variables. A scalar sets the same target
signal-to-noise ratio (SNR) in every group. A tensor with shape `(n_groups,)` sets a
different target for each group.

If the loading mask excludes all latent variables from a group, that group has no
signal variance. Reducing its noise cannot produce a positive SNR. To simulate
such a group, use `signal_to_noise_ratio=None` (the default). This preserves the
noise precisions drawn from the prior for all groups.

## Generate multiple datasets

The `sample_shape` argument adds leading dimensions that index independent simulated
datasets. It is separate from `n_samples`, which remains the number of rows within
each dataset:

```python
simulation_configuration = GFASimulationConfiguration(
    n_samples=200,
    sample_shape=(20,),
    signal_to_noise_ratio=1.0,
    seed=5,
)
simulation = simulate(simulation_configuration, simulation_prior)

print(simulation.observations.shape)
# (20, 200, observation_dim)
```

The high-level GFA fitting interface currently accepts one dataset at a time. For
example, `model.fit(simulation.observations[0])` fits the first dataset. Passing a
tensor with shape `(*sample_shape, n_groups)` as `signal_to_noise_ratio` assigns a
separate target SNR to every group in every simulated dataset.

When training and test observations should share the same generating parameters,
generate their combined sample count once and split the sample dimension:

```python
n_train, n_test = 150, 50
simulation_configuration = GFASimulationConfiguration(
    n_samples=n_train + n_test,
    signal_to_noise_ratio=1.0,
    seed=5,
)
simulation = simulate(simulation_configuration, simulation_prior)
training_observations, test_observations = simulation.observations.split(
    (n_train, n_test),
    dim=-2,
)
```

Separate calls that use different random streams draw new observation parameters,
latent variables, and observation noise. Reusing the same configuration with the same
explicit seed instead reproduces the same draws within a compatible environment.

## Save a recipe or a complete result

Latents supports two complementary forms of simulation persistence:

- A **recipe** stores the configuration and generating prior. Running the loaded
  recipe generates the dataset again. Recipes require an explicit seed.
- A **result** stores the realized parameters, latent variables, and observations in
  addition to the recipe information. Loading a result restores those tensors without
  generating them again.

```python
from latents.gfa.simulation import (
    load_simulation_recipe,
    load_simulation_result,
    save_simulation_recipe,
    save_simulation_result,
)

save_simulation_recipe(
    "simulation-recipe.safetensors",
    simulation.configuration,
    simulation.prior,
)
save_simulation_result("simulation-result.safetensors", simulation)

loaded_configuration, loaded_prior = load_simulation_recipe(
    "simulation-recipe.safetensors"
)
replayed_simulation = simulate(loaded_configuration, loaded_prior)
restored_simulation = load_simulation_result("simulation-result.safetensors")
```

With an explicit seed, simulation uses a local generator and leaves PyTorch's
global random stream unchanged. With `seed=None`, simulation advances the default
generator on the prior's device.

Replaying a recipe reproduces its sequence of random draws only within a
compatible software and hardware environment. Save the complete result when
you need to preserve the exact realized tensors. See the
{doc}`reproducibility guide <../../concepts/reproducibility>` for experiment-level seed
management and the limits of exact reproducibility.
