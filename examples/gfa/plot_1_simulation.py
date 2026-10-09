"""
Simulating structured multi-group data
======================================

Group Factor Analysis (GFA) models several groups of observations through a
shared set of latent variables. This example simulates a dataset with known
shared and group-specific structure, then examines how that structure and the
observation noise appear in the generated data.
"""

# %%
# Imports
# -------

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import torch

from latents.data import GroupLayout
from latents.gfa.simulation import (
    GFASimulationConfiguration,
    load_simulation_recipe,
    load_simulation_result,
    save_simulation_recipe,
    save_simulation_result,
    simulate,
)
from latents.observation.gaussian import (
    BayesianGaussianObservationPrior,
    adjust_signal_to_noise_ratio,
    conditional_mean,
    sample_observations,
)
from latents.plotting import hinton_diagram

# %%
# Design the simulation
# ---------------------
#
# A group can represent a neural population, a measurement modality, or any
# other related collection of observed features. Here, each of three groups
# contains 10 observed dimensions.
#
# The loading mask specifies which latent variables influence each group. The
# seven columns below cover every nonempty sharing pattern among three groups:
# one variable shared by all groups, three shared by pairs, and three specific
# to individual groups.

group_layout = GroupLayout(
    (10, 10, 10),
    names=("Group A", "Group B", "Group C"),
)
latent_dim = 7
loading_mask = torch.tensor(
    [
        [True, True, True, False, True, False, False],
        [True, True, False, True, False, True, False],
        [True, False, True, True, False, False, True],
    ],
)

# %%
# GFA uses Automatic Relevance Determination (ARD) to control loading-column
# scales within each group. Concentrated Gamma priors keep active ARD
# precisions near one while the loading mask imposes exact structural zeros.
# Noise precision is sampled before being adjusted to the requested
# signal-to-noise ratio (SNR).

ard_concentration = 100.0
prior = BayesianGaussianObservationPrior.structured(
    group_layout,
    ard_shape=torch.full(
        loading_mask.shape,
        ard_concentration,
        dtype=torch.float64,
    ),
    ard_rate=torch.full(
        loading_mask.shape,
        ard_concentration,
        dtype=torch.float64,
    ),
    offset_precision=torch.ones(group_layout.dim, dtype=torch.float64),
    noise_precision_shape=torch.ones(group_layout.dim, dtype=torch.float64),
    noise_precision_rate=torch.ones(group_layout.dim, dtype=torch.float64),
    loading_mask=loading_mask,
)

# %%
# Generate one dataset
# --------------------
#
# :func:`~latents.gfa.simulation.simulate` samples the observation parameters,
# latent variables, and observations through one high-level interface. A local
# seed makes this random stream reproducible without changing PyTorch's global
# random-number generator.

configuration = GFASimulationConfiguration(
    n_samples=100,
    signal_to_noise_ratio=1.0,
    seed=5,
)
result = simulate(configuration, prior)

print(f"Observations: {tuple(result.observations.shape)}")
print(f"Latent variables: {tuple(result.latent_variables.shape)}")
print(f"Loading matrix: {tuple(result.observation_parameters.params.loading.shape)}")

# %%
# The tensors use a feature-last convention. The observations therefore have
# shape ``(n_samples, observation_dim)``, while the latent variables have shape
# ``(n_samples, latent_dim)``. A ``sample_shape`` can add leading dimensions for
# independent simulated datasets; that advanced workflow is not needed here.
#
# The returned object retains every component of the generative model:
#
# .. math::
#
#    \mathbf{y}_n = \mathbf{C}\mathbf{x}_n + \mathbf{d}
#                    + \boldsymbol{\epsilon}_n,
#
# where :math:`\mathbf{C}` is the loading matrix, :math:`\mathbf{x}_n` is one
# latent-variable sample, :math:`\mathbf{d}` is the observation offset, and
# :math:`\boldsymbol{\epsilon}_n` is independent Gaussian observation noise.

parameters = result.observation_parameters
latent_variables = result.latent_variables
observations = result.observations

# %%
# Inspect the generating structure
# --------------------------------
#
# The structural mask records exact groupwise constraints, with black cells
# indicating permitted nonzero loadings. The sampled loading matrix gives one
# concrete realization of the active entries. To quantify the resulting
# signal, we also calculate the fraction of each group's shared variance
# contributed by each latent variable.

loading = parameters.params.loading
# Transpose so GroupLayout can split the observation dimension in the final
# position: (observation_dim, latent_dim) -> (latent_dim, observation_dim).
loading_by_group = group_layout.split(loading.mT)
shared_variance = torch.stack(
    tuple(group_loading.square().sum(dim=-1) for group_loading in loading_by_group)
)
shared_variance_fraction = shared_variance / shared_variance.sum(
    dim=-1,
    keepdim=True,
)

figure = plt.figure(figsize=(9, 6), layout="constrained")
grid = figure.add_gridspec(2, 2, width_ratios=(1.0, 1.4))
loading_axis = figure.add_subplot(grid[:, 0])
mask_axis = figure.add_subplot(grid[0, 1])
variance_axis = figure.add_subplot(grid[1, 1])

hinton_diagram(loading, ax=loading_axis)
loading_axis.set_title("Sampled loading matrix")
loading_axis.set_xlabel("Latent variable")
loading_axis.set_ylabel("Observation group")
loading_axis.set_xticks(range(latent_dim), range(1, latent_dim + 1))
group_centers = [
    group_slice.start + (group_dim - 1) / 2
    for group_slice, group_dim in zip(
        group_layout.slices,
        group_layout.dims,
        strict=True,
    )
]
loading_axis.set_yticks(group_centers, group_layout.names)
for boundary in group_layout.boundaries:
    loading_axis.axhline(boundary - 0.5, color="0.75", linewidth=0.8)

mask_axis.imshow(
    loading_mask,
    cmap="Greys",
    vmin=0,
    vmax=1,
    aspect="auto",
    interpolation="none",
)
mask_axis.set_title("Structural loading mask")
mask_axis.set_ylabel("Group")
mask_axis.set_xticks(range(latent_dim), range(1, latent_dim + 1))
mask_axis.set_yticks(range(group_layout.n_groups), group_layout.names)

variance_image = variance_axis.imshow(
    shared_variance_fraction,
    cmap="viridis",
    aspect="auto",
    interpolation="none",
)
variance_axis.set_title("Shared-variance fraction")
variance_axis.set_xlabel("Latent variable")
variance_axis.set_ylabel("Group")
variance_axis.set_xticks(range(latent_dim), range(1, latent_dim + 1))
variance_axis.set_yticks(range(group_layout.n_groups), group_layout.names)
figure.colorbar(
    variance_image,
    ax=variance_axis,
    label="Fraction within group",
    shrink=0.85,
)

plt.show()

# %%
# Control the observation noise
# -----------------------------
#
# A target SNR changes the observation-noise precision while preserving the
# sampled loading matrix, offsets, and latent variables. To isolate that effect,
# we reuse the same Gaussian noise realization at SNRs of 0.1 and 10. The first
# observed dimension is shown below. Each point is an independent static sample,
# so the visualization does not imply a temporal ordering.

conditional_signal = conditional_mean(latent_variables, parameters.params)[:, 0]
signal_to_noise_ratios = (0.1, 10.0)
noise_seed = 86
noisy_observations = []

for signal_to_noise_ratio in signal_to_noise_ratios:
    adjusted_parameters = adjust_signal_to_noise_ratio(
        parameters,
        signal_to_noise_ratio,
    )
    noise_generator = torch.Generator(
        device=observations.device,
    ).manual_seed(noise_seed)
    adjusted_observations = sample_observations(
        latent_variables,
        adjusted_parameters.params,
        generator=noise_generator,
    )
    noisy_observations.append(adjusted_observations[:, 0])

figure, axes = plt.subplots(
    1,
    2,
    figsize=(9, 4),
    sharex=True,
    sharey=True,
    layout="constrained",
)

all_values = torch.cat((conditional_signal, *noisy_observations))
value_min = all_values.min().item()
value_max = all_values.max().item()
value_margin = 0.05 * (value_max - value_min)
value_limits = (
    value_min - value_margin,
    value_max + value_margin,
)

for axis, signal_to_noise_ratio, noisy_observation in zip(
    axes,
    signal_to_noise_ratios,
    noisy_observations,
    strict=True,
):
    axis.plot(
        value_limits,
        value_limits,
        color="black",
        linestyle="--",
        linewidth=1.2,
        zorder=1,
    )
    axis.scatter(
        conditional_signal,
        noisy_observation,
        s=18,
        alpha=0.65,
        zorder=2,
    )
    axis.set_title(f"SNR = {signal_to_noise_ratio:g}")
    axis.set_xlabel("Conditional mean")
    axis.set_xlim(value_limits)
    axis.set_ylim(value_limits)
    axis.set_aspect("equal", adjustable="box")
    axis.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("Sampled observation")
figure.suptitle("Effect of signal-to-noise ratio")
plt.show()

# %%
# At high SNR, observations remain close to their conditional means. At low
# SNR, the same underlying signal is obscured by much larger observation noise.

# %%
# Preserve the simulation
# -----------------------
#
# Latents supports two complementary persistence strategies. A *recipe* stores
# the configuration, prior, and seed needed to replay the random draws. A
# complete *result* also stores the realized parameters, latent variables, and
# observations. The result is larger, but restoring it does not depend on
# replaying the random-number stream.

with TemporaryDirectory() as temporary_directory:
    directory = Path(temporary_directory)
    recipe_path = directory / "simulation_recipe.safetensors"
    result_path = directory / "simulation_result.safetensors"

    save_simulation_recipe(recipe_path, configuration, prior)
    loaded_configuration, loaded_prior = load_simulation_recipe(recipe_path)
    regenerated_result = simulate(loaded_configuration, loaded_prior)

    save_simulation_result(result_path, result)
    loaded_result = load_simulation_result(result_path)

    print(
        "Recipe replay matches observations:",
        torch.equal(regenerated_result.observations, result.observations),
    )
    print(
        "Loaded result matches observations:",
        torch.equal(loaded_result.observations, result.observations),
    )
    print(f"Recipe size: {recipe_path.stat().st_size / 1024:.1f} KiB")
    print(f"Complete result size: {result_path.stat().st_size / 1024:.1f} KiB")

# %%
# Recipe replay reproduces this simulation within the same software and
# hardware environment. Save the complete result when exact realized tensors
# must remain available across environments or software updates.
