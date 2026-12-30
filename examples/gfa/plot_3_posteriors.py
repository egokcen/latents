"""
Posterior uncertainty and sampling
==================================

Fitting group factor analysis (GFA) uses variational inference, an
optimization-based approximation, to estimate posterior distributions over
observation-model parameters and data-specific latent variables. This example
compares samples from a model's prior and approximate posterior, then relates
latent posterior uncertainty to known latent-variable values.
"""

# %%
# Imports
# -------

import math

import matplotlib.pyplot as plt
import torch

from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.simulation import GFASimulationConfiguration, simulate
from latents.observation.gaussian import BayesianGaussianObservationPrior

# %%
# Simulate data with known structure
# ----------------------------------
#
# We reuse the three-group design from the preceding
# :ref:`fitting example <sphx_glr_auto_examples_gfa_plot_2_fitting.py>`. Its
# seven latent variables cover every nonempty sharing pattern among the three
# groups. Separate training and held-out test samples use the same fixed
# observation-model parameters.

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
    ]
)

ard_concentration = 100.0
simulation_prior = BayesianGaussianObservationPrior.structured(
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

n_training_samples = 100
n_test_samples = 100
simulation_configuration = GFASimulationConfiguration(
    n_samples=n_training_samples + n_test_samples,
    signal_to_noise_ratio=1.0,
    seed=5,
)
simulation_result = simulate(simulation_configuration, simulation_prior)
training_observations, test_observations = simulation_result.observations.split(
    (n_training_samples, n_test_samples),
    dim=0,
)

# %%
# Specify a prior for the fitted model
# ------------------------------------
#
# The simulation prior above controls how the synthetic dataset is generated.
# The prior below belongs to the model that we fit. It deliberately does not
# encode the generating loading mask.
#
# We construct the model from an explicit prior because the same object will
# provide the prior samples used throughout this example. The chosen Gamma
# shape and rate values center the loading and noise precisions near one while
# keeping their expected reciprocals finite. The resulting prior remains broad
# enough for the data to determine the fitted latent structure, but its samples
# avoid the extreme scales associated with near-zero hyperparameters.

model_prior = BayesianGaussianObservationPrior.homogeneous(
    group_layout,
    latent_dim,
    ard_shape=2.0,
    ard_rate=2.0,
    offset_precision=1.0,
    noise_precision_shape=2.0,
    noise_precision_rate=2.0,
    dtype=torch.float64,
)
model = GFAModel.from_prior(model_prior)

# %%
# Fit the model
# -------------
#
# This example starts with the known latent dimensionality so that the prior and
# posterior loading matrices have the same shape as the generating matrix.
# Example 2 instead begins with excess capacity to demonstrate dimensionality
# discovery.

fit_result = model.fit(training_observations, seed=0)

print(f"Stop reason: {fit_result.status.stop_reason}")
print(f"Completed iterations: {fit_result.status.completed_iterations}")
print(f"ELBO decreased: {fit_result.status.elbo_decreased}")

# %%
# The fixed-seed fit converges without decreasing the evidence lower bound
# (ELBO) beyond numerical tolerance. The model now stores the fitted
# observation-model posterior. The training samples' latent posterior is
# returned separately in ``fit_result`` because it belongs to that dataset,
# rather than to the model itself.

# %%
# Align the fitted latent dimensions
# ----------------------------------
#
# As in the fitting example, latent-variable order and sign are not identifiable
# from the observations. We align the fitted loading columns with the generating
# loading matrix before making elementwise comparisons. The fixed indices and
# signs below were determined from the correlations between loading columns for
# these simulation and fitting seeds. The transformation affects only the
# comparison, not the fitted model.

generating_loading = simulation_result.observation_parameters.params.loading
fitted_loading_mean = model.observation_posterior.loading.mean

matched_fitted_indices = torch.tensor(
    [6, 2, 3, 5, 4, 1, 0],
    device=model.device,
)
matched_signs = torch.tensor(
    [1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
    dtype=model.dtype,
    device=model.device,
)
aligned_loading_mean = (
    fitted_loading_mean.index_select(
        -1,
        matched_fitted_indices,
    )
    * matched_signs
)

# %%
# Sample observation-model parameters
# -----------------------------------
#
# The prior and posterior both draw complete observation-model parameters:
# loading matrices, automatic relevance determination (ARD) parameters,
# offsets, and noise precisions. The tuple passed to ``sample`` is PyTorch's
# sample shape. It adds a leading dimension of independent parameter draws and
# is distinct from the number of observations in a dataset.
#
# Separate local generators make each set of draws reproducible without
# modifying PyTorch's global random-number state. We use ``sample`` for ordinary
# scientific draws that do not need an automatic differentiation graph.

n_parameter_draws = 1_000
prior_generator = torch.Generator(device=model.device).manual_seed(42)
posterior_generator = torch.Generator(device=model.device).manual_seed(43)

prior_parameter_draws = model.prior.sample(
    (n_parameter_draws,),
    generator=prior_generator,
)
posterior_parameter_draws = model.observation_posterior.sample(
    (n_parameter_draws,),
    generator=posterior_generator,
)

print(f"Prior loading draws: {prior_parameter_draws.params.loading.shape}")
print(f"Posterior loading draws: {posterior_parameter_draws.params.loading.shape}")

# %%
# Posterior loading draws inherit the fitted model's arbitrary column order and
# signs. We apply the same transformation to both sets of draws so that all
# loading samples use one representation. The transformation is unnecessary
# for the homogeneous prior, which treats all latent dimensions equivalently,
# but makes the comparison explicit.

aligned_prior_loading_draws = (
    prior_parameter_draws.params.loading.index_select(
        -1,
        matched_fitted_indices,
    )
    * matched_signs
)
aligned_posterior_loading_draws = (
    posterior_parameter_draws.params.loading.index_select(
        -1,
        matched_fitted_indices,
    )
    * matched_signs
)

# %%
# Inspect uncertainty in one loading
# ----------------------------------
#
# We examine how strongly the fourth latent variable contributes to the final
# observed feature. The generating loading is well separated from zero, making
# posterior concentration easy to see.

observation_index = 29
latent_index = 3
prior_loading_values = aligned_prior_loading_draws[
    :, observation_index, latent_index
].cpu()
posterior_loading_values = aligned_posterior_loading_draws[
    :, observation_index, latent_index
].cpu()
generating_loading_value = generating_loading[observation_index, latent_index].item()
posterior_loading_mean = aligned_loading_mean[observation_index, latent_index].item()

# A common horizontal scale makes the contraction from prior to posterior
# directly visible. The fixed range contains every draw for these seeds.
histogram_bins = torch.linspace(-7.5, 7.5, 81)
figure, axes = plt.subplots(
    1,
    2,
    figsize=(8, 3.2),
    sharex=True,
    layout="constrained",
)

axes[0].hist(
    prior_loading_values,
    bins=histogram_bins,
    color="C0",
    alpha=0.7,
    density=True,
)
axes[1].hist(
    posterior_loading_values,
    bins=histogram_bins,
    color="C1",
    alpha=0.7,
    density=True,
)
for axis in axes:
    axis.axvline(
        generating_loading_value,
        color="black",
        linestyle="--",
        linewidth=1.5,
        label="Generating value",
    )
    axis.set_xlabel("Loading value")
    axis.spines[["top", "right"]].set_visible(False)

axes[0].set_title("Prior")
axes[1].set_title("Fitted posterior")
axes[0].set_ylabel("Density")
axes[1].axvline(
    posterior_loading_mean,
    color="C3",
    linewidth=1.5,
    label="Posterior mean",
    zorder=3,
)
axes[1].legend(frameon=False)
figure.suptitle("Uncertainty in one loading")
plt.show()

# %%
# Before fitting, the selected loading has a broad prior centered near zero.
# Its fitted posterior is much narrower and concentrates near the generating
# value. The sampled distribution conveys uncertainty that the posterior mean
# alone would not show.

# %%
# Assess recovery of the loading subspace
# ---------------------------------------
#
# How well do the sampled loading matrices capture the patterns of variation
# in the simulated data? We compare the subspace spanned by each matrix's
# columns with the subspace spanned by the generating loadings. Rotating the
# latent axes changes the individual columns but leaves their span unchanged.
#
# The symmetric subspace error gives equal weight to each independent
# direction in either subspace. It ranges from zero for identical subspaces
# to one for orthogonal subspaces.


def symmetric_subspace_error(
    reference: torch.Tensor,
    candidates: torch.Tensor,
) -> torch.Tensor:
    """Compare loading subspaces of equal dimension.

    Parameters
    ----------
    reference : Tensor of shape (observation_dim, latent_dim)
        Generating loading matrix with linearly independent columns.
    candidates : Tensor of shape (..., observation_dim, latent_dim)
        One or more loading matrices, each with linearly independent columns.

    Returns
    -------
    Tensor of shape (...,)
        Symmetric subspace error for each candidate.

    Notes
    -----
    We measure the Frobenius norm of the difference between the orthogonal
    projection matrices. Dividing by the square root of the sum of their
    ranks normalizes the error. Both ranks equal `latent_dim` here.
    """
    # The columns of Q form an orthonormal basis for each loading subspace.
    reference_basis = torch.linalg.qr(reference, mode="reduced").Q
    candidate_basis = torch.linalg.qr(candidates, mode="reduced").Q
    # Compare the same generating projection with every sampled projection
    # of shape (..., observation_dim, observation_dim).
    reference_projector = reference_basis @ reference_basis.mT
    candidate_projectors = candidate_basis @ candidate_basis.mT
    distance = torch.linalg.matrix_norm(reference_projector - candidate_projectors)
    return distance / math.sqrt(2 * reference.shape[-1])


prior_subspace_errors = symmetric_subspace_error(
    generating_loading,
    aligned_prior_loading_draws,
).cpu()
posterior_subspace_errors = symmetric_subspace_error(
    generating_loading,
    aligned_posterior_loading_draws,
).cpu()
posterior_mean_subspace_error = symmetric_subspace_error(
    generating_loading,
    aligned_loading_mean,
).item()

# %%
# We compute the error for each prior and posterior draw. For comparison,
# the vertical line shows the error of the posterior mean loading matrix.

subspace_error_bins = torch.linspace(0.0, 1.0, 51)
figure, axis = plt.subplots(figsize=(6, 3.2), layout="constrained")
axis.hist(
    prior_subspace_errors,
    bins=subspace_error_bins,
    color="C0",
    alpha=0.7,
    density=True,
    label="Prior draws",
)
axis.hist(
    posterior_subspace_errors,
    bins=subspace_error_bins,
    color="C1",
    alpha=0.7,
    density=True,
    label="Posterior draws",
)
axis.axvline(
    posterior_mean_subspace_error,
    color="C3",
    linewidth=1.5,
    label="Posterior mean",
    zorder=3,
)
axis.set(
    xlim=(0.0, 1.0),
    xlabel="Symmetric subspace error",
    ylabel="Density",
    title="Recovery of the loading subspace",
)
axis.legend(loc="upper center", bbox_to_anchor=(0.6, 1.0), frameon=False)
axis.spines[["top", "right"]].set_visible(False)
plt.show()

# %%
# The posterior draws recover the generating subspace much more closely
# than the prior draws. The spread of the orange histogram shows how much
# the recovery error varies across plausible loading matrices after fitting.
#
# The posterior mean loading matrix minimizes expected elementwise squared
# error under the approximate posterior. Individual draws also reflect
# uncertainty in the loadings, which can shift the subspace they span.
# Here, the error of the posterior mean loading matrix lies near the
# low-error edge of the posterior histogram.

# %%
# Infer held-out latent variables
# -------------------------------
#
# The fitted model can also infer the approximate latent posterior for new
# observations. Unlike ``model(test_observations)``, which returns only the
# posterior mean, ``model.posterior`` retains both the means and their shared
# covariance matrix. The posterior belongs to the held-out dataset and is not
# stored on the model.

test_latent_posterior = model.posterior(test_observations)
latent_generator = torch.Generator(device=model.device).manual_seed(44)
n_latent_draws = 1_000
test_latent_draws = test_latent_posterior.sample(
    (n_latent_draws,),
    generator=latent_generator,
)

# The inferred latent coordinates inherit the ordering and signs of the fitted
# loading columns. Applying the same transformation makes them comparable with
# the latent variables used to generate the held-out observations.
generating_test_latents = simulation_result.latent_variables[n_training_samples:]
aligned_test_latent_mean = (
    test_latent_posterior.mean.index_select(-1, matched_fitted_indices) * matched_signs
)
aligned_test_latent_draws = (
    test_latent_draws.index_select(-1, matched_fitted_indices) * matched_signs
)

print(f"Held-out latent draws: {aligned_test_latent_draws.shape}")

# %%
# Visualize latent recovery and uncertainty
# -----------------------------------------
#
# The left panel summarizes posterior-mean recovery across all held-out samples
# and latent dimensions. The right panel takes a closer look at one dimension.
# Each vertical interval spans the central 90% of draws from its approximate
# posterior. Held-out sample indices label independent observations here; they
# do not represent time.

generating_values = generating_test_latents.flatten().cpu()
posterior_mean_values = aligned_test_latent_mean.flatten().cpu()
value_min = min(generating_values.min().item(), posterior_mean_values.min().item())
value_max = max(generating_values.max().item(), posterior_mean_values.max().item())
value_padding = 0.05 * (value_max - value_min)
value_limits = (value_min - value_padding, value_max + value_padding)

displayed_latent_index = 0
n_displayed_samples = 20
displayed_sample_indices = torch.arange(n_displayed_samples)
displayed_generating_values = generating_test_latents[
    :n_displayed_samples,
    displayed_latent_index,
].cpu()
displayed_posterior_means = aligned_test_latent_mean[
    :n_displayed_samples,
    displayed_latent_index,
].cpu()
posterior_interval = torch.quantile(
    aligned_test_latent_draws[
        :,
        :n_displayed_samples,
        displayed_latent_index,
    ],
    torch.tensor([0.05, 0.95], dtype=model.dtype, device=model.device),
    dim=0,
).cpu()
posterior_error = torch.stack(
    (
        displayed_posterior_means - posterior_interval[0],
        posterior_interval[1] - displayed_posterior_means,
    )
)

figure, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
axes[0].scatter(
    generating_values,
    posterior_mean_values,
    s=14,
    alpha=0.45,
    color="C0",
)
axes[0].plot(
    value_limits,
    value_limits,
    color="black",
    linestyle="--",
    linewidth=1.0,
    zorder=0,
)
axes[0].set(
    xlim=value_limits,
    ylim=value_limits,
    xlabel="Generating latent value",
    ylabel="Posterior mean",
    title="Held-out latent recovery",
)
axes[0].set_aspect("equal", adjustable="box")

axes[1].errorbar(
    displayed_sample_indices,
    displayed_posterior_means,
    yerr=posterior_error,
    fmt="o",
    markersize=4,
    color="C1",
    capsize=2,
    linewidth=1.0,
    label="Posterior mean and interval",
)
axes[1].scatter(
    displayed_sample_indices,
    displayed_generating_values,
    marker="x",
    color="black",
    label="Generating value",
    zorder=3,
)
axes[1].set(
    xlabel="Held-out sample index",
    ylabel="Latent value",
    title="Uncertainty in one latent dimension",
)
axes[1].legend(
    bbox_to_anchor=(0.5, -0.2),
    frameon=False,
    loc="upper center",
    ncols=2,
)

for axis in axes:
    axis.spines[["top", "right"]].set_visible(False)

plt.show()

# %%
# The posterior means follow the generating latent values closely across the
# full held-out dataset. The intervals in the selected dimension show the
# uncertainty retained by the approximate posterior rather than reducing each
# sample to a single latent estimate. Here, every observed dimension is
# available for every held-out sample. The samples therefore share the same
# latent posterior covariance; only their posterior means depend on the
# observed values. The small differences among the sampled interval widths
# reflect finite-sample variation from the 1,000 posterior draws.

# %%
# Together, the three demonstrations here show what posterior access adds
# beyond point estimates. It quantifies uncertainty in an individual parameter,
# in the loading matrix's shared subspace, and in latent variables inferred for
# new observations.
