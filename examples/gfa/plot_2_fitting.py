"""
Fitting Group Factor Analysis
=============================

Group Factor Analysis (GFA) estimates latent variables that explain variation
within and across groups of observations. This example fits GFA to simulated
data with known structure, evaluates recovery of that structure, and measures
cross-group prediction on held-out samples.
"""

# %%
# Imports
# -------

import matplotlib.pyplot as plt
import torch

from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.analysis import analyze_dimensionality
from latents.gfa.prediction import predict_leave_group_out, prediction_metrics
from latents.gfa.simulation import GFASimulationConfiguration, simulate
from latents.observation.gaussian import BayesianGaussianObservationPrior
from latents.plotting import hinton_diagram

# %%
# Simulate data with known structure
# ----------------------------------
#
# We use the same three-group design introduced in the
# :ref:`simulation example <sphx_glr_auto_examples_gfa_plot_1_simulation.py>`.
# Its seven latent variables cover every nonempty sharing pattern among three
# groups. We generate separate training and held-out test samples using the
# same fixed observation-model parameters. The fitted model starts with three
# additional candidate latent dimensions. The analysis can then distinguish
# supported structure from excess model capacity.

group_layout = GroupLayout(
    (10, 10, 10),
    names=("Group A", "Group B", "Group C"),
)
true_latent_dim = 7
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
# Fit the model
# -------------
#
# Here we specify only the observation-group layout and candidate latent
# dimensionality. ``GFAModel`` supplies a weakly informative prior with common
# hyperparameters across groups and latent variables. The model therefore
# receives no information about the generating loading mask. All 10 candidate
# latent dimensions remain present during fitting. Subsequent analysis
# identifies which ones meaningfully explain each observation group.

model = GFAModel(group_layout=group_layout, latent_dim=10)
fit_result = model.fit(training_observations, seed=0)

# %%
# Fitting returns a posterior over the training samples' latent variables and
# diagnostic information. The model retains the fitted posterior over its
# observation-model parameters. The diagnostic flags report whether the
# objective decreased beyond floating-point roundoff or a numerical lower bound
# was needed for an observation-noise variance.

print(f"Stop reason: {fit_result.status.stop_reason}")
print(f"Completed iterations: {fit_result.status.completed_iterations}")
print(f"ELBO decreased: {fit_result.status.elbo_decreased}")
print(
    "Private-variance floor applied:",
    fit_result.status.private_variance_floor_applied,
)

# %%
# Inspect convergence
# -------------------
#
# The evidence lower bound (ELBO) is the objective optimized during fitting.
# The history stores its value at initialization and after every completed
# iteration. The plot includes that initial value, giving a complete view of
# the optimization trajectory.

elbo = fit_result.history.elbo.detach().cpu()
iterations = torch.arange(elbo.numel())

_, axis = plt.subplots(figsize=(6, 3.5), layout="constrained")
axis.plot(iterations, elbo)
axis.set_title("Convergence of the fitting objective")
axis.set_xlabel("Completed iteration")
axis.set_ylabel("ELBO")
axis.spines[["top", "right"]].set_visible(False)
plt.show()

# %%
# The fitted model converged without decreasing the ELBO beyond numerical
# tolerance.

# %%
# Compare the loading matrices
# ----------------------------
#
# A factor model does not assign an intrinsic order or sign to its latent
# variables. Permuting a loading column, or reversing its sign together with
# the corresponding latent variable, leaves the modeled observations
# unchanged. Comparisons with the generating loading matrix must account for
# these equivalent representations.
#
# Seven fitted dimensions have a clear one-to-one correspondence with the seven
# dimensions used to generate the data. For this fixed-seed example, we manually
# align those loading columns by their correlations and signs. This changes only
# the visualization, not the fitted model.
#
# The other three columns arise because the fitted model deliberately included
# more candidate dimensions than the simulation. The fitting procedure retains
# all 10 columns, but Automatic Relevance Determination (ARD) shrinks dimensions
# that are unsupported by the data. We therefore expect the additional
# candidates to explain little shared variance in every group. They appear as
# columns 8 through 10 in the fitted matrix below.

generating_loading = simulation_result.observation_parameters.params.loading
fitted_loading = model.observation_posterior.loading.mean

# These fixed indices and signs align the fitted columns with columns 1 through
# 7 of the generating loading matrix for the simulation and fitting seeds above.
matched_fitted_indices = torch.tensor(
    [9, 6, 2, 5, 3, 7, 4],
    device=fitted_loading.device,
)
matched_signs = torch.tensor(
    [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0],
    dtype=fitted_loading.dtype,
    device=fitted_loading.device,
)
additional_fitted_indices = torch.tensor(
    [0, 1, 8],
    device=fitted_loading.device,
)
displayed_fitted_indices = torch.cat(
    (matched_fitted_indices, additional_fitted_indices)
)

aligned_fitted_loading = fitted_loading[:, matched_fitted_indices] * matched_signs
additional_fitted_loading = fitted_loading[:, additional_fitted_indices]
displayed_fitted_loading = torch.cat(
    (aligned_fitted_loading, additional_fitted_loading),
    dim=-1,
)

# Use one area scale so square sizes can be compared across panels.
maximum_loading = max(
    generating_loading.abs().max().item(),
    displayed_fitted_loading.abs().max().item(),
)

figure, axes = plt.subplots(
    1,
    2,
    figsize=(6, 5),
    width_ratios=(7, 10),
)
figure.subplots_adjust(left=0.22, right=0.98, bottom=0.14, top=0.91, wspace=0.3)

hinton_diagram(generating_loading, max_weight=maximum_loading, ax=axes[0])
hinton_diagram(displayed_fitted_loading, max_weight=maximum_loading, ax=axes[1])

axes[0].set_title("Generating")
axes[1].set_title("Posterior mean")
axes[0].set_xlabel("Latent variable")
axes[1].set_xlabel("Latent variable")
axes[0].set_xticks(range(true_latent_dim), range(1, true_latent_dim + 1))
axes[1].set_xticks(range(model.latent_dim), range(1, model.latent_dim + 1))
# Separate the aligned dimensions from the additional candidate dimensions.
axes[1].axvspan(true_latent_dim - 0.5, model.latent_dim - 0.5, color="0.95", zorder=0)
axes[1].axvline(true_latent_dim - 0.5, color="0.75", linewidth=0.8)

group_centers = [
    group_slice.start + (group_dim - 1) / 2
    for group_slice, group_dim in zip(
        group_layout.slices,
        group_layout.dims,
        strict=True,
    )
]
axes[0].set_yticks(group_centers, group_layout.names)
axes[0].set_ylabel("Observation group")
for loading_axis, loading_dim in zip(
    axes,
    (true_latent_dim, model.latent_dim),
    strict=True,
):
    # Explicit limits preserve the complete matrix extent even when every
    # loading in a row or column is visually negligible.
    loading_axis.set_xlim(-0.5, loading_dim - 0.5)
    loading_axis.set_ylim(group_layout.dim - 0.5, -0.5)
    for boundary in group_layout.boundaries:
        loading_axis.axhline(boundary - 0.5, color="0.75", linewidth=0.8)

plt.show()

# %%
# Analyze the recovered dimensionality
# ------------------------------------
#
# Visual agreement between loading matrices is useful when the generating
# parameters are available. For observed data, we instead need a principled
# rule for deciding which latent dimensions contribute meaningfully to each
# group.
# ``analyze_dimensionality`` measures each loading column's expected squared
# magnitude, then expresses that energy as a fraction of the shared variance
# within its group. By default, a latent dimension is relevant to a group when
# it explains at least 2% of the group's shared variance.
#
# A signal-to-noise ratio (SNR) threshold prevents a group with effectively no
# shared structure from appearing high-dimensional merely because several tiny
# loading columns contribute similar fractions of a negligible total. The
# default posterior predictive calculation includes uncertainty in the fitted
# loadings and observation-noise precisions.

dimensionality = analyze_dimensionality(model.observation_posterior)
displayed_significant_mask = dimensionality.significant_latent_mask[
    :, displayed_fitted_indices
]

for group_name, group_dimensionality, signal_to_noise_ratio in zip(
    group_layout.names,
    displayed_significant_mask.sum(dim=-1),
    dimensionality.signal_to_noise_ratio,
    strict=True,
):
    print(
        f"{group_name}: {group_dimensionality.item()} significant dimensions, "
        f"posterior predictive SNR = {signal_to_noise_ratio:.2f}"
    )

# %%
# The inferred mask can now be compared directly with the known generating
# structure. Black cells indicate that a latent dimension contributes to a
# group. The vertical divider separates the seven aligned dimensions from the
# three additional candidates.

figure, axes = plt.subplots(
    1,
    2,
    figsize=(7, 2.6),
    width_ratios=(true_latent_dim, model.latent_dim),
    layout="constrained",
)
for mask_axis, mask, title in zip(
    axes,
    (loading_mask, displayed_significant_mask),
    ("Generating structure", "Inferred structure"),
    strict=True,
):
    mask_axis.imshow(
        mask.detach().cpu(),
        cmap="Greys",
        vmin=0,
        vmax=1,
        interpolation="none",
        aspect="equal",
    )
    mask_axis.set_title(title)
    mask_axis.set_xlabel("Latent variable")
    mask_axis.set_yticks(range(group_layout.n_groups))

axes[0].set_xticks(range(true_latent_dim), range(1, true_latent_dim + 1))
axes[1].set_xticks(range(model.latent_dim), range(1, model.latent_dim + 1))
axes[0].set_yticklabels(group_layout.names)
axes[0].set_ylabel("Observation group")
axes[1].set_yticklabels([])
axes[1].axvline(true_latent_dim - 0.5, color="0.6", linewidth=0.8)

plt.show()

# %%
# The analysis recovers the generating pattern exactly. Each group contains
# four significant latent dimensions, including the dimension shared by all
# three groups. None of the additional candidates reaches the shared-variance
# threshold in any group. Their combined shared-variance fractions are shown
# below.

additional_shared_variance_fraction = dimensionality.shared_variance_fraction[
    :, additional_fitted_indices
].sum(dim=-1)
for group_name, fraction in zip(
    group_layout.names,
    additional_shared_variance_fraction,
    strict=True,
):
    print(f"{group_name} additional shared-variance fraction: {fraction:.2e}")

# %%
# Evaluate cross-group prediction
# -------------------------------
#
# A fitted GFA model can also quantify how well observations in some groups
# predict observations in another. Leave-group-out prediction takes each group
# in turn as the target. It infers the latent variables from all remaining
# groups, then maps the inferred posterior means into the target observation
# space.
# Dimensions specific to the target group cannot contribute because its
# observations were not used for latent inference. We evaluate these
# predictions on the test samples that were not used to fit the model.
#
# Here the prediction groups match the model's structural groups. A different
# contiguous grouping could instead be supplied through
# ``prediction_group_layout``. For example, individual recorded units could
# serve as prediction groups instead of complete populations.

leave_group_out_predictions = predict_leave_group_out(
    test_observations,
    model.observation_posterior,
    prediction_group_layout=group_layout,
)
predictive_performance = prediction_metrics(
    test_observations,
    leave_group_out_predictions,
)

print(f"Leave-group-out R²: {predictive_performance.r2:.3f}")
print(
    "Leave-group-out mean-squared error: "
    f"{predictive_performance.mean_squared_error:.3f}"
)

# %%
# The coefficient of determination, denoted R², compares prediction error with
# the variation in the observations. Values closer to one indicate better
# predictions. The companion
# ``leave_group_out_predictive_performance`` function combines prediction and
# scoring when the predictions themselves are not needed.
#
# Plotting the predictions reveals the behavior behind the aggregate metrics.
# Points close to the diagonal are accurately predicted from the other two
# groups. Observation noise and group-specific latent dimensions are not
# predictable from the source groups. The posterior predictive means therefore
# span a narrower range than the noisy observations.

observation_groups = group_layout.split(test_observations)
prediction_groups = group_layout.split(leave_group_out_predictions)

maximum_absolute_value = max(
    test_observations.abs().max().item(),
    leave_group_out_predictions.abs().max().item(),
)
plot_limit = 1.05 * maximum_absolute_value

_, axis = plt.subplots(figsize=(5, 5), layout="constrained")
# Draw the identity line first so the observations remain visually prominent.
axis.plot(
    [-plot_limit, plot_limit],
    [-plot_limit, plot_limit],
    color="0.5",
    linestyle="--",
    linewidth=1,
    zorder=0,
)
for group_name, group_observations, group_predictions in zip(
    group_layout.names,
    observation_groups,
    prediction_groups,
    strict=True,
):
    axis.scatter(
        group_observations.detach().cpu(),
        group_predictions.detach().cpu(),
        s=10,
        alpha=0.35,
        label=group_name,
    )

axis.set_xlim(-plot_limit, plot_limit)
axis.set_ylim(-plot_limit, plot_limit)
axis.set_aspect("equal", adjustable="box")
axis.set_title("Leave-group-out prediction")
axis.set_xlabel("Observed value")
axis.set_ylabel("Predicted value")
axis.legend(frameon=False)
axis.spines[["top", "right"]].set_visible(False)
plt.show()

# %%
# The positive held-out R² indicates that observations in the other groups
# carry information about each target group. The recovered cross-group
# structure therefore generalizes to new samples from the same generative
# process.
