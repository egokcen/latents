"""
Reliable fitting workflows
==========================

Long-running group factor analysis (GFA) fits benefit from visible progress,
recoverable solver state, and portable fitted models. This example builds one
workflow from callbacks, checkpoints, continuation, and model persistence.
"""

# %%
# Imports
# -------

import logging
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.analysis import analyze_dimensionality
from latents.gfa.callbacks import (
    CheckpointCallback,
    LoggingCallback,
)
from latents.gfa.fitting.checkpoint import GFACAVICheckpoint
from latents.gfa.fitting.solvers import CAVI
from latents.gfa.simulation import GFASimulationConfiguration, simulate
from latents.observation.gaussian import BayesianGaussianObservationPrior

# %%
# Prepare a compact fitting problem
# ---------------------------------
#
# The simulation is intentionally small so that the example runs quickly. See
# :ref:`the simulation example <sphx_glr_auto_examples_gfa_plot_1_simulation.py>`
# for a detailed generative-model walkthrough. We reserve the final 20 samples
# for the model-persistence check later in this workflow.

group_layout = GroupLayout(
    (6, 6),
    names=("Group A", "Group B"),
)
simulation_prior = BayesianGaussianObservationPrior.homogeneous(
    group_layout,
    latent_dim=3,
    ard_shape=100.0,
    ard_rate=100.0,
    offset_precision=1.0,
    noise_precision_shape=1.0,
    noise_precision_rate=1.0,
    dtype=torch.float64,
)
simulation_result = simulate(
    GFASimulationConfiguration(
        n_samples=120,
        signal_to_noise_ratio=1.0,
        seed=5,
    ),
    simulation_prior,
)
training_observations, held_out_observations = simulation_result.observations.split(
    (100, 20),
    dim=0,
)

# Start with more latent dimensions than were used to generate the data. The
# model's default homogeneous prior is sufficient for this workflow.
model = GFAModel(
    group_layout,
    latent_dim=5,
    dtype=training_observations.dtype,
    device=training_observations.device,
)

# %%
# Monitor fitting with callbacks
# ------------------------------
#
# Callbacks observe complete solver iterations without changing the numerical
# update rules. :class:`~latents.gfa.callbacks.LoggingCallback` emits structured
# events through Python's standard logging system. Latents does not install a
# logging handler or choose where those messages go.
#
# The configuration below sends informational events to standard output so
# that they appear in the rendered example. ``force=True`` keeps this Gallery
# script independent of logging handlers left by another example.

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    stream=sys.stdout,
    force=True,
)

# %%
# :class:`~latents.gfa.callbacks.ProgressCallback` instead displays a ``tqdm``
# progress bar with the evidence lower bound (ELBO), its latest change, and the
# effective convergence tolerance. It is useful in a terminal or notebook, but
# we do not run it here because an updating display expands into many lines in
# static documentation.
#
# ``tqdm`` provides a context manager that keeps standard logging messages from
# overwriting an active progress bar. Placing the progress callback first opens
# and closes the display around the other callback messages:
#
# .. code-block:: python
#
#    from latents.gfa.callbacks import LoggingCallback, ProgressCallback
#    from tqdm.auto import tqdm
#    from tqdm.contrib.logging import logging_redirect_tqdm
#
#    interactive_callbacks = (
#        ProgressCallback(description="Fitting GFA"),
#        LoggingCallback(),
#    )
#    with logging_redirect_tqdm(tqdm_class=tqdm):
#        fit_result = model.fit(
#            training_observations,
#            callbacks=interactive_callbacks,
#        )

# %%
# Save a recoverable fitting checkpoint
# -------------------------------------
#
# A model stores fitted observation parameters, whereas a checkpoint also
# stores the complete solver state needed for seamless continuation. Here we
# deliberately stop after 50 iterations. The checkpoint callback saves the
# initialized state, periodic states, and the final iteration-limited state.
#
# This example uses a temporary directory to avoid leaving files behind. A
# research workflow would use a durable experiment directory instead.

temporary_directory = TemporaryDirectory()
artifact_directory = Path(temporary_directory.name)
checkpoint_directory = artifact_directory / "checkpoints"

checkpoint_callback = CheckpointCallback(
    checkpoint_directory,
    every_n_iterations=20,
    max_periodic_checkpoints=2,
    prefix="example",
)
initial_solver = CAVI(
    max_iterations=50,
)
initial_result = model.fit(
    training_observations,
    solver=initial_solver,
    seed=0,
    callbacks=(LoggingCallback(), checkpoint_callback),
)

print(f"Stop reason: {initial_result.status.stop_reason}")
print(f"Completed iterations: {initial_result.status.completed_iterations}")
print("Saved checkpoints:")
for checkpoint_path in sorted(checkpoint_directory.iterdir()):
    print(f"  {checkpoint_path.name}")

# %%
# The periodic retention limit applies only to periodic checkpoints. Start
# and final checkpoints remain available because they document solver lifecycle
# events. The filenames record each event and the number of completed iterations,
# making the continuation point explicit before any file is loaded.
#
# By default, the callback also saves the latest completed iteration when a
# ``KeyboardInterrupt`` occurs, such as after pressing Ctrl+C. The interrupt
# then continues to the caller, and the partially fitted posterior is not stored
# on the model. The interrupted checkpoint provides the state needed to resume.

# %%
# Continue the saved fitting trajectory
# -------------------------------------
#
# A checkpoint contains the observation prior and complete solver state.
# Keep the training observations separately and supply them again in the
# original sample and feature order when resuming the fit.
#
# We construct a fresh model from the saved prior and resume from the saved
# solver state. We raise ``max_iterations`` to 10,000, keeping the other
# solver settings unchanged. The limit includes the first 50 iterations.

final_checkpoint_path = (
    checkpoint_directory / "example_checkpoint_final_iteration_00000050.safetensors"
)
checkpoint = GFACAVICheckpoint.load(final_checkpoint_path)
resumed_model = GFAModel.from_prior(checkpoint.observation_prior)

resumed_result = resumed_model.fit(
    training_observations,
    solver=CAVI(max_iterations=10_000),
    resume=checkpoint.solver_state,
    callbacks=(LoggingCallback(),),
)

# Seamless continuation retains the saved objective values exactly before
# appending later iterations.
checkpoint_history = checkpoint.solver_state.history.elbo
history_prefix_preserved = torch.equal(
    resumed_result.history.elbo[: checkpoint_history.numel()],
    checkpoint_history,
)

print(f"Final stop reason: {resumed_result.status.stop_reason}")
print(f"Total completed iterations: {resumed_result.status.completed_iterations}")
print(f"Checkpoint history preserved: {history_prefix_preserved}")

# %%
# Continuation resumes from iteration 50 and reaches the same subsequent
# trajectory that an uninterrupted run would follow. The fresh model now stores
# the fitted observation posterior from the converged solver state.

# %%
# Compact the fitted model
# ------------------------
#
# We deliberately fitted more latent variables than were used to generate the
# observations. Dimensionality analysis identifies the variables that explain
# meaningful shared variance in at least one group. See
# :ref:`the fitting example <sphx_glr_auto_examples_gfa_plot_2_fitting.py>` for
# a detailed interpretation of this analysis.
#
# Compaction returns an independent fitted model containing only those latent
# variables. A latent variable is removed only when it is insignificant in
# every group. Otherwise, its existing loading structure is preserved. The
# original fitted model remains unchanged.

dimensionality = analyze_dimensionality(resumed_model.observation_posterior)
deployment_model = resumed_model.compact(dimensionality=dimensionality)

print(f"Fitted latent dimensions: {resumed_model.latent_dim}")
print(f"Retained latent dimensions: {deployment_model.latent_dim}")

# %%
# Compaction does not repeat fitting. It reduces the fixed prior and posterior
# tensors according to the analysis result, producing a smaller model for
# storage and subsequent inference.

# %%
# Save a fitted model for later inference
# ---------------------------------------
#
# Checkpoints serve fitting continuation. A model file instead stores the fixed
# prior and fitted observation posterior needed for later analysis or inference.
# Training latent posteriors, convergence history, and other solver state remain
# outside the persistent model.
#
# :meth:`~latents.gfa.GFAModel.save` uses SafeTensors, a tensor-focused format
# that does not deserialize arbitrary Python objects. Loading onto an explicit
# device makes the intended execution environment clear.

model_path = artifact_directory / "gfa_model.safetensors"
deployment_model.save(model_path)
loaded_model = GFAModel.load(
    model_path,
    device=training_observations.device,
)

# Infer the full latent posterior for observations that were not used during
# fitting. Repeating the calculation through the loaded model verifies that the
# saved parameters reproduce both posterior means and covariance factors.
original_posterior = deployment_model.posterior(held_out_observations)
loaded_posterior = loaded_model.posterior(held_out_observations)
posterior_round_trip_exact = torch.equal(
    loaded_posterior.mean,
    original_posterior.mean,
) and torch.equal(
    loaded_posterior.covariance_cholesky,
    original_posterior.covariance_cholesky,
)
forward_matches_posterior_mean = torch.equal(
    loaded_model(held_out_observations),
    loaded_posterior.mean,
)

print(f"Saved model: {model_path.name}")
print(f"Loaded model is fitted: {loaded_model.is_fitted}")
print(f"Held-out posterior mean: {tuple(loaded_posterior.mean.shape)}")
print(f"Posterior round trip exact: {posterior_round_trip_exact}")
print(f"Forward call returns posterior mean: {forward_matches_posterior_mean}")
temporary_directory.cleanup()

# %%
# Calling a fitted model returns latent posterior means for convenient
# composition with downstream PyTorch code. The explicit ``posterior`` method
# remains available when the corresponding uncertainty is also needed.
#
# Each part of this workflow has a separate role. Progress bars and logging make
# fitting visible. Checkpoints preserve solver progress for continuation.
# Compaction removes latent variables that are no longer needed. A saved model
# provides the prior and fitted posterior required for later analysis and
# inference.
