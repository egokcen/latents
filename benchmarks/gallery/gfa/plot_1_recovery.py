"""
GFA recovery and prediction
===========================

How much evidence does group factor analysis (GFA) need to recover known structure?
These benchmarks fit GFA to controlled simulations while varying the amount of data,
the model dimensions, the number of groups, and the signal-to-noise ratio (SNR). The
same fits also predict held-out observations in each group from the remaining groups.

Each sweep changes one factor while holding the others at these reference values:
1,000 training samples, 30 observed dimensions per group, 3 latent dimensions,
2 groups, and an SNR of 1. We adjust the noise variance of each observed feature
so that every feature has the target SNR. The group-count sweep holds the total
observed dimensionality fixed at 30.

To focus on parameter recovery, we fit GFA with the same number of latent variables
that generated the data. The
:ref:`dimensionality benchmark <sphx_glr_auto_benchmarks_gfa_plot_2_dimensionality.py>`
examines how many variables GFA selects when given more candidates.

Every point is the mean across 20 independent simulations and fits. Shaded regions
show the standard error of the mean. All three panels use error measures, so lower is
better:

- **Loading subspaces** use a symmetric error metric to compare the generating and
  fitted loading spaces. The error increases with both missing and extra directions.
- **Observation parameters** report relative errors for offsets, noise variances, and
  automatic relevance determination (ARD) variances.
- **Signals and prediction** report one minus the coefficient of determination,
  ``1 - R²``, as unexplained variance. Denoised-signal recovery evaluates the fitted
  latent representation of the training samples. We evaluate
  :ref:`leave-group-out prediction <gfa-leave-group-out>` on 1,000 independent
  held-out samples.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from benchmarks.gfa.recovery.plotting import plot_recovery_sweep

DATA_DIRECTORY = Path("../data/gfa/recovery")
RECOVERY_SUMMARY = pd.read_csv(DATA_DIRECTORY / "recovery-summary.csv")


# %%
# More samples improve parameter and subspace recovery
# ----------------------------------------------------
#
# This sweep increases :math:`N`, the number of training samples, while holding
# the model dimensions and SNR fixed. Loading-subspace error (left panel, blue),
# offset error (center, green), and noise-variance error (center, red) closely follow
# the gray :math:`N^{-1/2}` reference slopes. This is the usual rate for estimation
# errors governed by independent samples.
#
# ARD variance error changes much less (center, purple). ARD assigns one precision to
# each latent dimension in each group, and every observed dimension in that group
# contributes one loading to its estimate. Increasing :math:`N` does not add loading
# entries; the observation-dimension sweep below varies the quantity that does.
#
# The best possible case would recover the generating parameters exactly. Even in that
# case, observation noise limits conditional reconstruction of the latent signal and
# prediction of an unobserved group. The dashed colored lines in the right panel show
# these population error limits. The fitted model approaches both as :math:`N` grows.

plot_recovery_sweep(RECOVERY_SUMMARY, sweep="n_samples")
plt.show()


# %%
# More observed dimensions reveal latent structure
# -------------------------------------------------
#
# This sweep increases :math:`D_m`, the number of observed dimensions in each group,
# while retaining three latent dimensions. With only three or five features per
# group, loading-subspace recovery is difficult (left panel). Recovery improves
# sharply once each group provides more views of the latent structure.
#
# Additional dimensions also improve ARD recovery (center, purple): each group-level
# latent precision is then estimated from more entries in the corresponding loading
# column. Its trend is close to the gray :math:`D_m^{-1/2}` reference. Denoised-signal
# recovery benefits strongly from the extra observations available for latent
# inference (right, brown). Cross-group prediction improves more gradually (pink)
# because uncertainty remains in both the inferred latent variables and target group.

plot_recovery_sweep(RECOVERY_SUMMARY, sweep="observation_dim_per_group")
plt.show()


# %%
# Higher latent dimensionality makes recovery harder
# --------------------------------------------------
#
# This sweep increases :math:`K`, the number of latent dimensions, while holding the
# sample count and observed dimensionality fixed. The model must estimate a larger
# loading space and more latent-group relationships from the same amount of data, so
# subspace, parameter, and signal-recovery errors increase across the three panels.
#
# The subspace curve (left) and noise-variance curve (center, red) bend upward near 10
# latent dimensions. At that point, each group has roughly three observed dimensions
# per latent dimension. This mirrors the transition in the observation-dimension sweep
# near the same ratio. A plausible explanation is that each latent direction has less
# loading information, while the fixed SNR per feature is divided among more latent
# contributions. Prediction error also increases (right, pink), although less steeply
# than denoised-signal error (brown).

plot_recovery_sweep(RECOVERY_SUMMARY, sweep="generating_latent_dim")
plt.show()


# %%
# More groups primarily challenge ARD recovery
# --------------------------------------------
#
# This sweep divides 30 observed features evenly among an increasing number of
# groups :math:`M`. Subspace, offset, and noise-variance errors remain nearly
# constant (left and center panels). ARD variance error increases (center, purple)
# because each group has fewer loading entries from which to estimate the
# precision of each latent variable. The trend is close to the gray
# :math:`M^{1/2}` reference.
#
# Denoising error stays nearly flat (right, brown). All 30 features are available
# to infer the latent variables regardless of how we group them. Cross-group
# prediction error decreases modestly (right, pink). As groups get smaller,
# withholding one group leaves more features available for inference. The pink
# curve starts at two groups because prediction requires at least one other group.

plot_recovery_sweep(RECOVERY_SUMMARY, sweep="n_groups")
plt.show()


# %%
# Higher SNR improves subspace and signal recovery
# ------------------------------------------------
#
# This sweep retains the same generating loadings, offsets, latent variables, and
# standardized noise draws across SNR conditions within each repetition; only the
# observation-noise scale changes. Above an SNR of 0.3, loading-subspace error follows
# the gray :math:`\mathrm{SNR}^{-1/2}` reference closely (left panel). Offset and
# denoised-signal recovery also improve (center, green; right, brown). Relative
# noise-variance error remains approximately constant over most of the range (center,
# red), so these results do not show a strong dependence of its relative error on SNR.
#
# Cross-group prediction improves more slowly than denoised-signal recovery (right,
# pink). The denoised target excludes observation noise and uses all observed groups.
# In contrast, prediction withholds the target group, whose observation noise cannot
# be inferred from the source groups.

plot_recovery_sweep(RECOVERY_SUMMARY, sweep="signal_to_noise_ratio")
plt.show()
