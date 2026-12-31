"""
GFA dimensionality recovery
===========================

When does group factor analysis (GFA) recover the number of latent variables that
generated the data? We study the single-group case, where GFA is a form of Bayesian
factor analysis. Each simulation has 50 observed features and 10 generating latent
variables. We fit GFA with 20 candidate latent variables, giving the model room to
select a smaller set after fitting.

The study varies sample count and the generating signal-to-noise ratio (SNR).
We set the same target SNR for every observed feature.
Within each repetition, noise levels share the same generating loadings, latent
variables, and standardized noise draws. Smaller datasets use the first samples
of the largest dataset. We run 20 independent repetitions of each condition.
The curves show means across repetitions, with shading indicating one standard
error of the mean on either side.

After fitting, :func:`~latents.gfa.analysis.analyze_dimensionality` selects variables
that each account for at least 2% of the
:ref:`estimated shared variance <gfa-loading-energy>`. All 10 generating
variables meet this threshold in the simulated model. The group must also have an
estimated SNR of at least 0.001 for any variables to be selected.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from benchmarks.gfa.dimensionality.plotting import (
    plot_dimensionality_recovery,
    plot_loading_energy_fractions,
    plot_loading_subspace_recovery,
)

DATA_DIRECTORY = Path("../data/gfa/dimensionality")
DIMENSIONALITY_SUMMARY = pd.read_csv(DATA_DIRECTORY / "dimensionality-summary.csv")


# %%
# Dimensionality recovery depends on signal strength and sample count
# -------------------------------------------------------------------
#
# The dashed line marks the 10 generating dimensions. At SNR 0.1 (blue),
# every fitted SNR falls below the 0.001 selection threshold, so every fit
# selects zero dimensions. At SNR 0.3 (orange), more samples help reveal
# latent structure. With 10,000 samples, the fit selects 8.65 dimensions on
# average, and 8 of 20 fits select exactly 10.
#
# At higher SNRs, adding samples can take the fit from underestimating dimensionality
# to recovering the generating count and then to overestimating it.
# At SNR 1 (green), all 20 fits underestimate with 100 samples. At 300 samples,
# 19 of 20 select exactly 10 dimensions. At 10,000 samples, 12 of 20 select extra
# dimensions. At SNR 10 (purple), all 20 fits recover the count with 100 samples
# and all 20 select more than 10 dimensions with 3,000 samples.

plot_dimensionality_recovery(DIMENSIONALITY_SUMMARY)
plt.show()


# %%
# Recovering the generating subspace can come with extra dimensions
# -----------------------------------------------------------------
#
# The selected dimensions tell us how many loading columns the analysis retains.
# To see what those columns recover, we compare the space they span with the
# generating loading subspace. **Symmetric subspace error** is zero when the two
# spaces coincide. It increases when the fitted subspace misses generating directions
# or includes extra ones. At SNR 0.1 (first panel), the error is one because no
# dimensions are selected.
#
# The fitted loading columns are generally nonorthogonal and can describe overlapping
# patterns. Extra directions refer to independent directions in the fitted span
# beyond the generating subspace. They can arise from combinations of several fitted
# columns.
#
# At SNR 0.3 (second panel), the error falls as the fit recovers more of the
# generating subspace. In the three rightmost panels, the error first falls, then
# rises as more fits select extra dimensions. The lowest measured error occurs at
# 3,000 samples for SNR 1, 1,000 for SNR 3, and 300 for SNR 10.

plot_loading_subspace_recovery(DIMENSIONALITY_SUMMARY)
plt.show()


# %%
# Extra directions carry little loading energy at high SNR
# ---------------------------------------------------------
#
# Symmetric error compares the subspaces spanned by the generating loadings and
# the selected fitted loadings. An extra direction in the fitted subspace can
# increase the error even if it carries very little fitted loading energy.
#
# We define loading energy as the sum of squared entries in a loading matrix.
# For each matrix, we project its columns onto the other subspace. We then
# divide the energy in the difference between the original and projected
# matrices by the original matrix's energy. The result is the fraction of the
# original loading energy that lies outside the subspace we projected onto.
#
# **Blue shows what the fit misses.** It measures how much generating loading
# energy lies outside the selected fitted subspace. **Orange shows where the
# fit extends beyond the generating subspace.** It measures how much selected
# fitted loading energy lies outside that subspace. Extra fitted dimensions
# can contribute to the orange curve, as can misalignment between subspaces of
# the same dimension.
#
# At SNR 10 and 10,000 samples (rightmost panel), the mean symmetric error is
# about 0.53, while only about 0.18% of fitted loading energy lies outside the
# generating subspace. The extra directions account for very little of the fitted
# loading energy, and the fit captures nearly all of the generating loading energy.
#
# When a fit selects no dimensions, all generating energy lies outside the fitted
# subspace. The fitted-energy average uses only fits with positive selected loading
# energy. The orange curve has a gap wherever no fit contributes, as at SNR 0.1.

plot_loading_energy_fractions(DIMENSIONALITY_SUMMARY)
plt.show()


# %%
# With weak signals or few samples, automatic relevance determination (ARD) can
# shrink latent contributions enough that the selection rule misses some of the
# generating dimensions. With stronger signals and more samples, the same rule
# can overestimate dimensionality even for fits whose loading energy is
# concentrated in the generating subspace.
#
# If your scientific conclusion depends on the dimension count, a singular
# value decomposition (SVD) of the fitted loading matrix offers a complementary
# check. Squared singular values measure the loading energy along orthogonal
# directions in observation space. A sharp drop after the leading values can
# indicate that fewer directions account for most of the fitted loading energy
# than the selected count suggests.
#
# With multiple observation groups, even an accurate count leaves a second
# question open. Which groups does each latent variable involve? The
# :ref:`worked fitting example <sphx_glr_auto_examples_gfa_plot_2_fitting.py>`
# shows how to identify variables shared across groups and those specific to
# one group.
