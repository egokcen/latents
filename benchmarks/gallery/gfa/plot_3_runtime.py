"""
GFA fitting runtime
===================

If you collect twice as many samples, how much longer will a group factor analysis
(GFA) fit take? Latents fits GFA using coordinate ascent variational inference
(CAVI). In each iteration, CAVI updates the approximate posterior distributions
for the latent variables and the observation-model parameters in turn. Each update
is computed in closed form from the observations and the current estimates of the
other distributions.

Total fitting time depends on the cost of one iteration and how many iterations
the solver needs to converge. We measure how iteration time changes with problem
size, then time complete calls to :meth:`GFAModel.fit() <latents.gfa.GFAModel.fit>`
on three representative workloads.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from benchmarks.gfa.performance.plotting import plot_iteration_scaling
from benchmarks.gfa.performance.tables import (
    format_environment_table,
    format_fit_timing_table,
)

DATA_DIRECTORY = Path("../data/gfa/runtime")
SCALING_DIRECTORY = DATA_DIRECTORY / "scaling"
FIT_TIMING_DIRECTORY = DATA_DIRECTORY / "fit-timing"
SCALING_SUMMARY = pd.read_csv(SCALING_DIRECTORY / "scaling-summary.csv")
FIT_TIMING_SUMMARY = pd.read_csv(FIT_TIMING_DIRECTORY / "fit-timing-summary.csv")


# %%
# How iteration time scales with problem dimensions
# -------------------------------------------------
#
# Start with 1,000 samples, 200 observed dimensions split evenly across four groups,
# and 20 fitted latent dimensions. Each panel varies one of these quantities and
# holds the others fixed. The hollow marker is the same baseline measurement in all
# four panels. The group-count sweep keeps the total number of observed dimensions
# fixed by dividing them among different numbers of groups.
#
# A single seeded simulation supplies the observations for all four sweeps. Smaller
# sample counts use the first samples from that dataset. Smaller feature counts use
# the first features within each group. The latent-dimension and group-count sweeps
# reuse the baseline observations.
#
# One numerical iteration updates the approximate posterior and evaluates the
# evidence lower bound (ELBO), the objective used to check convergence. Each point is
# the median time per iteration across five blocks of 100 consecutive iterations.
# Each workload starts with an untimed block to warm up the numerical libraries.
# The blue bands span the middle half of the block averages and are mostly narrower
# than the plotted lines. The dashed guides show linear, cubic, and constant trends
# for comparison.

plot_iteration_scaling(SCALING_SUMMARY)
plt.show()


# %%
#
# The scaling laws are asymptotic. They describe how the dominant calculations
# grow as one dimension becomes large while the others stay fixed. At the problem
# sizes shown here, several parts of the iteration can contribute to runtime.
#
# **Iteration time grows roughly linearly with data size.** The sample curve
# (top left) approaches the linear guide at larger sample counts. The observed
# dimensions curve (top right) follows a similar trend, with a steeper rise at
# the largest feature counts tested.
#
# **The effect of latent dimensionality becomes stronger at larger values.**
# Both the latent and loading posterior updates include matrix operations whose
# cost grows cubically with the number of fitted latent dimensions :math:`K`.
# The curve steepens toward the upper end (bottom left), where those operations
# are expected to account for more of each iteration's runtime.
#
# **Iteration time varies little with group count.** Dividing 200 observed
# dimensions among one to 20 groups gives iteration times of 5.8 to 6.9
# milliseconds (bottom right). The four-group baseline is the slowest point.
# We timed it first and the other group counts last, so measurement order
# may also contribute to the peak.


# %%
# Complete-fit time depends on iteration cost and count
# -----------------------------------------------------
#
# The scaling curves describe the cost of a single iteration. To measure elapsed
# time through convergence, we time complete fits with the default stopping
# criterion. The timer includes initialization, convergence checks, and construction
# of the fit result. We simulate the observations and construct a fresh model before
# starting each timer.
#
# For each workload, we run one short warm-up fit and three timed fits from the
# same initialization seed. The table reports the median fit time with the
# measured range in brackets. All timed fits reached convergence.

format_fit_timing_table(FIT_TIMING_SUMMARY)


# %%
#
# The Gallery-sized workload matches the dimensions of the
# :ref:`worked fitting example <sphx_glr_auto_examples_gfa_plot_2_fitting.py>`.
# The other two workloads share one simulated dataset. The baseline fit uses its
# first 1,000 samples, and the larger fit uses all 4,000. The sample sweep in the
# previous section (top-left panel) shows how adding samples makes each iteration
# more expensive. In the table, the 4,000-sample fit also takes more iterations to
# converge. These workloads illustrate how the two costs can combine. The exact
# iteration count depends on the stopping criterion and on how the dataset and
# fitted model dimensions interact.


# %%
# Benchmark environment
# ---------------------
#
# Both studies use double precision (``float64``), eager PyTorch execution, and one
# central processing unit (CPU) thread. The
# :ref:`execution benchmark <sphx_glr_auto_benchmarks_gfa_plot_4_execution.py>`
# explores how threading, device choice, and compilation affect iteration time.

format_environment_table(
    {
        "Numerical iterations": SCALING_DIRECTORY / "manifest.json",
        "Complete fits": FIT_TIMING_DIRECTORY / "manifest.json",
    }
)
