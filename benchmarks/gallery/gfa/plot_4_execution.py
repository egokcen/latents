"""
GFA execution and fitting precision
===================================

When does moving a group factor analysis (GFA) fit to a graphics processing unit
(GPU) save time? And how many iterations does it take to recover the cost of
compilation? We compare an eight-thread central processing unit (CPU) and an NVIDIA
A100 on the same host. On both devices, we time a numerical iteration in eager mode,
where PyTorch executes the calculations directly, and compiled mode, where PyTorch
optimizes them before running them. We also compare complete fits in single and
double precision to see how the choice affects prediction and selected dimensionality.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from benchmarks.gfa.performance.plotting import plot_device_crossover
from benchmarks.gfa.performance.tables import (
    format_compilation_table,
    format_environment_table,
    format_precision_table,
)

DATA_DIRECTORY = Path("../data/gfa/execution")
COMPARISON_DIRECTORY = DATA_DIRECTORY / "comparison"
PRECISION_DIRECTORY = DATA_DIRECTORY / "precision"
EXECUTION_SUMMARY = pd.read_csv(
    COMPARISON_DIRECTORY / "execution-comparison-summary.csv"
)


# %%
# The GPU gains ground as the dataset grows
# -----------------------------------------
#
# Each timing block runs 100 consecutive iterations of coordinate ascent variational
# inference (CAVI). Each iteration updates the approximate posteriors over latent
# variables and model parameters, then evaluates the evidence lower bound (ELBO)
# used to check convergence. The observations and initial variational parameters
# are already on the device. We report the median time per iteration across five
# blocks after warm-up.
#
# The two panels fix the number of fitted latent dimensions at 20 and divide the
# observed features evenly across four groups. Each cell compares the eight-thread
# CPU with the A100 at the same sample and feature counts in double precision
# (``float64``). Blue cells indicate a GPU advantage, and orange cells indicate a CPU
# advantage. A ratio of one means both devices took the same time.

plot_device_crossover(EXECUTION_SUMMARY)
plt.show()


# %%
#
# With only 32 observed features (left column), the GPU first overtakes the CPU
# at 10,000 samples in eager mode and at 4,000 samples in compiled mode. At the
# largest data size (top-right cell of each panel), the A100 is about 30 times faster
# than the CPU in eager mode and 24 times faster in compiled mode. At that size,
# GPU memory allocated to tensors peaked at about 408 MiB in eager mode.
#
# These speedups apply to individual iterations after warm-up. For a complete
# analysis, the time saved also depends on data transfer, initialization,
# compilation, and the number of iterations to convergence.
#
# CPU threading also matters as the work grows. In eager double precision, one and
# eight threads take similar time on the small workload sized to match the
# :ref:`worked fitting example <sphx_glr_auto_examples_gfa_plot_2_fitting.py>`.
# Eight threads are about 1.5 times faster on the 1,000-sample scaling baseline from
# the :ref:`runtime benchmark <sphx_glr_auto_benchmarks_gfa_plot_3_runtime.py>`
# and 2.5 times faster when fitting 100 latent dimensions.


# %%
# Compilation pays off when the savings accumulate
# -------------------------------------------------
#
# Once compilation is complete, the median iteration time is lower in every setting
# we tested. The first compiled call takes between 4.6 and 23.3 seconds. A fit can
# converge before the savings from faster iterations cover that initial cost.
# We estimate the break-even point by counting the first call as one iteration,
# then adding the cost of each remaining iteration at the warmed compiled rate.
# The break-even count is the first iteration count where that total is at or below the
# eager total. The estimate assumes that later iterations use the same compiled
# calculation without paying the compilation cost again.
#
# Three workloads (Gallery-sized, Scaling baseline, and More samples) match the
# sizes in the runtime benchmark. The fourth (100 fitted latents) uses 2,000 samples
# and 500 observed features split across four groups. The table shows the speedup
# after the first call and the number of iterations needed to break even in double
# and single precision (``float64`` and ``float32``).

format_compilation_table(EXECUTION_SUMMARY)


# %%
#
# The break-even count depends on how much time each iteration saves. In double
# precision, compilation speeds up the scaling baseline on the A100 by about
# 1.8 times, saving 1.6 milliseconds per iteration. Breaking even takes about 8,900
# iterations. With 100 fitted latent dimensions on the CPU, a 1.5-fold speedup saves
# about 117 milliseconds per iteration and pays for compilation in about 50
# iterations. For that workload, we measured iteration time only.
#
# The three workloads timed through convergence in the eager, double-precision
# runtime study took about 670 to 1,560 iterations. Across those workloads,
# the lowest estimated break-even point in double precision was about 3,750
# iterations. For a single fit at those sizes, eager execution is a good
# starting point when compilation would occur at startup.
# The :ref:`fitting guide <gfa-execution-mode>` shows how to enable compilation.


# %%
# Fitting precision can change when a fit stops
# ---------------------------------------------
#
# Single precision shortened every complete fit in this comparison. To see whether
# the faster fits support the same interpretation, we compare held-out prediction
# and how the selected latent dimensions are shared across groups.
#
# We simulate three datasets with five generating latent dimensions shared by four
# observation groups.
# Each simulation supplies 4,000 training samples and a separate set of 1,000 held-out
# samples. The smaller workload uses the first 1,000 training samples. At both sizes,
# we fit 20 candidate latent dimensions in eager mode with the solver's default
# stopping settings. Both fits in each pair start from the same observations
# and initial parameter values. We prepare these inputs in the appropriate
# precision before starting the timer for each fit.
#
# After fitting, we evaluate every model in double precision on the CPU. As in the
# :ref:`worked fitting example <sphx_glr_auto_examples_gfa_plot_2_fitting.py>`,
# we predict each held-out observation group from the remaining groups and report
# the pooled coefficient of determination, :math:`R^2`. We also count how many
# selected dimensions are shared by each combination of observation groups.
# Two fits agree on dimensionality when the counts match for every combination.
#
# Each table row summarizes three precision pairs at one sample count and device.
# The time ratio divides the double-precision fit time by the single-precision fit
# time within each pair, including the effect of when the solver stopped. A ratio
# above one indicates a faster fit in single precision.

format_precision_table(pd.read_csv(PRECISION_DIRECTORY / "precision-summary.csv"))


# %%
#
# **Predictions stay close across precisions.** All 24 fits met the default
# convergence criterion. The largest absolute change in held-out :math:`R^2` was
# about 0.00028. Single precision stopped in fewer iterations in every pair, so the
# fit-time ratios reflect both the cost of an iteration and the number of iterations
# completed.
#
# **Stopping earlier can change the selected dimensionality.** Both disagreements
# came from the same 4,000-sample dataset. Single precision stopped earlier on both
# devices and selected six dimensions shared by all four groups. Double precision
# ran to iteration 755 and selected five.
#
# In single precision, two successive iterations gave the same computed ELBO.
# The solver saw zero change, which satisfied the convergence criterion. In double
# precision, the ELBO was still increasing at the corresponding iterations.
# When we ran both precisions through iteration 755, both selected the same five
# dimensions and their held-out :math:`R^2` scores were nearly identical. The
# stopping decision affected the inferred dimensionality, even though held-out
# prediction was largely insensitive to it.


# %%
# Benchmark environment
# ---------------------
#
# The execution and precision studies ran on separate instances with the same
# processor and GPU models and the same PyTorch build. Each study compared both
# devices on one host. The main CPU comparisons used eight PyTorch threads, and
# the GPU used full precision for ``float32`` matrix multiplication (the A100 can
# also use `TensorFloat-32 <https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices>`_
# to accelerate matrix multiplication at reduced precision).

format_environment_table(
    {
        "Execution comparison": COMPARISON_DIRECTORY / "manifest.json",
        "Fitting precision": PRECISION_DIRECTORY / "manifest.json",
    }
)
