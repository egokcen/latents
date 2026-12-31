(benchmark-design)=

# Benchmark design

Latents benchmarks help researchers judge what a method can recover from their
data and what it will cost to run. Both depend on the conditions of the study.
A method that recovers weak signals in a large dataset may miss them in a
smaller one, and a computing device that saves time on large problems may offer
little advantage on small ones.

This guide explains the design choices behind the {doc}`Benchmark Gallery
</auto_benchmarks/index>` and how to approach a new study. The starting point is
the question a reader wants to answer. That question determines what to measure,
which conditions to vary, and what to hold fixed.

## What benchmarks tell us

Most benchmark questions concern scientific recovery, computational performance,
or both.

| Study | Primary question | Typical evidence |
| --- | --- | --- |
| Scientific recovery | What structure can a method recover from simulated data? | Parameter estimates, inferred dimensionality, predictive performance |
| Computational performance | How do resource requirements change with the problem and the computing environment? | Time per iteration, iterations to convergence, total runtime, peak memory |

The range of conditions is what makes benchmarks a useful complement to
{doc}`automated tests <../testing>`. A test can check that a fit recovers a known
number of latent variables in a specific simulation. A benchmark can show how
often it does so as the amount of data and the strength of the signal vary.

## Scientific recovery

Simulation gives us a known reference against which to evaluate a fit. Designing
a recovery study involves deciding what counts as a successful estimate, then
constructing simulations that let us assess it.

### Defining recovery

Whether a parameter is *identifiable* depends on the model. If different values
of a parameter can give exactly the same distribution of observations, even
unlimited data cannot distinguish them. A fitting algorithm may return one of
those values consistently, but that alone does not make it identifiable.

For example, reversing the sign of a latent variable and its corresponding
loading column leaves the observations unchanged. Reordering the variables and
columns together has the same property, as do some rotations. Comparing loading
matrices entry by entry can then penalize a fit that recovered the same patterns
of variation.
When those patterns are the scientific target, we can compare the
{ref}`subspaces spanned by the loading columns <benchmark-loading-subspace>`.
When the goal is prediction, we can measure how accurately the fit predicts
held-out observations.

### Designing the simulation

Once the target is clear, the next choice is how much of the generating model
to specify when fitting. Two studies of group factor analysis (GFA) illustrate
why the answer depends on the question.

- The {ref}`recovery and prediction study <sphx_glr_auto_benchmarks_gfa_plot_1_recovery.py>`
  fits the model with the same number of latent variables used to generate the
  data. We can then study parameter recovery at a known dimensionality.
- The {ref}`dimensionality study <sphx_glr_auto_benchmarks_gfa_plot_2_dimensionality.py>`
  generates data with 10 latent variables and fits 20 candidates. Each generating
  variable accounts for at least 2% of the shared variance. Checking this condition
  matters because the study uses the same 2% threshold to select fitted variables.
  A weaker generating variable could fall below the threshold even if the model
  recovered its contribution perfectly.

### Choosing experimental conditions

A useful range includes typical datasets and conditions where recovery may
become difficult. Varying one factor at a time helps isolate its effect. For
example, the recovery study holds the total number of observed features fixed
as it divides them among more groups. Otherwise, any change in recovery could
also reflect a change in the amount of data available.

Some questions concern how two factors interact. The dimensionality study
evaluates every sample count at every signal-to-noise ratio (SNR). This design
lets us ask whether additional samples help as much when the signal is weak as
when it is strong.

## Computational performance

The operation we time determines what a speedup means. A faster numerical
calculation can save time on every iteration, while a change in the stopping
rule can save time by ending a fit earlier. The distinction matters when
comparing two implementations or deciding which one to use.

### Iteration cost and total runtime

The {ref}`GFA runtime study <sphx_glr_auto_benchmarks_gfa_plot_3_runtime.py>`
measures how the cost of an iteration grows with problem size. It also times
complete fits, including initialization, convergence checks, and preparation of
the result. Reporting the iteration count alongside total time helps readers
see how much work each fit required.

**Scaling with problem size.** Different calculations can dominate runtime at
different problem sizes. For example, the cost of some GFA matrix operations grows
cubically with the number of latent variables. With only a few latent variables,
other operations can account for most of the time. Measuring across a range of
problem sizes shows when the expected scaling becomes apparent in practice.

**Comparable workloads.** To isolate the effect of one execution setting, such
as the number of threads, keep the data, initialization, stopping rule, and other
settings fixed where possible. If one configuration fits the model faster, we
can also check whether the speedup affects the results. For a study of
dimensionality, we might report the time saved per dataset and how often the
faster and slower fits select the same number of latent variables.

### Startup and repeated execution

The time a single fit takes can include initializing libraries and moving data
to a device. When we repeat a calculation many times, we may also want to
know how fast it runs once the libraries and data are ready. An untimed warm-up
lets us measure that recurring cost separately.

**Compilation.** A fit can finish before faster iterations have saved enough
time to cover the cost of compilation. To estimate when compilation pays off,
we compare the extra time PyTorch spends on the first call with the time saved
on each subsequent iteration. That estimate assumes the fit can reuse the
compiled calculation. Changes to tensor shapes, data type, device, or gradient
tracking can trigger another compilation.

**Device timing.** Even the choice of when to stop the timer matters. A central
processing unit (CPU) can queue work on a graphics processing unit (GPU) and
continue running Python while the GPU is still computing. A timer in Python
could then measure only how long it took to queue the work. To measure elapsed
time, we wait for earlier GPU work to finish before starting the timer and for
the measured work to finish before stopping it. For time spent on the GPU itself,
timing events mark the start and end of the calculation in the queue.

### Memory and profiling

A timer tells us how long a fit takes. A profiler helps explain where that
time goes by recording individual operations, memory allocations, and transfers
between devices. Recording those details can itself slow the fit. Once a
profile has helped us identify a promising change, we can measure its effect
by timing both implementations with the profiler turned off.

**Peak memory.** To judge whether a workload will fit on a device, we need to
know how much memory it holds at its peak. A profiler may also report the sum
of all memory allocations. That total can far exceed peak usage because a fit
can release and reuse memory between iterations.

**Gradient calculations.** An analysis that uses gradients can take more time
and memory than the forward calculation alone. PyTorch may need to keep
intermediate values in memory to compute the derivatives. To interpret a
measurement, readers need to know which derivatives we computed and whether
the timing includes that calculation. Clearing gradients between repetitions
prevents values from carrying over unless the analysis calls for accumulating
them.

## Repetition and randomness

What we repeat determines which sources of variation we can study. Timing the
same fit several times tells us how much runtime fluctuates on a fixed problem.
Fitting independently simulated datasets tells us how much recovery varies from
one dataset to another. To study sensitivity to initialization, we could fit
the same dataset from several starting points.

**Paired comparisons.** We can also vary one aspect of a simulation while
preserving the others. In the dimensionality study, each repetition starts with
a new simulation. Within that repetition, we generate datasets at different
SNRs by rescaling the same noise draws. At a given sample count, each dataset
therefore contains the same underlying signal. Pairing the datasets this way
makes it easier to see how noise affects recovery.

In both the recovery and dimensionality studies, each fit has its own
initialization seed. Differences between fits can therefore reflect different
starting values even when the simulations share random draws. To isolate the
effect of numerical precision, the fitting precision study generates one set
of starting values for each pair of fits and converts it to both precisions.

**Random streams.** Separate random number generators give us control over
which draws the conditions share. For example, changing how we initialize a
fit leaves the simulated observations unchanged. The recovery and dimensionality
studies derive seeds from the study, repetition, and purpose of each draw. A
repetition then uses the same draws whether it runs first or last, even when
workers run in parallel.

## Interpreting and reporting results

When readers compare two curves in the Gallery, they need to know what each
point represents, how much it varies, and which fits contributed to it.

**What do the shaded bands show?** In the recovery study, the bands show the
standard error of the mean across independent simulations. They tell us how
precisely we estimated average recovery. In the runtime study, we time blocks
of consecutive iterations and calculate the average time per iteration in
each block. The bands span the middle half of those averages, showing how
much repeated timings vary around the median.

**Which fits contribute to an average?** If the most difficult fits fail to
converge, averaging only the successful fits can make recovery look better
than it is. Reviewing convergence, numerical warnings, and failures helps us
decide which results to include and explain any exclusions.

Even when all fits converge, a metric can be undefined for some of them. In
the dimensionality study, only 7 of 20 fits selected any latent variables at
100 samples and an SNR of 0.3. All 20 fits contribute to the mean dimension
count, including the 13 zeros. For those 13 fits, there is no selected loading
energy to divide by. The mean fraction of fitted loading energy outside the
generating subspace therefore describes just the other 7 fits.

**What can a single case tell us?** An individual fit can reveal something
that an average obscures. In the
{ref}`fitting precision study <sphx_glr_auto_benchmarks_gfa_plot_4_execution.py>`,
single and double precision gave nearly identical predictions. On one dataset,
the single-precision fit stopped earlier and selected an extra latent variable.
When we ran both fits for the same number of iterations, they selected the
same number of variables.

The example gives readers a reason to compare stopping iterations when the two
precisions yield different dimension counts. To estimate how often stopping
earlier changes the count, we would need a broader study with independent
datasets representative of the intended use.

## Reproducibility and publication

Another contributor may want to repeat a study on a different machine or
investigate an unusual fit. Each run produces a manifest, a file that records
the study configuration, software versions, and computing environment. Together
with the study code at the recorded revision, it lets a contributor reconstruct
the details that could affect the comparison.

- The Latents release or Git commit, Python and PyTorch versions, and relevant
  dependency versions
- Processor, accelerator, memory, operating system, and numerical libraries
- Device, data type, thread count, and settings that affect numerical precision
- Seeds or the information needed to derive them, including which draws were shared
- Warm-up, compilation, synchronization, and timing procedures

**Reproducing a dataset.** The recorded seeds let us repeat a simulation in a
compatible environment. Different software versions or devices can produce
different draws from the same seed. For comparisons across environments, we
can save the simulated observations once and use them in every fit.

**From results to figures.** The benchmark commands save individual measurements
so we can investigate unusual results before deciding how to summarize them.
The Gallery reads compact, reviewed summaries. That separation lets contributors
revise a figure without rerunning the experiment. We commit each summary with
its manifest and normally keep the full measurements, generated datasets, and
profiler traces outside version control.

{doc}`Running benchmarks <running>` walks through a small recovery
study and explains how to refresh the Gallery after a full run.
