(benchmarks)=

# Benchmarks

Latents uses controlled benchmark studies to examine scientific recovery and
computational performance. The {doc}`benchmark gallery </auto_benchmarks/index>`
presents reviewed results together with the experimental conditions needed to
interpret them.

This page describes principles that should remain stable as models and benchmark tools
evolve. Exact commands, configurations, and result formats belong with the benchmark
implementation that provides them.

## Two complementary questions

Scientific and performance benchmarks answer different questions:

| Study | Primary question | Typical evidence |
| --- | --- | --- |
| Scientific recovery | Does a method recover identifiable structure under controlled simulated conditions? | Parameter or subspace recovery, inferred dimensionality, predictive performance |
| Computational performance | What resources does an operation require as the workload and execution environment change? | Runtime, peak memory, iteration count, and profiler measurements |

A study may report both kinds of evidence, but its design should keep the scientific and
computational conclusions distinct. For example, two fit times are not directly
comparable if they use different stopping rules and reach meaningfully different
solutions.

## Tests and benchmark studies

The automated test suite provides bounded pass-or-fail checks suitable for continuous
integration (CI). Benchmark studies cover broader or more expensive experimental
conditions and often require scientific interpretation. They provide transparent
evidence about the conditions studied rather than another layer of unit tests.

The {doc}`testing guide <testing>` describes this distinction in more detail. A useful
benchmark result does not replace focused tests for the numerical functions, failure
paths, and public behavior involved in the experiment.

## Scientific recovery studies

Simulation provides known generating parameters, latent variables, and observations.
A recovery study fits the simulated observations and compares the resulting estimates
with scientifically meaningful generating quantities.

**Choose identifiable targets.** Factor models can be nonidentifiable under latent
permutations, sign changes, and some rotations. Elementwise loading error can therefore
penalize an equivalent solution. Depending on the question, suitable summaries may
include aligned loading estimates, loading-subspace error, shared variance,
group-membership recovery, inferred dimensionality, posterior moments, or predictive
performance.

**Study relevant conditions.** Recovery can be examined across factors such as sample
count, observed dimensionality, latent dimensionality, group count, group structure,
and signal-to-noise ratio. The selected range should include scientifically plausible
conditions as well as regimes expected to challenge the method.

**Match the design to the question.** A one-factor-at-a-time sweep helps isolate how one
condition affects recovery while holding the others fixed. A factorial design evaluates
selected combinations of two or more conditions. For example, evaluating every sample
count at every signal-to-noise ratio can show whether the effect of additional samples
depends on signal strength. Document the conditions held fixed and whether comparisons
reuse the same underlying simulation or use independent datasets.

## Performance studies

A performance benchmark should name the operation being measured. A numerical kernel,
one solver iteration, a complete fit, posterior inference for new observations, and an
end-to-end workflow answer different performance questions.

**Compare equivalent work.** Match the data, initialization, data type, device, thread
settings, and stopping policy when comparing implementations. For iterative fitting,
reporting iteration count, time per iteration, and total time can distinguish numerical
work from convergence behavior.

**Vary workload deliberately.** Measure runtime and peak memory across controlled
changes in sample count, observed dimensionality, latent dimensionality, group count,
or another relevant problem dimension. Small problems and large problems may favor
different devices or implementations, so benchmark ranges should include the intended
use cases. Compare the observed trend with the algorithm's expected scaling, while
recognizing that fixed overhead and a mixture of lower- and higher-order operations can
dominate a finite range.

**Account for the execution environment.** Record and control settings that affect the
measured work. For central processing unit (CPU) studies, this includes the thread
count and the numerical libraries used for linear algebra. Warm up numerical libraries
and accelerators before measuring steady-state execution.

**Measure compilation separately.** Compilation adds startup work before an optimized
calculation can run. Report that initial cost separately from warmed execution, which
reuses the optimized calculation. Changes to tensor shapes, data type, device, or
whether gradients are tracked can require PyTorch to prepare another version, so
document which conditions reuse compiled work.

**Synchronize GPU measurements.** Graphics processing unit (GPU) operations are
normally launched asynchronously: Python can continue while the device is still
computing. A host-side timer should therefore wait for earlier GPU work before it starts
and wait again for the measured work to finish before it stops. Without those waits,
the timer may measure only how long Python took to queue the operations, making the
calculation appear faster than it was. GPU timing events offer another approach: they
insert start and stop markers into the queued GPU work, then report the elapsed device
time once the stop marker completes.

**Measure differentiation when it matters.** A forward calculation alone does not
represent a workflow that also propagates gradients. For differentiable studies,
identify the quantity being differentiated, measure the backward calculation, and
report the memory retained to calculate gradients as well as peak memory. Clear
accumulated gradients between repetitions unless their accumulation is part of the
measured workflow.

**Profile before optimizing.** Profilers can attribute time, memory allocation, and
device transfers to individual operations. Collecting that detail can slow execution or
increase memory use. Use a profiler to locate bottlenecks, then use lighter-weight timers
and memory counters for measurements intended to represent ordinary execution. A
profiler's cumulative allocation total counts memory allocated over time; it is not the
same as peak memory held at one moment. Use the device's peak-memory measurement when
that distinction matters.

## Controlled repetition and randomness

Repetition serves different purposes in scientific and performance studies.

- Repeating the same fixed workload estimates timing variability and measurement noise.
- Repeating an experiment with independently simulated datasets or fitting
  initializations estimates scientific variability.

The study should make clear which quantities remain fixed across repetitions. Paired
comparisons reuse the same simulated parameters, observations, or initialization to
isolate one change. Examples include comparing two solvers on the same dataset or
forming several sample-count conditions from subsets of one larger dataset. Independent
repetitions instead redraw specified quantities, such as generating parameters,
observation noise, or initializations, to characterize variation across those
realizations.

Use explicit, reproducible random streams for generating parameters and latent
variables, drawing observation noise, and initializing a fit. Keeping these sources of
randomness conceptually separate allows one source to vary while the others remain
fixed. Use a documented mapping from experiment identifiers, such as the condition,
repetition, and random-stream role, to reproducible seeds. The mapping should reconstruct
the same streams without depending on the order in which experiments execute.

Retain the result from each repetition until aggregation. Report a measure of variability
with the central estimate. For paired comparisons, record what identifies a pair. For
independent repetitions, record which random quantities are redrawn. The appropriate
summary depends on the distribution of the metric and the scientific question.

## Record experimental provenance

Benchmark results depend on more than the model configuration. Record enough context to
interpret and reproduce each study:

- PyTorch, Python, and relevant dependency versions;
- the Git commit or Latents release version and the benchmark configuration;
- processor, accelerator, memory, and operating system;
- device, data type, thread settings, and relevant backend options;
- random seeds or the information used to derive random streams; and
- warm-up, compilation, synchronization, and measurement policies for performance
  studies.

A fixed seed reproduces a random stream only within a compatible environment. Exact
agreement is not guaranteed across PyTorch versions, devices, hardware, or parallel
execution settings. Persist realized simulation data when an experiment requires the
exact same dataset rather than regeneration from a recipe.

## Separate experiments from presentation

Benchmark execution should produce structured results and provenance without depending
on a plotting script. Gallery examples can then load reviewed results, create figures,
and explain the scientific or computational conclusions. This separation makes it
possible to inspect the underlying values, revise a visualization without rerunning an
experiment, and reuse the same results in another analysis.

Commit the compact, reviewed summaries needed to render the benchmark gallery with a
copy of the run's `manifest.json`. The paths in `results.files` refer to the original
run directory, even when the Gallery includes only the summary. Full per-repetition
tables, generated datasets, profiler traces, and other large intermediate artifacts
should not be committed by default. Review those underlying results before aggregation.
The rendered page should state the conditions being compared, show meaningful
variability, and discuss limitations that affect interpretation.

### Refresh performance summaries

The group factor analysis (GFA) performance commands each write a raw JSON report,
a comma-separated values (CSV) summary, and a manifest. Use a separate output
directory for each run:

```sh
uv run python -m benchmarks gfa scaling --output runs/scaling
uv run python -m benchmarks gfa fit-timing --output runs/fit-timing
uv run python -m benchmarks gfa execution-comparison --output runs/execution
uv run python -m benchmarks gfa precision --output runs/precision
```

Use `--smoke` for a short CPU check. The full execution and precision studies
default to comparing CPU and GPU on the same host. Both accept `--device cpu` for a
CPU-only run. To regenerate artifacts, pass the archived JSON report to its command:

```sh
uv run python -m benchmarks gfa scaling --from-report runs/scaling/scaling.json \
    --output runs/refreshed-scaling
```

After reviewing the results, copy the summary and manifest into the corresponding
study directory under `benchmarks/gallery/data/gfa/`.
