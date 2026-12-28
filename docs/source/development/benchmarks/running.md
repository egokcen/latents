(running-benchmarks)=

# Running benchmarks

The {doc}`Benchmark Gallery </auto_benchmarks/index>` displays saved results.
If you only want to revise a figure or its explanation, you can
{doc}`build the documentation <../documentation>` using those results. To measure
how a change to Latents affects recovery or runtime, run the relevant study
and compare its results with the original measurements.

## A first recovery run

The benchmarks live in the Latents repository. Run the commands below from the
root of a {doc}`local checkout <../workflow>`. The `--group benchmark` option tells
uv to include the dependencies for the benchmark suite.

Start with a small version of the group factor analysis (GFA) recovery study.
The `--smoke` option checks that you can simulate data, fit models, and save
results on your machine. It uses too few repetitions to draw conclusions about
recovery.

```sh
uv run --group benchmark python -m benchmarks gfa recovery \
    --smoke --output benchmarks/results/recovery-smoke
```

The progress messages count five **work units**. In this example, each unit
covers one sweep, a series of fits that varies one factor such as sample count.
The small study tries two values per sweep and runs each sweep once. The final
message should confirm that the command validated 10 recovery results and
their summary.

### Reading the results

The command creates `benchmarks/results/recovery-smoke/`. Recovery and
dimensionality studies use the layout shown below, which lets you trace a
summary statistic back to the fits that produced it.

| Output | What to look for |
| --- | --- |
| `manifest.json` | Which conditions did the study evaluate? Which code, solver settings, and computing environment did it use? |
| `fragments/` | Which work units finished? Each file holds the results of one completed unit. |
| `recovery.csv` | How did each fit stop, how many iterations did it take, and how well did it recover the generating model? |
| `recovery-summary.csv` | How many fits converged and how did each metric vary across repetitions of the same condition? |

For example, open `recovery.csv` in a spreadsheet and filter the `sweep` column
to `n_samples`. The two rows correspond to 50 and 100 training samples. Check
`stop_reason` and `completed_iterations` for each fit, then find the same rows
in `recovery-summary.csv`. With just one repetition, the mean
{ref}`relative error in the offsets <benchmark-relative-error>`
(`offset_relative_error_mean`) equals the individual fit's `offset_relative_error`.
The standard error is blank because we need multiple repetitions to estimate it.

## Choosing a study

The four Gallery pages draw on six commands. Each uses the same form as the
recovery example. Replace `recovery` with the study name and choose a fresh
output directory under `benchmarks/results/`, which Git ignores.

| Study | What it measures | Gallery page |
| --- | --- | --- |
| `recovery` | Parameter and signal recovery, held-out prediction | {ref}`Recovery and prediction <sphx_glr_auto_benchmarks_gfa_plot_1_recovery.py>` |
| `dimensionality` | Selected dimension counts and loading subspaces | {ref}`Dimensionality recovery <sphx_glr_auto_benchmarks_gfa_plot_2_dimensionality.py>` |
| `scaling` | Time per iteration as problem dimensions change | {ref}`Fitting runtime <sphx_glr_auto_benchmarks_gfa_plot_3_runtime.py>` |
| `fit-timing` | Elapsed time and iteration count for complete fits | {ref}`Fitting runtime <sphx_glr_auto_benchmarks_gfa_plot_3_runtime.py>` |
| `execution-comparison` | Device, threading, and compilation effects on iteration time | {ref}`Execution and fitting precision <sphx_glr_auto_benchmarks_gfa_plot_4_execution.py>` |
| `precision` | Effects of fitting precision on runtime, prediction, and dimensionality | {ref}`Execution and fitting precision <sphx_glr_auto_benchmarks_gfa_plot_4_execution.py>` |

**Study outputs.** Every completed study writes `manifest.json` and a
`*-summary.csv` file. The two scientific studies save each completed work unit
in `fragments/` and combine the results into a table such as `recovery.csv`.
The four performance studies save all measurements in a single report such
as `scaling.json`.

Every command accepts `--smoke`. Omit it to run the full study. For the options
available to a particular study, use `--help` after its name.

```sh
uv run --group benchmark python -m benchmarks gfa recovery --help
```

### Recovery and dimensionality

The two scientific studies repeat simulations independently. On a central
processing unit (CPU), several worker processes can share the work. For example,
the following full recovery run uses four workers with one PyTorch thread each.

```sh
uv run --group benchmark python -m benchmarks gfa recovery \
    --workers 4 --threads-per-worker 1 --output benchmarks/results/recovery
```

By default, both studies use one worker and one thread. Increasing the worker
count lets more fits run at once. Increasing the thread count lets each worker
use more CPU cores for individual calculations.

**Device choice.** Both studies support multiple workers only on the CPU.
To run either study on a compatible NVIDIA graphics processing unit (GPU),
use `--device cuda` and leave `--workers` at its default of one.

**Resuming a run.** If either study stops partway through, repeat the same command
with the same output directory. The command checks the manifest and reuses
completed fragments. In `recovery`, each fragment covers one repetition of one
sweep. In `dimensionality`, each covers one repetition across all combinations
of sample count and noise level. An interrupted work unit runs again from the
beginning.

If the combined results table already exists, the command validates it and
regenerates the summary without fitting again. Changes to the study design,
Git commit, environment, or execution settings can make a run incompatible.
Use a new directory for a changed configuration or a fresh run.

### Runtime, execution, and precision

The `scaling` and `fit-timing` studies run on the CPU. Full `execution-comparison`
and `precision` runs compare the CPU and an NVIDIA GPU on the same machine.
Use `--device cpu` on a machine without a compatible GPU. The small checks
default to the CPU. Even the small execution comparison compiles code, so its
first call can take time.

**Reusing a report.** If you have a saved performance report, you can regenerate
the summary and manifest in a new output directory without repeating the
measurements. Try it with a small scaling run.

```sh
uv run --group benchmark python -m benchmarks gfa scaling \
    --smoke --output benchmarks/results/scaling-smoke
uv run --group benchmark python -m benchmarks gfa scaling \
    --from-report benchmarks/results/scaling-smoke/scaling.json \
    --output benchmarks/results/scaling-refreshed
```

The report already specifies the workload and devices. Leave out `--smoke` and
`--device` when using `--from-report`.

## Refreshing the Gallery

Before publishing a full run, review the individual measurements and the
{doc}`study design <design>`. Check convergence and unusual results, and
confirm that the conditions support the comparisons on the page. A small
`--smoke` run or a CPU-only run of a device comparison cannot supply the full
Gallery results.

Copy the study's `*-summary.csv` and `manifest.json` together into the matching
directory under `benchmarks/gallery/data/gfa/`.

- The scientific studies use `recovery/` and `dimensionality/`.
- The runtime page reads `runtime/scaling/` and `runtime/fit-timing/`.
- The execution page reads `execution/comparison/` and `execution/precision/`.

The paths in the manifest's `results.files` refer to the original run directory.
Keep the detailed reports, per-fit tables, and fragments there.

When only the saved data changes, Sphinx-Gallery may reuse figures from the
previous build. To rerun the plotting scripts, build with Python 3.13 or later
and enable `run_stale_examples`.

```sh
uv run --isolated --locked --python 3.13 --group doc \
    sphinx-build -W -b html -D sphinx_gallery_conf.run_stale_examples=True \
    docs/source docs/_build/html
```

Inspect the rendered figures and tables. Check the numerical examples and
conclusions in `benchmarks/gallery/gfa/` against the new results before
committing the reviewed summaries, manifests, and any changes to the pages.
