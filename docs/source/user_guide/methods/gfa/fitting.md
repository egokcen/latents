(gfa-fitting)=

# Fitting and interpretation

The posterior for group factor analysis (GFA) cannot be calculated exactly. Latents
instead uses coordinate ascent variational inference (CAVI) to optimize a structured
approximation. Each iteration updates the posteriors for the loading matrix, automatic
relevance determination (ARD) precisions, offsets, observation-noise precisions, and
training latent variables. These updates collectively improve the evidence lower bound
(ELBO), an objective that balances how well the model explains the observations
against its divergence from the prior.

## Fit a model

The default solver is CAVI with its standard convergence and numerical settings. A
fixed seed makes its randomized initialization reproducible without changing
PyTorch's global random-number generator:

```python
from latents.gfa import GFAModel
from latents.gfa.callbacks import ProgressCallback

model = GFAModel(
    group_layout=(4, 6),
    latent_dim=5,
    dtype=observations.dtype,
    device=observations.device,
)
fit_result = model.fit(
    observations,
    seed=0,
    callbacks=(ProgressCallback(),),
)
```

Here, `observations` has shape `(n_samples, 10)`, and the two entries in
`group_layout` assign the first four and final six features to separate groups. The
progress callback is optional. It reports the current ELBO, its change after an
initial convergence warmup, and the corresponding convergence tolerance.

Construct a {class}`~latents.gfa.fitting.solvers.CAVI` object and pass it as `solver`
when the iteration limit, convergence tolerances, or private-variance bound need to be
changed. Keeping solver policy outside the model makes the same model definition
usable across different fitting experiments.

(gfa-execution-mode)=
### Choose an execution mode

CAVI uses ordinary PyTorch execution by default. This eager mode starts without a
compilation delay and is a sensible choice for short fits or workloads whose tensor
shapes change frequently.

For a fit with many repeated iterations, PyTorch can compile the numerical calculation:

```python
from latents.gfa.fitting.solvers import CAVI

solver = CAVI(execution="compiled")
fit_result = model.fit(observations, solver=solver, seed=0)
```

Compiled fitting uses the same update equations and convergence policy as eager
fitting. The first iteration includes the cost of preparing the optimized calculation,
while later iterations reuse it. Whether that startup cost is recovered depends on the
problem dimensions, device, data type, and number of iterations. Eager execution
therefore remains the default rather than Latents selecting an execution mode from a
fixed problem-size threshold.

## Locate fitted quantities

Successful fitting updates the model and returns data-specific results:

| Object | Contents | Lifetime |
| --- | --- | --- |
| `model.observation_posterior` | Posterior over loadings, ARD precisions, offsets, and observation-noise precisions. | Retained by the fitted model and used for later inference. |
| `fit_result.training_posterior` | Posterior over the training samples' latent variables. | Specific to the observations used in this fit. |
| `fit_result.history.elbo` | Initial ELBO followed by one value after every completed iteration. | Diagnostic record for this fit. |
| `fit_result.status` | Stopping reason, completed iteration count, and numerical diagnostics. | Diagnostic summary for this fit. |

The training latent posterior is not persistent model state. New observations have
their own latent posterior, inferred from the fitted observation-model parameters.
The {doc}`probabilistic-quantities guide
<../../concepts/probabilistic_quantities>` explains this separation in more detail.

## Assess convergence

After the first two completed iterations establish a baseline, the solver declares
convergence when the ELBO change satisfies

$$
\left|\mathcal{L}_t - \mathcal{L}_{t-1}\right|
\leq
\epsilon_{\mathrm{abs}}
+ \epsilon_{\mathrm{rel}}
\left|\mathcal{L}_{t-1} - \mathcal{L}_{\mathrm{base}}\right|,
$$

provided that the ELBO has not materially decreased. The absolute tolerance
$\epsilon_{\mathrm{abs}}$ is measured in ELBO units. The relative tolerance
$\epsilon_{\mathrm{rel}}$ scales with the improvement accumulated since the baseline,
so it adapts to the objective scale. By default, the absolute tolerance is zero and
the relative tolerance is $10^{-6}$.

CAVI is mathematically expected to increase the ELBO, but floating-point roundoff can
produce tiny negative changes. Latents tolerates decreases consistent with numerical
roundoff. A larger decrease is recorded in `fit_result.status.elbo_decreased` and does
not satisfy the convergence criterion for that iteration.

The main stopping outcomes are:

- `"converged"`: the ELBO met the convergence criterion.
- `"max_iterations"`: the solver reached its iteration limit before convergence.

The status also records whether the ELBO materially decreased at any point and
whether an observation-noise variance reached its configured lower bound. These flags
identify results that deserve closer inspection; neither flag alone determines
whether a fitted model is scientifically useful. Inspect the ELBO trajectory,
recovered structure, and predictive behavior together.

## Warm starts, continuation, and callbacks

A **warm start** begins a new fit from supplied variational posterior parameters. It
creates a new ELBO history and convergence baseline. A **seamless continuation**
resumes a stopped solver run with its existing history, baseline, diagnostics, and
numerical policy. In the same reproducibility environment, continuation follows the
same subsequent trajectory as an uninterrupted run.

Callbacks can display progress, emit structured log messages, or save recoverable
checkpoints without changing the numerical updates. The {ref}`production workflow
<sphx_glr_auto_examples_gfa_plot_4_production.py>` demonstrates callbacks,
checkpointing, continuation, and model persistence.

## Interpreting fitted structure

The loading posterior describes how strongly each latent variable contributes to
each observation group. Its column magnitudes provide a natural basis for quantifying
shared variance and deciding which groupwise contributions are scientifically
meaningful.

(gfa-loading-energy)=
### Loading energy and variance

For latent variable $j$ in group $m$, Latents defines the posterior predictive shared
variance as the expected squared magnitude of the corresponding loading column:

$$
s_j^{(m)}
= \mathbb{E}\!\left[\left\lVert\mathbf{c}_j^{(m)}\right\rVert_2^2\right]
= \left\lVert\mathbb{E}\!\left[\mathbf{c}_j^{(m)}\right]\right\rVert_2^2
+ \sum_i \operatorname{Var}\!\left[c_{ij}^{(m)}\right].
$$

This quantity includes both the squared posterior mean and uncertainty in the loading
values. The alternative posterior-mean calculation retains only the first term. The
posterior-mean calculation can help describe a point estimate, while the posterior
predictive calculation better represents variance implied by the complete approximate
posterior. Latents uses the posterior predictive calculation by default.

Several related summaries answer different questions:

| Summary | Denominator | Interpretation |
| --- | --- | --- |
| Shared-variance fraction | Total loading energy within the group | How the group's structured variance is divided among latent variables. |
| Total-variance fraction | Total loading energy plus observation-noise variance | How much of the group's complete modeled variance is attributed to one latent variable. |
| Signal-to-noise ratio (SNR) | Observation-noise variance | How strong the group's complete latent signal is relative to its noise. |

For example, the shared-variance fraction of latent variable $j$ in group $m$ is

$$
\nu_j^{(m)}
= \frac{s_j^{(m)}}{\sum_k s_k^{(m)}}.
$$

The posterior predictive SNR is

$$
\operatorname{SNR}^{(m)}
= \frac{\sum_j s_j^{(m)}}
{\sum_i \mathbb{E}\!\left[\left(\phi_i^{(m)}\right)^{-1}\right]}.
$$

Here, *posterior predictive* describes how loading and noise-precision uncertainty
contribute to the model-implied variance. It does not refer to prediction on held-out
observations. Passing `method="posterior_mean"` to the analysis functions instead uses
squared posterior-mean loadings and reciprocal posterior-mean noise precisions.

### Groupwise relevance and dimensionality

The high-level analysis applies one consistent variance convention to the loading and
noise terms:

```python
from latents.gfa.analysis import analyze_dimensionality

dimensionality = analyze_dimensionality(model.observation_posterior)

group_dimensionality = dimensionality.significant_latent_mask.sum(dim=-1)
print(group_dimensionality)
print(dimensionality.signal_to_noise_ratio)
```

A latent variable is significant within a group when both of the following conditions
hold:

1. Its shared-variance fraction is at least `shared_variance_threshold`, which defaults
   to 0.02.
2. The complete group's SNR is at least `signal_to_noise_ratio_threshold`, which
   defaults to 0.001.

The SNR condition is important for groups with almost no structured variation. Without
it, several negligible loading columns could have similar relative energies and make a
nearly noise-only group appear high-dimensional.

The thresholds classify posterior summaries; they do not alter the fitted posterior.
An insignificant loading block can remain nonzero, and its uncertainty is still
available. The continuous variance and SNR quantities remain connected to PyTorch's
automatic differentiation system. The Boolean significance mask and the dimension
types derived from it are discrete and therefore not differentiable.

### Dimension types and pairwise overlap

The {class}`~latents.gfa.analysis.DimensionalityResult` contains both groupwise
statistics and summaries across groups:

| Field | Meaning |
| --- | --- |
| `significant_latent_mask` | Whether each latent variable is significant in each group. |
| `signal_to_noise_ratio` | SNR used to determine whether each group contains meaningful shared structure. |
| `dimension_types` | Distinct, exclusive group-membership patterns found among the latent variables. |
| `counts` | Number of latent variables assigned to each dimension type. |
| `shared_variance_fraction_by_type` | Groupwise shared-variance fractions aggregated within each dimension type. |

For example, a latent variable significant in Groups A, B, and C belongs only to the
A-B-C dimension type. It does not also belong to the A-B, A-C, or B-C types.

Pairwise analysis answers a different question. It counts every latent variable shared
by a pair, even when that variable is also significant in additional groups:

```python
from latents.gfa.analysis import analyze_pairwise_dimensionality

pairwise = analyze_pairwise_dimensionality(dimensionality)
print(pairwise.shared_dimensionality)
```

Exact dimension types are useful for describing the complete group-membership
structure. When many groups make the complete set of membership patterns difficult to
summarize, pairwise analysis instead reports the latent overlap between each pair of
groups. The {ref}`fitting example
<sphx_glr_auto_examples_gfa_plot_2_fitting.py>` demonstrates dimensionality analysis
and visualization on simulated data with known structure.

### Choose thresholds in context

The default thresholds provide a practical starting point, not a universal definition
of scientific relevance. Conclusions near either threshold should be checked for
sensitivity to reasonable alternatives. Loading structure, SNR, prediction on held-out
data, and domain knowledge provide complementary evidence. When comparing datasets or
experimental conditions, use a consistent analysis convention and report the selected
thresholds.

## Compaction and model persistence

An overcomplete model is useful during fitting, but insignificant latent variables
need not remain in a model used for later analysis or inference. Compaction applies a
completed dimensionality analysis to create a smaller fitted model:

```python
from latents.gfa.analysis import analyze_dimensionality

dimensionality = analyze_dimensionality(model.observation_posterior)
compact_model = model.compact(dimensionality=dimensionality)

print(model.latent_dim)
print(compact_model.latent_dim)
```

A latent variable is retained when it is significant in at least one group. Compaction
removes only variables that are insignificant in every group. Otherwise, the latent
variable's existing loading structure is preserved.

`compact()` does not repeat fitting. It returns an independent model containing the
selected prior and posterior quantities, while the original model remains unchanged.
If the analysis classifies every latent variable as insignificant, compaction raises
an error rather than implicitly constructing a noise-only model.

A fitted model can then be stored for later analysis or inference:

```python
from latents.gfa import GFAModel

compact_model.save("gfa-model.safetensors")
loaded_model = GFAModel.load(
    "gfa-model.safetensors",
    device=compact_model.device,
)

latent_posterior = loaded_model.posterior(new_observations)
```

The saved model contains its prior and fitted observation-parameter posterior in
SafeTensors format. It does not contain the training-data latent posterior, fit
history, or solver execution state. Those quantities are not needed to infer latent
variables for new observations.

A model file and a fitting checkpoint therefore serve different purposes. A model
file preserves the fitted parameters needed for later use. A checkpoint additionally
preserves solver progress so that an interrupted fit can continue from its last
completed iteration. The {ref}`production workflow
<sphx_glr_auto_examples_gfa_plot_4_production.py>` demonstrates both forms of
persistence.
