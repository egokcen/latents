(philosophy)=
(probabilistic-quantities)=

# Probabilistic quantities and uncertainty

Bayesian models describe unknown quantities with probability distributions. A fitted
model therefore contains more than one best estimate: it also represents uncertainty
about model parameters and latent variables. This page uses group factor analysis
(GFA) to explain the corresponding objects in Latents and how they move through
simulation and inference workflows.

## Core terms

| Term | Meaning |
| --- | --- |
| **Prior** | A distribution that expresses assumptions about an unknown quantity before observing the data used for inference. |
| **Sample** | One random draw from a distribution. Repeated draws vary according to that distribution. |
| **Concrete parameters** | One set of tensor values that can be used directly in a model computation, such as a loading matrix, offset, and noise precision. |
| **Posterior** | A distribution over an unknown quantity after conditioning on observations. GFA uses approximate posteriors. |
| **Posterior mean** | The expected value under a posterior distribution. It provides a deterministic point estimate. |
| **Variance or covariance** | A summary of posterior uncertainty. Covariance also describes how uncertainty varies jointly across dimensions. |

A sample from a prior, a posterior sample, and a posterior mean can all provide
concrete parameters. Their numerical role may be similar, but their interpretation is
different. The source of the values should therefore remain clear in an analysis.

## One probabilistic workflow

The same distributional objects support both simulation and inference:

::::{div} mermaid-md
```{mermaid}
flowchart LR
    PRIOR["Priors"] -->|draw from| DRAWS["Parameters and latent variables"]
    DRAWS -->|sample from observation model| OBS["Observations"]
    PRIOR --> FIT["Fitting"]
    OBS --> FIT["Fitting"]
    FIT --> MODEL["Fitted GFA model"]
    FIT --> TP["Training latent posterior"]
    MODEL --> OP["Stored observation-parameter posterior"]
    MODEL -->|combine with new observations| NP["New-data latent posterior"]
```
::::

In simulation, parameters and latent variables are drawn from their priors.
Observations are then sampled conditionally from the observation model. In fitting,
observations update the prior assumptions to obtain posterior distributions. The
fitted observation-parameter posterior belongs to the
{class}`~latents.gfa.GFAModel`. The training-data latent posterior belongs to the
{class}`~latents.gfa.fitting.result.GFAFitResult`, because it describes those particular
samples. Calling {meth}`GFAModel.posterior
<latents.gfa.GFAModel.posterior>` infers a new latent posterior for another
observation tensor.

## Three kinds of uncertainty and variation

Several probabilistic quantities appear in a fitted GFA model. They answer different
questions and should not be treated interchangeably.

### Observation-parameter uncertainty

The observation posterior describes uncertainty about the loading matrix, offsets,
automatic relevance determination (ARD) precisions, and observation-noise
precisions. For example, uncertainty in a loading represents uncertainty about how
strongly a latent variable contributes to an observed feature.

{attr}`GFAModel.observation_posterior
<latents.gfa.GFAModel.observation_posterior>` provides this posterior after fitting.
Its {attr}`~latents.observation.gaussian.BayesianGaussianObservationPosterior.mean_parameters`
property collects posterior means into one concrete set of observation parameters.

### Latent-variable uncertainty

A latent posterior describes uncertainty about the latent representation of specific
observations. Its mean gives one latent coordinate for each sample. Its covariance
describes uncertainty around those coordinates. Under the GFA approximation, the
samples have different posterior means but share the same latent covariance.

The training posterior is returned by {meth}`~latents.gfa.GFAModel.fit`. A fitted
model can infer the corresponding {class}`~latents.state.StaticLatentPosterior` for
new observations without changing the stored model.

### Observation noise

Observation noise represents variation that remains after conditioning on latent
variables and observation parameters. It is part of the data-generating model, not
uncertainty about an inferred latent coordinate or loading value.

The noise precision is itself an unknown parameter in GFA. Its posterior therefore
expresses **parameter uncertainty** about the amount of noise. Given a particular
precision value, the observation-noise distribution describes **random variation**
in newly generated observations. These are related but distinct concepts.

## Approximate posterior inference

The exact GFA posterior is not available in a tractable closed form. Latents instead
uses variational inference: it optimizes a structured approximation to the posterior
by maximizing the evidence lower bound (ELBO). Coordinate ascent variational
inference (CAVI) updates one part of that approximation at a time.

The resulting objects are therefore **approximate posteriors**. Their means,
covariances, and samples quantify uncertainty under the chosen approximation and
model assumptions. They should not be interpreted as exact Bayesian posterior
quantities.

## Choosing means, covariances, and samples

After fitting, the appropriate posterior representation depends on the analysis:

- Use a **posterior mean** for a deterministic estimate or prediction.
- Use a **posterior variance or covariance** when an analytic uncertainty summary is
  sufficient.
- Use **posterior samples** to propagate uncertainty through a downstream calculation
  or to visualize the range of plausible values.
- Use **prior samples** to simulate parameters and datasets under stated assumptions.

For example, a fitted model exposes both latent and observation-parameter
uncertainty:

```python
# Posterior over the latent variables for new observations.
latent_posterior = model.posterior(new_observations)
latent_mean = latent_posterior.mean
latent_covariance = latent_posterior.covariance
latent_samples = latent_posterior.sample((100,))

# Posterior over fitted observation-model parameters.
observation_posterior = model.observation_posterior
mean_parameters = observation_posterior.mean_parameters
parameter_samples = observation_posterior.sample((100,))
```

If `new_observations` has shape `(n_samples, observation_dim)`, then `latent_mean`
has shape `(n_samples, latent_dim)`. The leading dimension of size 100 in
`latent_samples` indexes independent posterior draws.

:::{note}
Posterior objects provide both `sample()` and `rsample()`. Both draw from the same
distribution. `sample()` returns values without an automatic differentiation graph,
which is appropriate for most scientific analyses. `rsample()` uses a
reparameterized draw that preserves gradients with respect to the distribution
parameters. The latter is useful when a stochastic downstream objective must be
differentiated.
:::

## Beyond Bayesian models

This terminology describes GFA and other Bayesian models directly. Non-Bayesian
methods may instead estimate parameters without defining posterior distributions over
them. Such methods can still expose concrete fitted parameters and uncertainty
estimates when their statistical formulation supports them, without forcing every
method into a Bayesian interface.

## Further reading

- {doc}`Modeling framework <modeling_framework>` introduces the latent-state and
  observation models that define GFA.
- {ref}`Simulation example <sphx_glr_auto_examples_gfa_plot_1_simulation.py>` follows
  prior sampling through observation generation.
- {ref}`Posterior sampling example
  <sphx_glr_auto_examples_gfa_plot_3_posteriors.py>` compares prior and
  posterior uncertainty.
- {doc}`GFA guide <../methods/gfa/index>` explains the fitted model in more detail.
