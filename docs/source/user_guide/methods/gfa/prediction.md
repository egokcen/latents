(gfa-prediction-uncertainty)=

# Prediction and uncertainty

A fitted group factor analysis (GFA) model can infer latent variables for new samples
or use selected observation groups to predict another group. These operations use the
fitted observation-parameter posterior without changing it.

## Infer latent variables from complete observations

Calling the model returns the posterior latent mean for each new sample. Use
`posterior()` when the corresponding covariance is also needed:

```python
latent_means = model(new_observations)
latent_posterior = model.posterior(new_observations)

print(latent_means.shape)
print(latent_posterior.covariance.shape)
```

Here, `new_observations` contains every observed feature and has shape
`(n_new_samples, observation_dim)`. The latent means have shape
`(n_new_samples, latent_dim)`. The returned posterior belongs to these new samples; it
is not stored on the model.

This workflow differs from fitting. Fitting estimates shared observation-model
parameters from a dataset. New-data inference holds those parameters fixed and
estimates only the latent variables associated with the supplied samples.

## Predict one observation group

Cross-group prediction deliberately withholds a target group. Latents first infers the
latent variables from one or more source groups, then maps their posterior means into
the target observation space. For a fitted two-group model:

```python
from latents.gfa.prediction import predict_group

observation_groups = model.group_layout.split(new_observations)
target_prediction = predict_group(
    (observation_groups[0],),
    model.observation_posterior,
    prediction_group_layout=model.group_layout,
    source_groups=(0,),
    target_group=1,
)
```

In this example, `(observation_groups[0],)` supplies the observations identified by
`source_groups=(0,)`. When using multiple source groups, list their indices in
increasing order and supply the tensors in that order. The target group's
observations need not be available at prediction time. The function returns
the target group's conditional mean, with shape
`(n_new_samples, target_observation_dim)`.

The source groups provide no information about variation unique to the target
group, including its observation noise. Predictions therefore often span a
narrower range than the observed target values.

Dimensionality analysis can classify a latent variable as specific to the target
group even when it has small nonzero loadings in the source groups. Because
prediction uses the fitted loadings directly, that variable can still contribute
to the predicted target observations.

(gfa-leave-group-out)=
## Evaluate leave-group-out prediction

Leave-group-out prediction treats each group as the target in turn and uses every
remaining group as its sources:

```python
from latents.gfa.prediction import predict_leave_group_out, prediction_metrics

predictions = predict_leave_group_out(
    test_observations,
    model.observation_posterior,
    prediction_group_layout=model.group_layout,
)
metrics = prediction_metrics(test_observations, predictions)

print(metrics.r2)
print(metrics.mean_squared_error)
```

The predictions have the same shape and feature order as `test_observations`, but each
group was predicted without using its own values. Whenever possible, evaluate these
predictions on samples that were not used to fit the model. Evaluation on the training
samples can overstate performance.

The coefficient of determination, commonly written $R^2$, compares pooled prediction
error with the observed variation after centering each feature. Values closer to one
indicate more accurate predictions, while values below zero indicate performance worse
than predicting each feature's sample mean. Mean squared error retains the squared
units and scale of the observations, so comparisons across datasets may require
consistent preprocessing.

The {ref}`recovery and prediction benchmark <sphx_glr_auto_benchmarks_gfa_plot_1_recovery.py>`
shows how the fraction of unexplained variance, $1 - R^2$, changes with the
number of training samples and the strength of the signal.

Use
{func}`~latents.gfa.prediction.leave_group_out_predictive_performance` when only the
aggregate metrics are needed. It combines leave-group-out prediction and scoring
without returning the complete prediction tensor.

## Choose prediction groups

Prediction groups need not match the structural groups used to fit GFA. For example, a
model fitted to neural populations could evaluate leave-unit-out prediction by
treating individual recorded units as the prediction groups. The prediction layout
must currently divide the complete fitted observation space into contiguous groups.
Reorder the observation features before fitting if the desired groups are not
contiguous.

Use one `prediction_group_layout` consistently. Its group indices identify both the
source tensors and the target group supplied to `predict_group()`. The
{doc}`grouped-observations guide <../../concepts/grouped_observations>` provides a
concrete example of structural and prediction layouts.

The prediction functions return conditional means rather than samples or uncertainty
intervals. Posterior sampling instead provides draws for analyses that need to
propagate uncertainty.

## Posterior uncertainty and sampling

Posterior means provide convenient point estimates, but they do not describe the
uncertainty retained after fitting. GFA also provides analytic posterior moments and
random draws from its approximate posteriors. Use analytic variances or covariances
when those summaries answer the scientific question directly. Use posterior draws to
visualize plausible values or propagate uncertainty through a downstream calculation.

These quantities describe uncertainty under both the GFA model and its variational
approximation. They are not exact Bayesian posterior quantities. The
{doc}`probabilistic-quantities guide <../../concepts/probabilistic_quantities>` distinguishes
parameter uncertainty, latent-variable uncertainty, and observation noise.

### Sample observation-model parameters

The fitted observation posterior can draw complete parameter sets containing a loading
matrix, automatic relevance determination (ARD) precisions, offsets, and
observation-noise precisions:

```python
import torch

n_draws = 1_000
parameter_generator = torch.Generator(device=model.device).manual_seed(42)
parameter_draws = model.observation_posterior.sample(
    (n_draws,),
    generator=parameter_generator,
)

print(parameter_draws.params.loading.shape)
print(parameter_draws.ard.shape)
```

The loading tensor has shape `(n_draws, observation_dim, latent_dim)`, while the ARD
tensor has shape `(n_draws, n_groups, latent_dim)`. The accompanying
`parameter_draws.params.offset` and `parameter_draws.params.noise_precision` tensors
have shape `(n_draws, observation_dim)`.

The posterior mean remains preferable when one deterministic parameter set is needed.
It minimizes expected elementwise squared error under the approximate posterior. A
distribution of draws instead shows how conclusions vary with the remaining parameter
uncertainty.

Use `model.prior.sample()` to draw from the model's prior. The default prior
is designed for fitting and can generate extremely large loadings and noise
variances. To compare prior and posterior draws, choose a prior that reflects
plausible values for your data and construct the model with
`GFAModel.from_prior()` before fitting.

### Sample inferred latent variables

A latent posterior supports the same sampling pattern:

```python
latent_posterior = model.posterior(new_observations)
latent_generator = torch.Generator(device=model.device).manual_seed(43)
latent_draws = latent_posterior.sample(
    (n_draws,),
    generator=latent_generator,
)

print(latent_draws.shape)
```

For `n_new_samples` observations, `latent_draws` has shape
`(n_draws, n_new_samples, latent_dim)`. Every new sample has its own posterior mean.
GFA treats these samples independently. When every sample contains the same observed
features, the same posterior covariance matrix applies to all of them.

Intervals calculated from these draws summarize latent-variable uncertainty. For
example, the 5th and 95th percentiles form a central 90% posterior interval under the
approximate posterior. Estimated endpoints vary slightly with the number of draws;
use the analytic covariance when only Gaussian uncertainty is needed.

### Understand sample shape and reproducibility

The tuple `(n_draws,)` is the PyTorch `sample_shape`. It adds a leading dimension of
independent draws. It does not change the number of observations represented by a
latent posterior. Multiple leading draw dimensions are also allowed when an analysis
naturally requires them.

An explicit, device-compatible `torch.Generator` makes a random stream
reproducible without changing PyTorch's global generator. Separate generators, as in
the examples above, prevent an added parameter draw from changing every later latent
draw. Exact repetition is expected only within a compatible software and hardware
environment. See the {doc}`reproducibility guide <../../concepts/reproducibility>` for
broader guidance.

Use `sample()` for ordinary scientific draws that should not retain an automatic
differentiation graph. The corresponding `rsample()` methods use reparameterized draws
that preserve gradients with respect to posterior parameters when a downstream
stochastic objective requires them.

### Interpret draws in a common representation

Posterior intervals and draw distributions are useful only when their coordinates
have a consistent meaning. GFA loading matrices and latent variables remain subject
to sign, ordering, and rotational nonidentifiability. Apply the same alignment to
posterior means and draws before making elementwise comparisons with another fitted
model or known generating values. Subspace summaries can avoid choosing a particular
rotation by comparing the space spanned by the loading columns rather than the columns
themselves. The {ref}`posterior sampling example
<sphx_glr_auto_examples_gfa_plot_3_posteriors.py>` demonstrates this approach with a
loading-subspace error.

A posterior that is narrower than its prior indicates that the observations reduced
uncertainty under the fitted model. Posterior contraction does not by itself establish
that the model assumptions are appropriate or that the fitted structure generalizes.
Predictive evaluation and domain-specific checks provide complementary evidence.

Parameter and latent-variable draws do not include a new realization of observation
noise. The lower-level
{func}`~latents.observation.gaussian.sample_observations` function can combine concrete
parameter values and latent variables with a noise draw to generate new observations.
This is the same composition used for synthetic-data simulation. Cross-group
prediction answers a different question: it returns the conditional mean of a target
group without adding a new observation-noise draw.
