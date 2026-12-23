(architecture)=

# Package architecture

The NumPy implementation separates the statistical components of a model
from the algorithms that fit it. For example, two methods can use the same
Gaussian observation model while estimating its parameters differently.
This guide uses {doc}`Group Factor Analysis (GFA) </user_guide/methods/gfa>`
to show which parts of the package a new method can reuse.

## Package structure

```text
src/latents/
├── data.py       # Grouped data
├── observation/  # Observation model
├── state/        # Latent variables
├── gfa/          # GFA workflows
├── mdlag/        # Placeholders
├── plotting/     # Visualizations
├── base.py       # Array containers
├── tracking.py   # Fit diagnostics
├── callbacks.py  # Fit events
└── _internal/    # Private helpers
```

## Method subpackages

The {doc}`GFA package </reference/models/gfa/index>` is a working example of
how to organize a method. The modules in `mdlag/` sketch a similar structure
for Delayed Latents Across Multiple Groups (mDLAG). Fitting and inference
for that method are unimplemented.

| GFA module | Responsibility |
| --- | --- |
| `config.py` | Define and validate the fitting and simulation settings. |
| `model.py` | Provide the user-facing model and manage its fitted state. |
| `inference.py` | Initialize and update posteriors, evaluate the objective, and check convergence. |
| `tracking.py` | Define fit history, status flags, and the context passed to callbacks. Save and restore fit state. |
| `simulation.py` | Sample parameters, latent variables, and observations. Save and load simulations. |
| `analysis.py` | Evaluate how well the other groups predict a held-out group. |

For a {py:class}`~latents.gfa.model.GFAModel` instance, `model.fit(Y)`
delegates the numerical work to {py:func}`~latents.gfa.inference.fit`.
The model stores the returned observation and latent posteriors, tracker,
and flags. With the default `save_x=False`, fitting clears the training
latent arrays before returning. Calling `model.infer_latents(Y_new)` returns
a separate posterior for new observations.

GFA uses variational inference. When `save_fit_progress=True`,
`model.tracker.lb` records the evidence lower bound (ELBO) at each iteration.
Other methods may optimize a different objective.

## Data containers

For an {py:class}`~latents.data.ObsStatic` instance `Y`, each column of
`Y.data` represents one sample. The array has shape `(y_dim, n_samples)`.
Its rows stack the observed dimensions of all groups. Each entry of
`Y.dims` gives the number of rows in one group.

For example, with `Y.dims = np.array([2, 3])`, `Y.get_groups()` returns views
of the first two and last three rows. A single group with five observed
dimensions uses `np.array([5])` and the same array layout.

## Observation model

Choose a representation in `observation/` based on what is known about the
loading matrix `C`, mean offset `d`, and noise precisions `phi` (inverse
variances).

- **Priors.** `ObsParamsPrior` draws parameters using either scalar
  hyperparameters (`ObsParamsHyperPrior`) or settings that can vary by
  group and latent dimension (`ObsParamsHyperPriorStructured`).
- **Posterior distributions.** GFA uses
  {py:class}`~latents.observation.posteriors.ObsParamsPosterior` to store
  distributions over the observation parameters, including the precisions
  `alpha` used for automatic relevance determination (ARD).
- **Concrete values.** {py:class}`~latents.observation.realizations.ObsParamsRealization`
  holds a prior sample, a posterior sample, or posterior means, including
  `alpha`. {py:class}`~latents.observation.realizations.ObsParamsPoint` holds
  point estimates of `C`, `d`, and `phi` without ARD parameters.

## State model

The `state/` package describes the latent variables. `LatentsPriorStatic`
draws independent standard normal values. `LatentsRealization` holds concrete
values of shape `(x_dim, n_samples)`.

{py:class}`~latents.state.posteriors.LatentsPosteriorStatic` stores a mean
for each sample and a covariance shared across samples. Its `compute_moment()`
method sums the posterior second moments across samples. A method can use
this posterior even when it estimates the observation parameters as fixed
values.

### Time series placeholders

`ObsTimeSeries`, `LatentsPosteriorTimeSeries`, and `LatentsPosteriorDelayed`
raise `NotImplementedError` on construction. The Gaussian process prior
`LatentsPriorGP` can be constructed, but its `sample()` method also raises
`NotImplementedError`.

## Internal utilities

Look in `_internal/` for shared implementation details. For example,
`numerics.py` provides `stability_floor()` and `validate_tolerance()`,
`logging.py` defines fit events, and `serialization.py` provides
`save_tensors()` to handle non-contiguous arrays when saving a model or
simulation.

## Extending Latents

Start by identifying which variables the method treats as random and which
parameters it estimates directly. Match those choices to the observation
and state containers above. Keep fitting rules and diagnostics specific to
the method in its own subpackage.

(example-factor-analysis)=
### Example of single-group factor analysis

Consider how single-group factor analysis (FA) with maximum likelihood
estimation would fit into Latents. The NumPy branch does not yet implement FA.

Suppose a fit produced the following point estimates for three observed
dimensions and one latent dimension. The existing
{py:func}`~latents.gfa.simulation.sample_observations` function can generate
new observations from those estimates. It uses the loading matrix, offset,
and noise precisions, so it does not need the ARD parameters used to fit GFA.

```python
import numpy as np

from latents.gfa.simulation import sample_observations
from latents.observation import ObsParamsPoint
from latents.state import LatentsPriorStatic

params = ObsParamsPoint(
    C=np.array([[1.0], [0.5], [-0.5]]),
    d=np.zeros(3),
    phi=np.array([4.0, 2.0, 1.0]),
    y_dims=np.array([3]),
    x_dim=1,
)
rng = np.random.default_rng(0)
X = LatentsPriorStatic().sample(x_dim=params.x_dim, n_samples=10, rng=rng)
Y = sample_observations(X, params, rng)
```

The result is an `ObsStatic` instance with one group and `Y.data.shape == (3, 10)`.
The sampler currently lives in `gfa/simulation.py`. If several methods need
the same calculation, consider moving the common operation to `observation/`
while preserving the existing GFA import.

An FA implementation would still need to make several method-specific choices.

- **Fitting.** An expectation-maximization (EM) algorithm could store the
  conditional distribution of the latent variables in `LatentsPosteriorStatic`.
  Its maximization step would update the point estimates in `ObsParamsPoint`.
  GFA's updates account for uncertainty in the loadings, so omitting the ARD
  update alone would not produce an FA solver.
- **Diagnostics.** For exact EM, an FA tracker could record the observed-data
  log likelihood. Label the quantity consistently in the tracker, convergence
  checks, and plots.
- **Callbacks.** Check which fields each callback reads from the fit context.
  For example, `ProgressCallback` reads `ctx.obs_posterior.x_dim`. A method
  that stores point estimates needs a way to supply the latent dimensionality
  before it can reuse that callback.

See {doc}`testing and scientific validation <testing>` for ways to check
individual updates and complete fits, and the {doc}`documentation guide <documentation>`
for documenting a new public interface.
