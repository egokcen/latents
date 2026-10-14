(getting-started)=

# Getting started

## Installation

Latents requires Python 3.11.5 or later. Install the latest release from the Python
Package Index (PyPI):

```bash
pip install latents
```

For an editable development installation, see the
{doc}`contributing guide </development/contributing>`.

## Fit a group factor analysis model

Group factor analysis (GFA) identifies latent variables that explain variation within
and across related groups of observations. A group might represent a neural
population, a measurement modality, or another related collection of features.

Latents represents static observations as a floating-point PyTorch tensor with shape
`(n_samples, observation_dim)`. Features belonging to the same group occupy
contiguous columns. A {class}`~latents.data.GroupLayout` records those group
boundaries and can attach readable names:

```python
import torch

from latents.data import GroupLayout

group_layout = GroupLayout(
    (6, 6),
    names=("Group A", "Group B"),
)
```

In a typical analysis, `observations` would be your measured data. Expand the block
below to generate a complete example dataset instead.

:::{dropdown} Generate example observations

The example contains one latent variable shared by both groups and one variable
specific to each group.

```python
generator = torch.Generator().manual_seed(4)
n_training_samples = 200
n_new_samples = 20
latent_dim = 3

latent_variables = torch.randn(
    n_training_samples + n_new_samples,
    latent_dim,
    dtype=torch.float64,
    generator=generator,
)
loading_mask = torch.tensor(
    [
        [True, True, False],
        [True, False, True],
    ],
)
loading = torch.randn(
    group_layout.dim,
    latent_dim,
    dtype=torch.float64,
    generator=generator,
)
loading = loading * loading_mask.repeat_interleave(
    torch.tensor(group_layout.dims),
    dim=0,
)
noise = 0.3 * torch.randn(
    n_training_samples + n_new_samples,
    group_layout.dim,
    dtype=torch.float64,
    generator=generator,
)
all_observations = latent_variables @ loading.mT + noise
observations, new_observations = all_observations.split(
    (n_training_samples, n_new_samples),
)
```

:::

Construct a model with more candidate latent variables than the expected intrinsic
dimensionality. The default prior uses automatic relevance determination (ARD), which
shrinks loading columns that are not supported by the data.

```python
from latents.gfa import GFAModel

model = GFAModel(
    group_layout,
    latent_dim=5,
    dtype=observations.dtype,
    device=observations.device,
)
fit_result = model.fit(observations, seed=0)

print(fit_result.status.stop_reason)
print(fit_result.status.completed_iterations)
```

The fit result contains the posterior distribution over the training samples' latent
variables, along with convergence history and diagnostic status. The fitted model
retains the posterior distribution over its observation-model parameters.

## Interpret the fitted structure

Dimensionality analysis identifies which latent variables explain a meaningful
fraction of the shared variance within each group:

```python
from latents.gfa.analysis import analyze_dimensionality

dimensionality = analyze_dimensionality(model.observation_posterior)

print(dimensionality.significant_latent_mask)
print(dimensionality.signal_to_noise_ratio)
```

Rows of `significant_latent_mask` correspond to groups and columns correspond to the
model's candidate latent variables. A `True` value means that the latent variable is
significant within that group under the default shared-variance and signal-to-noise
ratio thresholds. Factor models do not assign an intrinsic order or sign to latent
variables, so fitted columns need not match a known generating order directly.

The posterior means for the training samples are available from the fit result:

```python
training_latent_means = fit_result.training_posterior.mean
```

For new observations with the same feature layout, calling the fitted model returns
posterior latent means. The optional example-data block above reserves 20 samples as
`new_observations`; with your own data, supply a tensor with the same observation
columns. Use {meth}`~latents.gfa.GFAModel.posterior` when posterior covariance is also
needed.

```python
new_latent_means = model(new_observations)
new_latent_posterior = model.posterior(new_observations)
```

## Next steps

{ref}`Simulating structured multi-group data <sphx_glr_auto_examples_gfa_plot_1_simulation.py>`
: Design a structured simulation and inspect its known latent structure.

{ref}`Fitting group factor analysis <sphx_glr_auto_examples_gfa_plot_2_fitting.py>`
: Fit an overcomplete model, analyze its dimensionality, and evaluate prediction on
held-out samples.

{ref}`Exploring posterior uncertainty <sphx_glr_auto_examples_gfa_plot_3_posteriors.py>`
: Sample fitted posterior distributions and interpret their uncertainty.

{ref}`Reliable fitting workflows <sphx_glr_auto_examples_gfa_plot_4_production.py>`
: Add progress reporting, checkpoints, continuation, model compaction, and persistence.

{doc}`User guide </user_guide/index>`
: Learn the mathematical foundations and modeling assumptions behind Latents.

{doc}`API reference </reference/index>`
: Look up the complete public interface.
