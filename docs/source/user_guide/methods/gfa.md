(gfa-method)=

# Group factor analysis (GFA)

Group factor analysis is a Bayesian dimensionality reduction method for
multi-group data. It automatically determines:

1. How many latent dimensions describe the data
2. Which groups each latent dimension involves

## Model specification

GFA uses a static state model with Bayesian observation parameters.

**State model.** Latent variables are independent across samples:

$$p(\mathbf{X}) = \prod_{n=1}^{N} \mathcal{N}(\mathbf{x}_n \mid \mathbf{0}, \mathbf{I})$$

**Observation model.** Each group $m$ has its own loading matrix and noise:

$$\mathbf{y}^{(m)} = \mathbf{C}^{(m)} \mathbf{x} + \mathbf{d}^{(m)} + \boldsymbol{\epsilon}^{(m)}$$

where $\boldsymbol{\epsilon}^{(m)} \sim \mathcal{N}(\mathbf{0}, \text{diag}(\boldsymbol{\phi}^{(m)})^{-1})$.
The diagonal noise covariance (anisotropic noise) encourages latent variables
to explain shared variance among observed dimensions.

## Automatic relevance determination

GFA uses automatic relevance determination (ARD) priors to estimate how
many latent dimensions contribute to each group.
Each loading column has a precision parameter $\alpha_j^{(m)}$ with a Gamma
prior. During inference:

- If latent $j$ is **needed** for group $m$: $\alpha_j^{(m)}$ stays small,
  allowing non-zero loadings
- If latent $j$ is **not needed**: $\alpha_j^{(m)}$ grows large, shrinking
  the loading column toward zero

You can initialize the model with more latent dimensions than expected
(`x_dim_init`). During fitting, GFA can prune dimensions that contribute
little to any group.

## Inference

GFA uses mean-field variational inference to maximize the evidence lower
bound (ELBO). The solver monitors changes in the ELBO to check convergence.
The example below uses an {py:class}`~latents.data.ObsStatic` instance
`Y`, such as the observations from the {doc}`quickstart </getting_started/index>`.

```python
from latents.callbacks import ProgressCallback
from latents.gfa import GFAFitConfig, GFAModel

model = GFAModel(config=GFAFitConfig(x_dim_init=10, random_seed=0))
model.fit(Y, callbacks=[ProgressCallback()])

# Check convergence
model.tracker.plot_lb()
print(f"Retained dimensions: {model.obs_posterior.x_dim}")
```

See {ref}`sphx_glr_auto_examples_gfa_plot_2_fitting.py` for a complete example.

## Interpreting results

### Variance explained

The fraction of shared variance explained by latent $j$ in group $m$ is:

$$\nu_j^{(m)} = \frac{\langle\alpha_j^{(m)}\rangle^{-1}}{\sum_k \langle\alpha_k^{(m)}\rangle^{-1}}$$

By default, a latent variable is significant in a group if it explains
more than 2% of the group's shared variance and the group's signal-to-noise
ratio exceeds 0.001. You can adjust both thresholds in `compute_dimensionalities`.

```python
import matplotlib.pyplot as plt

from latents.plotting import plot_dimensionalities, plot_var_exp

num_dim, sig_dims, var_exp, dim_types = model.obs_posterior.compute_dimensionalities(
    cutoff_shared_var=0.02,
    cutoff_snr=0.001,
)

plt.figure()
plot_dimensionalities(num_dim, dim_types)

plt.figure(figsize=(6, 3 * len(Y.dims)))
plot_var_exp(var_exp, dim_types)
plt.show()
```

### Leave-group-out prediction

Leave-group-out prediction measures how well GFA captures cross-group
interactions. For each group, predict its activity using only the remaining
groups. The leave-group-out $R^2$ quantifies prediction accuracy:

- $R^2_{\text{lgo}} = 1$: perfect prediction
- $R^2_{\text{lgo}} < 0$: worse than predicting the mean

```python
from latents.gfa.analysis import predictive_performance

# Evaluate on held-out test data (Y_test is an ObsStatic instance)
R2, MSE = predictive_performance(Y_test, model.obs_posterior)
print(f"Leave-group-out R²: {R2:.3f}")
```

:::{seealso}
- {ref}`sphx_glr_auto_examples_gfa_plot_2_fitting.py`
- {ref}`sphx_glr_auto_examples_gfa_plot_3_posteriors.py`
:::

## References

Latents implements GFA with anisotropic observation noise:

> Gokcen, E., Jasper, A. I., Xu, A., Kohn, A., Machens, C. K. & Yu, B. M.
> Uncovering motifs of concurrent signaling across multiple neuronal
> populations. *Advances in Neural Information Processing Systems* **36**,
> 34711-34722 (2023).
> [Paper link](https://neurips.cc/virtual/2023/poster/70171)

The original GFA formulation with isotropic noise:

> Klami, A., Virtanen, S., Leppäaho, E. & Kaski, S. Group factor analysis.
> *IEEE Transactions on Neural Networks and Learning Systems* **26**,
> 2136-2147 (2015).
> [DOI: 10.1109/tnnls.2014.2376974](https://doi.org/10.1109/tnnls.2014.2376974)
