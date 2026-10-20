(mathematical-background)=
(modeling-framework)=

# Modeling framework

Latent-variable models explain variation in many observed features through a smaller
set of unobserved variables. The latent variables capture structured variation, while
the observation model accounts for how that structure appears in measured data and
for variation not explained by the latent representation.

Latents currently implements group factor analysis (GFA), but its modeling framework
separates two concepts that can support different model families:

1. The **latent-state model** describes the distribution of the latent variables.
2. The **observation model** describes the distribution of observations given the
   latent variables.

## A generative model

A generative model specifies a probability distribution for how unobserved quantities
produce observed data. For a latent-variable model, the latent-state model first
defines the latent variables. The observation model then combines them with its
parameters to produce observations.

::::{div} mermaid-md
```{mermaid}
flowchart LR
    S["State model p(x)"] --> X["Latent variables x"]
    X --> O["Observation model p(y | x)"]
    P["Observation parameters"] --> O
    O --> Y["Observations y"]
```
::::

This direction describes both the probability model and simulation from it. Inference
addresses the reverse scientific problem: given observations, what can be learned
about the latent variables and unknown model parameters?

## Static latent variables

GFA models each sample's latent variables as an independent draw from a standard
multivariate Gaussian distribution:

$$
\mathbf{x}_n \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_K),
$$

where $n$ indexes samples and $K$ is the latent dimensionality. The identity covariance
sets the latent scale and assumes no prior correlation among latent dimensions.

This static latent-state model does not represent an ordering or temporal relationship
among samples. A time-series model can retain a related observation model while
replacing the independent latent-state model with a temporally coupled distribution.

## Linear-Gaussian observations

GFA uses a linear-Gaussian observation model:

$$
\mathbf{y}_n
= \mathbf{C}\mathbf{x}_n
+ \mathbf{d}
+ \boldsymbol{\epsilon}_n,
$$

where

- $\mathbf{y}_n$ is the observed feature vector for sample $n$;
- $\mathbf{C}$ is the loading matrix that maps latent variables into observation
  space;
- $\mathbf{d}$ is an observation offset;
- $\boldsymbol{\epsilon}_n$ is observation noise.

The noise distribution is

$$
\boldsymbol{\epsilon}_n
\sim \mathcal{N}\!\left(
    \mathbf{0},
    \operatorname{diag}(\boldsymbol{\phi})^{-1}
\right),
$$

where each positive entry of $\boldsymbol{\phi}$ is the noise precision for one
observed feature. Equivalently, $\phi_i^{-1}$ is that feature's private noise variance.
The diagonal covariance allows different noise levels across features while treating
their residual noise as conditionally independent after accounting for the latent
variables.

## Multi-group observations

GFA partitions the observed features into groups. Every group has its own loading
matrix, offset, and noise precision:

$$
\mathbf{y}^{(m)}_n
= \mathbf{C}^{(m)}\mathbf{x}_n
+ \mathbf{d}^{(m)}
+ \boldsymbol{\epsilon}^{(m)}_n,
$$

where $m$ indexes groups. The same $\mathbf{x}_n$ appears in every group. A latent
variable can therefore explain variation within one group or coordinated variation
across several groups, depending on which groupwise loading columns have meaningful
magnitude.

The groupwise vectors and matrices form contiguous blocks of the complete observation
vector and loading matrix. See {doc}`Grouped observations and tensor conventions
<grouped_observations>` for the corresponding PyTorch representation.

## From generation to inference

Simulation draws model parameters and latent variables from their priors, then draws
observations from the observation model. Fitting begins with observed data and
estimates approximate posterior distributions over the unknown observation parameters
and latent variables.

The two fitted posteriors have different scopes. The observation-parameter posterior
describes the fitted model and is retained by {class}`~latents.gfa.GFAModel`. The
latent posterior is specific to the samples used for inference. Fitting returns the
training-data latent posterior, while a fitted model can infer a new latent posterior
for new observations. See {doc}`Probabilistic quantities and uncertainty
<probabilistic_quantities>` for guidance on interpreting posterior means,
covariances, and samples.

The {doc}`GFA guide <../methods/gfa/index>` explains GFA's priors, automatic relevance
determination, variational inference, and interpretation in detail.

## Mathematical notation and tensor shapes

For $N$ samples, $D$ observed features, and $K$ latent variables, the matrix form of
the observation model is

$$
\mathbf{Y}
= \mathbf{X}\mathbf{C}^{\mathsf{T}}
+ \mathbf{1}\mathbf{d}^{\mathsf{T}}
+ \mathbf{E}.
$$

The mathematical notation maps directly to feature-last PyTorch tensors:

| Quantity | Meaning | PyTorch shape |
| --- | --- | --- |
| $\mathbf{Y}$ | Observations | `(n_samples, observation_dim)` |
| $\mathbf{X}$ | Latent variables | `(n_samples, latent_dim)` |
| $\mathbf{C}$ | Loading matrix | `(observation_dim, latent_dim)` |
| $\mathbf{d}$ | Observation offset | `(observation_dim,)` |
| $\boldsymbol{\phi}$ | Observation-noise precision | `(observation_dim,)` |

Here, `n_samples` corresponds to $N$, `observation_dim` to $D$, and `latent_dim` to
$K$.

## Further reading

- {doc}`Grouped observations and tensor conventions <grouped_observations>` explains
  the data representation in more detail.
- {ref}`Simulation example <sphx_glr_auto_examples_gfa_plot_1_simulation.py>` follows
  the generative direction from priors to observations.
- {ref}`Fitting example <sphx_glr_auto_examples_gfa_plot_2_fitting.py>` follows the
  inference direction from observations to fitted posteriors.
