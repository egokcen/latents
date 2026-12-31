(gfa-method)=

# Group factor analysis (GFA)

Group factor analysis (GFA) is a Bayesian dimensionality-reduction model for data
whose observed features form related groups. It addresses two questions together:

1. How many latent variables are needed to explain structured variation in the data?
2. Which observation groups does each latent variable involve?

The second question distinguishes GFA from ordinary factor analysis. A latent
variable can describe variation within one group, coordinated variation across a
subset of groups, or variation shared by every group.

## Scientific questions and suitable data

GFA is useful when every sample contains aligned measurements from several groups and
the scientific question concerns both shared and group-specific structure. A group
might represent a neural population, measurement modality, experimental view, sensor
array, or another meaningful collection of observed features.

For example, consider three groups measured for the same samples:

| Latent-variable type | Group A | Group B | Group C | Interpretation |
| --- | --- | --- | --- | --- |
| Shared across all groups | Active | Active | Active | Coordinated variation across the complete dataset. |
| Shared across a subset | Active | Active | Inactive | Coordinated variation specific to Groups A and B. |
| Group-specific | Inactive | Inactive | Active | Structured variation found only within Group C. |

An active entry means that the corresponding groupwise loading column has meaningful
magnitude. GFA learns these patterns from data rather than requiring them to be
specified in advance.

The samples themselves are static: GFA does not model temporal order or dependence
between rows of the observation tensor. The {doc}`grouped-observations guide
<../../concepts/grouped_observations>` explains how aligned samples and groups are
represented in PyTorch.

## Assumptions and limitations

GFA is most appropriate when the following assumptions provide a useful
approximation:

- Every row contains aligned observations from all structural groups.
- A linear latent representation captures the structured relationships of interest.
- Samples are independent under the latent-state model.
- Observation noise is Gaussian and conditionally independent across observed
  features after accounting for the latent variables.
- Each observed feature may have its own noise variance. This is sometimes called
  **anisotropic noise**.

Latents estimates an approximate Bayesian posterior rather than the exact posterior.
The fitted uncertainty therefore depends on both the model assumptions and the
variational approximation. See {doc}`Probabilistic quantities and uncertainty
<../../concepts/probabilistic_quantities>` for guidance on interpreting these outputs.

Like other factor models, GFA does not identify a unique set of latent axes. Latent
variables may be reordered or sign-flipped without changing the model. Variables with
the same group-relevance pattern may also retain some rotational freedom within their
shared subspace. Interpretation should therefore emphasize recovered subspaces,
group-membership patterns, and variance contributions rather than raw column
identities. Direct comparisons between fitted solutions may require permutation,
sign, or subspace alignment.

## Generative model

GFA uses one latent vector for each sample:

$$
\mathbf{x}_n \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_K),
$$

where $n$ indexes samples and $K$ is the candidate latent dimensionality. Every
observation group uses the same $\mathbf{x}_n$, but has its own loading matrix, offset,
and noise precisions:

$$
\mathbf{y}^{(m)}_n
= \mathbf{C}^{(m)}\mathbf{x}_n
+ \mathbf{d}^{(m)}
+ \boldsymbol{\epsilon}^{(m)}_n,
$$

$$
\boldsymbol{\epsilon}^{(m)}_n
\sim \mathcal{N}\!\left(
    \mathbf{0},
    \operatorname{diag}(\boldsymbol{\phi}^{(m)})^{-1}
\right),
$$

where $m$ indexes groups. The columns of $\mathbf{C}^{(m)}$ determine how strongly
each latent variable appears in group $m$. The positive vector
$\boldsymbol{\phi}^{(m)}$ contains feature-specific noise precisions, so
$1 / \phi_i^{(m)}$ is the observation-noise variance of feature $i$ in that group.

The {doc}`modeling-framework guide <../../concepts/modeling_framework>` develops the
state and observation models in more detail. GFA adds a groupwise sparsity mechanism
to this linear-Gaussian foundation.

## Automatic relevance determination

GFA uses automatic relevance determination (ARD) to shrink loading columns that are
not supported by the data. Each combination of group $m$ and latent variable $j$ has
its own positive precision $\alpha_j^{(m)}$:

$$
\alpha_j^{(m)}
\sim \operatorname{Gamma}\!\left(
    a_{\alpha,j}^{(m)},
    b_{\alpha,j}^{(m)}
\right),
$$

$$
\mathbf{c}_j^{(m)} \mid \alpha_j^{(m)}
\sim \mathcal{N}\!\left(
    \mathbf{0},
    \left(\alpha_j^{(m)}\right)^{-1}\mathbf{I}_{D_m}
\right),
$$

where $a_{\alpha,j}^{(m)}$ and $b_{\alpha,j}^{(m)}$ are the Gamma shape and rate,
$D_m$ is the number of observed features in group $m$, and
$\mathbf{c}_j^{(m)}$ is loading column $j$ within that group. A larger ARD precision
concentrates the column more strongly around zero. A smaller precision allows the
loading column to retain more energy. Because every group has its own ARD precision
for each latent variable, one variable can remain relevant in any subset of groups.

### Overcomplete fitting and post-fit relevance

In practice, construct GFA with more candidate latent variables than the expected
dimensionality. ARD can then shrink unsupported loading columns while retaining those
needed to explain the observations.

Fitting retains the candidate dimensionality; it does not delete loading columns
during coordinate ascent variational inference (CAVI). Post-fit dimensionality
analysis instead classifies relevance from loading-column energy. By default, the
analysis includes posterior loading uncertainty and requires both a sufficient share
of groupwise shared variance and a minimum group signal-to-noise ratio. This avoids
declaring many relatively equal but negligible loading columns significant in a
nearly noise-only group.

Classifying a loading block as insignificant does not set it exactly to zero.
Optional model compaction removes an entire latent variable only when it is
insignificant in every group. It leaves the loading blocks of retained variables
unchanged.

## Continue through the GFA workflow

The remaining pages follow the main stages of a GFA analysis. Begin with fitting and
interpretation when working with observed data. The prediction guide covers new-data
inference and posterior uncertainty. The simulation guide develops controlled data
generation and reproducible synthetic experiments.

```{toctree}
:maxdepth: 1

Fitting and interpretation <fitting>
Prediction and uncertainty <prediction>
Simulation and reproducibility <simulation>
```

## References

Latents implements GFA with feature-specific observation noise:

> Gokcen, E., Jasper, A. I., Xu, A., Kohn, A., Machens, C. K. & Yu, B. M.
> Uncovering motifs of concurrent signaling across multiple neuronal populations.
> *Advances in Neural Information Processing Systems* **36**, 34711–34722 (2023).
> [Paper link](https://neurips.cc/virtual/2023/poster/70171)

The original GFA formulation used one observation-noise variance per group:

> Klami, A., Virtanen, S., Leppäaho, E. & Kaski, S. Group factor analysis.
> *IEEE Transactions on Neural Networks and Learning Systems* **26**, 2136–2147
> (2015). [DOI: 10.1109/TNNLS.2014.2376974](https://doi.org/10.1109/TNNLS.2014.2376974)
