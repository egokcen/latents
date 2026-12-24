(mathematical-background)=

# Mathematical background

The examples below compare linear probabilistic models, including some
outside the NumPy implementation. See the {doc}`methods overview <../methods/index>`
for the implementation status of each documented model.

## The generative model framework

Each method defines two components:

1. **State model** — the distribution over latent variables: $p(\mathbf{x})$
2. **Observation model** — how observations arise from latents: $p(\mathbf{y} \mid \mathbf{x})$

A specific method is a *composition* of choices for each component. The package
architecture mirrors this structure: shared building blocks are organized by
model component, and each method assembles the blocks it needs.

::::{div} mermaid-sm
```{mermaid}
flowchart LR
    subgraph Latents
        X(("x"))
    end
    subgraph Observations
        Y(("y"))
    end
    X --> Y
```
::::

## Axes of variation

Four orthogonal axes distinguish methods within the family:

| Axis | Options | Affects |
|------|---------|---------|
| Temporal structure | Static ↔ Time series | State model |
| Number of groups | 1 → 2 → N | Observation model |
| Noise structure | Isotropic ↔ Anisotropic | Observation model |
| Inference approach | Point estimates ↔ Bayesian | Parameter treatment |

### Temporal structure

**Static methods** such as group factor analysis (GFA) assume independent
latent variables across samples. In GFA, each sample has a standard normal
prior over its latent variables.

$$p(\mathbf{x}) = \prod_{n=1}^{N} \mathcal{N}(\mathbf{x}_n \mid \mathbf{0}, \mathbf{I})$$

**Time series methods** model temporal dependencies. For example, Gaussian
process factor analysis places a Gaussian process prior over each latent
dimension to capture smooth temporal dynamics.

### Number of groups

Single-group methods model one set of observations. Multi-group methods model
multiple observation sets that share latent structure—for example, simultaneous
recordings from different brain regions.

In GFA, each group $m$ has its own loading matrix $\mathbf{C}^{(m)}$ and
noise parameters. All groups share the same latent vector $\mathbf{x}$,
but a given latent variable can contribute to only a subset of the groups.

### Noise structure

The observation model typically takes the form:

$$\mathbf{y} = \mathbf{C}\mathbf{x} + \mathbf{d} + \boldsymbol{\epsilon}$$

where $\boldsymbol{\epsilon}$ is Gaussian noise.

- **Isotropic** noise in probabilistic principal component analysis (PPCA)
  has covariance $\text{Cov}(\boldsymbol{\epsilon}) = \sigma^2 \mathbf{I}$.
- **Anisotropic** noise in factor analysis (FA) has diagonal covariance
  $\text{Cov}(\boldsymbol{\epsilon}) = \text{diag}(\phi_1^{-1}, \ldots, \phi_D^{-1})$.

Anisotropic noise allows a separate precision $\phi_i$ for each observed
dimension.

### Inference approach

**Non-Bayesian approaches** estimate a single value for each observation
model parameter. For example, one can fit PPCA and FA by maximum likelihood
using the expectation-maximization algorithm.

**Bayesian approaches** place priors over parameters and infer posterior
distributions. GFA uses automatic relevance determination priors on the
loading matrix columns to shrink the contributions of unnecessary latent
dimensions.

## Further reading

- {doc}`../methods/index` — method family overview and how to choose
- {doc}`philosophy` — how this framework maps to code
