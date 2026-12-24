(methods)=

# Methods

Latents is organized around a family of linear probabilistic models.
Each method combines a **state model** that describes the distribution of
latent variables with an **observation model** that describes how those
variables generate measurements.

(available-methods)=
## Implementation status

| Method | NumPy implementation |
| --- | --- |
| {doc}`gfa` | Available |
| {doc}`mdlag` | Placeholder interfaces only |

```{toctree}
:maxdepth: 1
:hidden:

gfa
mdlag
```

## Method family

The comparison below includes related methods beyond those implemented on
the NumPy branch. The rows distinguish how features are grouped. The
columns distinguish how the model treats samples over time.

| Feature groups | Independent samples | Time series |
| --- | --- | --- |
| One | Probabilistic principal component analysis (PPCA) and factor analysis (FA) | Gaussian process factor analysis |
| Two | Probabilistic canonical correlation analysis | Delayed latents across groups |
| Two or more | GFA | mDLAG |

Methods for the same data can differ in their assumptions. For example,
PPCA uses one noise variance for all features. FA generalizes PPCA by
allowing each feature to have its own noise variance. See the
{doc}`mathematical background <../foundations/mathematical_background>`
for how these choices affect the model equations.

## Choosing a method

**Which measurements belong together?**
: If all features form one set, a single-group model can capture their
  common variation. If you recorded several sets of features on the same
  samples, a multi-group model can help distinguish shared variation from
  variation specific to one group.

**Does the order of samples matter?**
: Static models treat samples as independent. If the latent variables
  evolve smoothly over time, a Gaussian process prior can capture the
  dependence between nearby observations.

**How many latent variables does each group need?**
: GFA and mDLAG use automatic relevance determination (ARD) to shrink the
  contributions of latent variables that explain little variation in a
  group. This helps identify which groups each variable contributes to.

:::{tip}
The {doc}`GFA benchmarks </auto_benchmarks/index>` show how dataset size
affects runtime and how well a fit recovers known model parameters.
:::
