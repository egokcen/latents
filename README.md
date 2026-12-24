<h1 align="center">
  <a href="https://latents.readthedocs.io/numpy/">
    <img src="docs/source/_static/latents-github-banner.svg" alt="Latents">
  </a>
</h1>

<div align="center">

[![Python 3.11.5 or later](https://img.shields.io/badge/python-3.11.5%2B-blue.svg)](#installation)
[![MIT license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![NumPy continuous integration](https://github.com/egokcen/latents/actions/workflows/ci.yml/badge.svg?branch=dev%2Fnumpy)](https://github.com/egokcen/latents/actions/workflows/ci.yml?query=branch%3Adev%2Fnumpy)
[![NumPy documentation](https://app.readthedocs.org/projects/latents/badge/?version=numpy)](https://latents.readthedocs.io/numpy/)

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](CODE_OF_CONDUCT.md)

</div>

## Latents: latent variable modeling and dimensionality reduction

> [!IMPORTANT]
> **NumPy development and reference branch**
>
> The `dev/numpy` branch supports continued development of linear probabilistic
> methods in NumPy and serves as a reference for future methodological work.
> The primary development direction for Latents is PyTorch. No further NumPy
> package releases are currently planned.

Latents is a Python library for latent variable modeling and dimensionality
reduction. Its NumPy implementation supports **Group Factor Analysis (GFA)**,
a Bayesian method for identifying variation shared across groups of features
and variation specific to individual groups.

You can simulate observations, fit a GFA model, infer latent variables for
new samples, and predict one group from the others. The interfaces for
Delayed Latents Across Multiple Groups (mDLAG) are placeholders.

## Installation

The NumPy branch requires Python 3.11.5 or later. With Git installed, run
the following command in a fresh virtual environment.

```sh
python -m pip install "latents @ git+https://github.com/egokcen/latents.git@dev/numpy"
```

For a specific revision, replace `dev/numpy` after the final `@` with the
full Git commit hash. See how to [record the revision and dependencies][record-version]
used in an analysis.

To work on Latents itself, follow the [development workflow](https://latents.readthedocs.io/numpy/development/workflow.html).
For the published release on the [Python Package Index (PyPI)](https://pypi.org/project/latents/),
use `python -m pip install latents` and the [stable documentation](https://latents.readthedocs.io/stable/).

## Quickstart

Which sources of variation do two groups of measurements have in common?
Here we generate 200 samples with one latent variable shared by both groups
and a second that affects only group B. We start the fit with four candidate
latent variables and let GFA prune unused dimensions.

```python
import numpy as np

from latents.data import ObsStatic
from latents.gfa import GFAFitConfig, GFAModel

rng = np.random.default_rng(0)
shared, only_b = rng.standard_normal((2, 200))

# Each row is a feature and each column is a sample.
group_a = np.array([shared, 0.8 * shared, -0.6 * shared])
group_b = np.array([shared + only_b, shared - only_b, 0.5 * only_b])
data = np.vstack([group_a, group_b])
data += rng.normal(scale=0.3, size=data.shape)

Y = ObsStatic(data=data, dims=np.array([3, 3]))
model = GFAModel(config=GFAFitConfig(x_dim_init=4, random_seed=0))
model.fit(Y)

_, active, _, _ = model.obs_posterior.compute_dimensionalities()
print(active.astype(int))
```

With these seeds, the fit retains two latent variables.

```text
[[1 0]
 [1 1]]
```

Rows correspond to groups A and B. Each column represents a retained latent
variable. A `1` indicates that the variable is active in that group. The first
column shows the shared variable and the second shows the variable specific
to group B. Equivalent fits can return the columns in a different order.

For your own data, stack each group's features in rows, with samples in the
same order across groups. Set `dims` to the number of rows in each group.

## Documentation

The [NumPy documentation](https://latents.readthedocs.io/numpy/) tracks
`dev/numpy`.

- Read the [GFA guide][gfa-guide] to understand the model assumptions
  and interpret a fit.
- Explore the [examples gallery][examples] for complete simulation,
  fitting, and analysis workflows.
- Consult the [API reference][api] for classes, functions, and array shapes.

To preview changes in your checkout,
[build the documentation locally](docs/source/development/documentation.md#build-and-review).

[record-version]: https://latents.readthedocs.io/numpy/getting_started/index.html#record-the-version-used-in-an-analysis
[gfa-guide]: https://latents.readthedocs.io/numpy/user_guide/methods/gfa.html
[examples]: https://latents.readthedocs.io/numpy/auto_examples/index.html
[api]: https://latents.readthedocs.io/numpy/reference/index.html

## Contributing

For NumPy contributions, target `dev/numpy`. See the
[contributing guide](CONTRIBUTING.md) for setup and review guidance.

## Code of conduct

Please follow the [Latents Code of Conduct](CODE_OF_CONDUCT.md).

## License

[MIT license](LICENSE)
