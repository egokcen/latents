<h1 align="center">
  <a href="https://latents.readthedocs.io">
    <img src="https://raw.githubusercontent.com/egokcen/latents/main/docs/source/_static/latents-github-banner.svg" alt="Latents logo">
  </a>
</h1>

<div align="center">

[![PyPI Version](https://img.shields.io/pypi/v/latents.svg)](https://pypi.org/project/latents/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://latents.readthedocs.io/latest/user_guide/getting_started.html#installation)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](https://github.com/egokcen/latents/blob/main/LICENSE)

[![CI](https://github.com/egokcen/latents/actions/workflows/ci.yml/badge.svg)](https://github.com/egokcen/latents/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/egokcen/latents/branch/main/graph/badge.svg)](https://codecov.io/gh/egokcen/latents)
[![Documentation](https://readthedocs.org/projects/latents/badge/?version=latest)](https://latents.readthedocs.io)

[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](https://github.com/egokcen/latents/blob/main/CODE_OF_CONDUCT.md)

</div>

## Latents: latent variable modeling and dimensionality reduction

> [!WARNING]
> Latents is in an early stage of development and is not yet stable.
> The API is subject to frequent change.

Latents provides PyTorch tools to discover, interpret, and simulate low-dimensional
structure in data with linear probabilistic models.

The current public model is group factor analysis (GFA), a Bayesian method for
dimensionality reduction that learns variation within and across related groups of
observed features. Latents supports simulation, approximate Bayesian inference,
cross-group prediction, dimensionality analysis, and model persistence through a
consistent PyTorch tensor interface.

## Installation

Latents requires Python 3.11.5 or higher.

```bash
pip install latents
```

## Quick start

The following example generates two related groups of observations. One latent
variable is shared by both groups, while another contributes only to Group B. The GFA
model begins with four candidate latent variables and uses automatic relevance
determination (ARD) to identify the supported structure.

```python
import torch

from latents.data import GroupLayout
from latents.gfa import GFAModel
from latents.gfa.analysis import analyze_dimensionality

generator = torch.Generator().manual_seed(0)
group_layout = GroupLayout((3, 3), names=("Group A", "Group B"))

# Generate a small dataset with shared and group-specific structure.
latent_variables = torch.randn(
    200,
    2,
    dtype=torch.float64,
    generator=generator,
)
loading = torch.tensor(
    [
        [1.0, 0.0],
        [0.8, 0.0],
        [-0.6, 0.0],
        [0.9, 0.7],
        [-0.7, 0.5],
        [0.5, -0.8],
    ],
    dtype=torch.float64,
)
observations = latent_variables @ loading.mT
observations += 0.3 * torch.randn(
    observations.shape,
    dtype=observations.dtype,
    generator=generator,
)

# Fit an overcomplete model and summarize the retained structure.
model = GFAModel(
    group_layout,
    latent_dim=4,
    dtype=observations.dtype,
)
fit_result = model.fit(observations, seed=0)
dimensionality = analyze_dimensionality(model.observation_posterior)

print(fit_result.status.stop_reason)
print(dimensionality.significant_latent_mask)
```

With the fixed seeds above, the example prints:

```text
converged
tensor([[False, False, False,  True],
        [False, False,  True,  True]])
```

Rows of `significant_latent_mask` correspond to observation groups, and columns
correspond to the model's candidate latent variables. The final column is active in
both groups, while the preceding column is active only in Group B. These columns
recover the shared and group-specific structure used to generate the observations.
Equivalent fits may assign those roles to different columns or reverse the signs of
the corresponding loadings without changing the model's interpretation.

Here, `GroupLayout((3, 3))` tells the model that the first three observation columns
belong to Group A and the next three belong to Group B. For measured data, replace the
generated `observations` with a floating-point tensor of shape
`(n_samples, observation_dim)`, then set the layout dimensions to the number of
adjacent observation columns in each group.

## Documentation

The [documentation](https://latents.readthedocs.io) provides several paths into the
library:

- [User guide](https://latents.readthedocs.io/latest/user_guide/index.html): begin
  with a first fit, then learn the modeling assumptions and interpretation.
- [Examples](https://latents.readthedocs.io/latest/auto_examples/index.html): follow
  complete workflows for simulation, fitting, posterior uncertainty, and reproducible
  research.
- [API reference](https://latents.readthedocs.io/latest/reference/index.html): look
  up public classes, functions, arguments, and returned values.
- [Developer guide](https://latents.readthedocs.io/latest/development/index.html):
  contribute to or extend the library.

## Contributing

Contributions are welcome. See the
[contributing guide](https://github.com/egokcen/latents/blob/main/CONTRIBUTING.md) to
get started.

## Code of conduct

Please consult the
[code of conduct](https://github.com/egokcen/latents/blob/main/CODE_OF_CONDUCT.md).

## License

Latents is available under the
[Apache License 2.0](https://github.com/egokcen/latents/blob/main/LICENSE).
See [NOTICE](https://github.com/egokcen/latents/blob/main/NOTICE) for third-party
attribution.
