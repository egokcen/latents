(getting-started)=

# Getting started

This guide covers the NumPy implementation of Latents on `dev/numpy`.
The quickstart shows how to simulate two groups of measurements and
identify which sources of variation they share.

## Installation

The NumPy branch requires Python 3.11.5 or later. With Git installed, run
the following command in a fresh virtual environment.

```sh
python -m pip install "latents @ git+https://github.com/egokcen/latents.git@dev/numpy"
```

If you plan to contribute, follow the {doc}`development workflow </development/workflow>`
to clone the branch and install the development tools.

For the published release on the [Python Package Index (PyPI)](https://pypi.org/project/latents/),
use `python -m pip install latents` and the [stable documentation](https://latents.readthedocs.io/stable/).
The released version can differ from the NumPy branch.

### Record the version used in an analysis

The branch changes as contributions land. To install a specific revision,
replace `dev/numpy` after the final `@` in the installation command with the
full Git commit hash.

If you installed from the branch, run these commands in your analysis
environment to see the Python version, the exact Latents commit, and the
installed package versions.

```sh
python --version
python -m pip freeze
```

The `latents` line ends with the commit hash. To install the same revision
later, copy the entire line between the quotes in the installation command.
To reinstall all the recorded packages, save the output of `python -m pip freeze`
in `requirements.txt` and run `python -m pip install -r requirements.txt` in
a fresh environment with the same Python version.

## Quickstart

We will simulate 200 samples from a Group Factor Analysis (GFA) model.
Each sample has eight features in group A and eight in group B. Three
latent variables generate the signal. One affects both groups, one affects
only A, and one affects only B. Can we recover that pattern from the
observations alone?

### Simulate observations

Each row of `sparsity_pattern` represents a group and each column represents
a latent variable. An entry of `np.inf` forces the corresponding loadings
to zero, excluding that variable from the group.

```python
import numpy as np

from latents.gfa import GFAFitConfig, GFAModel
from latents.gfa.config import GFASimConfig
from latents.gfa.simulation import simulate
from latents.observation import ObsParamsHyperPriorStructured

sparsity_pattern = np.array(
    [
        [1, 1, np.inf],  # Group A
        [1, np.inf, 1],  # Group B
    ]
)

# Keep the loading precisions near one for active variables.
hyperprior = ObsParamsHyperPriorStructured(
    a_alpha=100 * sparsity_pattern,
    b_alpha=100 * np.ones_like(sparsity_pattern),
)

sim_config = GFASimConfig(
    y_dims=np.array([8, 8]),
    x_dim=3,
    n_samples=200,
    random_seed=42,
)

result = simulate(sim_config, hyperprior)
Y = result.observations
```

The simulator returns an {py:class}`~latents.data.ObsStatic` instance in
`result.observations`. Each column of `Y.data` holds one sample, so its
shape is `(16, 200)`. The first eight rows belong to group A and the last
eight to group B. See the {ref}`simulation example <sphx_glr_auto_examples_gfa_plot_1_simulation.py>`
for a walkthrough of how Latents generates the data.

### Fit the model

We give the model six candidate latent variables and only the observed data
and group sizes. GFA uses automatic relevance determination (ARD) to shrink
the loadings of variables that contribute little to a group. The fitting
algorithm can prune unused dimensions. The second random seed controls
the starting point of the fit independently of the simulation.

```python
config = GFAFitConfig(x_dim_init=6, random_seed=0)
model = GFAModel(config=config)
model.fit(Y)

print(model.flags.converged)
_, active, _, _ = model.obs_posterior.compute_dimensionalities()
print(active.astype(int))
```

### Interpret the fit

With these seeds, the fit converges and retains three latent variables.

```text
True
[[1 0 1]
 [1 1 0]]
```

Each column describes one retained variable. A `1` indicates that the
variable is active in that group under the default thresholds. The first
column is active in both groups, the second only in B, and the third only
in A. The fit recovered the simulated pattern even though the two
group-specific variables appear in the opposite order.

To fit your own data, replace the simulation with an `ObsStatic` instance.
Stack each group's features in rows, keep samples in the same order across
groups, and pass the feature counts as `dims`.

## Next steps

{ref}`Fitting GFA <sphx_glr_auto_examples_gfa_plot_2_fitting.py>`
: Detailed fitting example with parameter recovery against known ground truth.

{doc}`User guide </user_guide/index>`
: Conceptual foundations and method details — mathematics, design philosophy, and model specifications.

{doc}`Examples </auto_examples/index>`
: Full gallery covering simulation, fitting, posterior sampling, and production workflows.

{doc}`API reference </reference/index>`
: Complete documentation of all classes and functions.
