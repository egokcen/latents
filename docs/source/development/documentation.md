(documentation-section)=
# Documentation

Choose where to write based on the reader's question. For example, a researcher
using Group Factor Analysis (GFA) might want to understand what latent variables
represent, infer them for new observations, or check the shape of the result.

| Reader's question | Where to write |
| --- | --- |
| What does the model assume and how should I interpret the results? | {doc}`User guide </user_guide/index>` in `docs/source/user_guide/` |
| How do I run a complete analysis? | {doc}`Examples gallery </auto_examples/index>` from scripts in `examples/` |
| What does a function accept and return? | {doc}`Application programming interface (API) reference </reference/index>` from Python docstrings and pages in `docs/source/reference/` |
| How well does the method recover known structure? | {doc}`Benchmarks <benchmarks>` and scripts in `benchmarks/gallery/` |

Start a scientific explanation with the problem the reader wants to solve.
Define acronyms and specialized terms on first use. Explain what a reader can
conclude from an equation, code fragment, or figure while it is still in view.

## Pages and links

[Sphinx](https://www.sphinx-doc.org/en/master/) builds the site from
`docs/source/` using the settings in `docs/source/conf.py`. Follow a nearby
page of the same kind. Use Markdown (`.md`) for narrative pages and
reStructuredText (`.rst`) for the API reference. Use sentence case for headings.
Add a new page to its parent page's `toctree`, the list that controls site
navigation.

Link to other pages and Python objects with Sphinx cross-references. For
example, these two lines in Markdown link to the GFA reference and the
function that infers latent variables.

```text
{doc}`GFA reference </reference/models/gfa/index>`
{py:func}`~latents.gfa.inference.infer_latents`
```

In reStructuredText and Python docstrings, use the corresponding roles.

```text
:doc:`GFA reference </reference/models/gfa/index>`
:func:`~latents.gfa.inference.infer_latents`
```

The full path identifies the function even if another module defines the same
name. The leading `~` shortens the displayed link to `infer_latents`. Use
`:class:`, `:meth:`, and `:mod:` for classes, methods, and modules.

(docstrings)=
## Docstrings

Use [NumPy-style docstrings](https://www.sphinx-doc.org/en/master/usage/extensions/example_numpy.html)
with Python type hints. Match the signature's parameter order, types, and
defaults. Describe any changes to the caller's data or model state.

| Object | What to document |
| --- | --- |
| Function or method | `Parameters`, `Returns`, and `Raises` when applicable |
| Class | Constructor arguments in `Parameters` and state available after construction in `Attributes` |
| Dataclass | Fields in `Parameters` once, without repeating them in `Attributes` |
| Property | A brief summary and any non-obvious behavior |

For example, the following excerpt illustrates how to document two optional
arguments to {py:func}`~latents.gfa.inference.infer_latents`. A caller needs
to know when the function reuses an existing object and what it means for the
observations to be centered.

```text
latents_posterior : LatentsPosteriorStatic or None, default None
    If provided, update this object in place and return it.
    Otherwise, create a new posterior.
Y_centered : ndarray or None, default None
    Observations of shape `(y_dim, n_samples)` with the fitted mean offset
    subtracted from each sample. If `None`, compute them from `Y` and
    `obs_posterior`.

Returns
-------
LatentsPosteriorStatic
    Posterior over latent variables. Its mean has shape `(x_dim, n_samples)`.
```

Use `or` for alternative types in a docstring. For a single return value,
give the type alone. For multiple values, name each one in return order.
Use backticks in prose for parameters, attributes, shapes, and literal values.

Include a short `Examples` section for public entry points and user-facing
classes. Use Python prompts for interactive examples. For instance, the
following example shows how {py:class}`~latents.data.ObsStatic` splits five
observed dimensions into two groups while keeping all four samples in each.

```pycon
>>> import numpy as np
>>> from latents.data import ObsStatic
>>> Y = ObsStatic(data=np.zeros((5, 4)), dims=np.array([2, 3]))
>>> [group.shape for group in Y.get_groups()]
[(2, 4), (3, 4)]
```

## API reference

When you add a public object, include it in the relevant reference page.
For example, the {doc}`GFA inference page </reference/models/gfa/inference>`
uses the following directives to render the module docstring and a function's
documentation from Python.

```rst
.. automodule:: latents.gfa.inference
   :no-members:

.. currentmodule:: latents.gfa.inference

.. autofunction:: infer_latents
```

`currentmodule` sets the namespace for the short names that follow. On pages
with several objects, include each in the `autosummary` table as well as its
full entry. Use `autoclass` for classes. For a configuration dataclass whose
fields already appear under `Parameters`, use `:no-members:` as in
{doc}`GFA configuration </reference/models/gfa/config>`. If a dataclass also
has public methods, use `:members:` and exclude the fields with
`:exclude-members:` to avoid displaying them twice.

## Gallery examples

Sphinx-Gallery executes scripts named `plot_*.py` in `examples/` and
`benchmarks/gallery/` during the documentation build. Edit the source scripts.
The build regenerates `docs/source/auto_examples/` and
`docs/source/auto_benchmarks/`.

Use public Latents interfaces and set a random seed for simulations. Follow
`examples/gfa/plot_2_fitting.py` for the structure of a tutorial. Introduce
the question in the opening docstring, then use `# %%` and comment blocks
to explain each step. Describe what the plots show and any limitations of
the analysis. For example, a convergence plot can show when the objective
stops changing. Assessing recovery of the simulated structure requires a
separate comparison with the known parameters.

Use a clean plot background without grid lines. Remove the top and right
spines on ordinary axes. Keep a full border around a matrix when it helps
readers see the extent of the data.

## Inline comments and array shapes

Use comments to explain numerical choices, assumptions, and operations whose
purpose is hard to infer from the code. For complex array operations, show
how the dimensions change.

In static NumPy data, each column holds one sample. The rows of `Y.data`
stack the observed dimensions across groups. In the centering step of
`infer_latents`, adding a length-one axis lets NumPy subtract the same
offset vector from every column.

```python
# One offset per observed dimension, shared across samples.
# d.mean: (y_dim,) -> (y_dim, 1)
Y_centered = Y.data - obs_posterior.d.mean[:, np.newaxis]  # (y_dim, n_samples)
```

Use `y_dim` for the total observed dimensionality, `y_dims` for the sizes of
the `n_groups` groups, and `x_dim` for the latent dimensionality. Distinguish
the sample count (`n_samples`) from the number of time steps (`n_time`) in
sequence data.

(documentation-build)=
## Build and review

Follow the {doc}`development workflow <workflow>` to install the `doc`
dependency group with Python 3.13 or later. From the repository root, build
with warnings treated as errors.

```sh
uv run sphinx-build -W -b html docs/source docs/_build/html
```

To keep a project environment that uses an earlier Python version, build in
a temporary environment.

```sh
uv run --isolated --locked --python 3.13 --group doc \
    sphinx-build -W -b html docs/source docs/_build/html
```

Serve the completed build locally and open `http://127.0.0.1:8000/`.

```sh
uv run python -m http.server -b 127.0.0.1 8000 -d docs/_build/html
```

For live previews while editing, use `sphinx-autobuild` to rebuild and serve
the site whenever a source file changes.

```sh
uv run sphinx-autobuild docs/source docs/_build/html
```

When adding or changing external links, check them separately.

```sh
uv run sphinx-build -b linkcheck docs/source docs/_build/linkcheck
```

Follow the navigation to the changed pages. Check the rendered links, equations,
tables, code, and figures. Inspect wide and narrow windows when content might
wrap or overflow. Run short docstring examples separately to check their output.
