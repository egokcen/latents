(documentation-section)=

# Documentation

Clear documentation is part of a reliable scientific library. It helps researchers
understand what a model assumes, use the software correctly, and interpret the results
without needing to read the implementation. It also gives contributors a shared way to
describe new behavior.

This page combines two kinds of guidance. Project conventions, such as docstring format
and title capitalization, keep the documentation consistent and buildable. Editorial
guidance, such as how to introduce a scientific example, can be adapted to the needs of
a particular topic.

## Documentation roles

Before writing, consider what the reader is trying to learn. The main parts of the
documentation serve different purposes:

| Area | What the reader should find there |
| --- | --- |
| User guide | A first workflow, the scientific concepts behind each model, and guidance for using and interpreting results |
| Examples gallery | Complete, executable scientific workflows with code, figures, and interpretation |
| API reference | Public classes and functions, including their parameters, returned values, and documented behavior |
| Benchmarks | Evidence about computational performance and recovery of known structure under controlled conditions |
| Developer guide | The architecture, testing practices, and maintenance policies needed to contribute to Latents |

## Writing for Latents readers

The guidance in this section is editorial rather than prescriptive. A short reference
page and a longer scientific explanation will naturally tell their stories differently.

**Begin with the reader's question.** Explain why a concept or operation matters before
introducing its implementation details. For example, a page about cross-group
prediction can first describe the scientific goal of predicting an unobserved group
from the groups that were measured. The exact arguments to `predict_group()` can follow
once that goal is clear.

**Introduce detail gradually.** A conceptual page will often move from motivation, to
intuition, to a mathematical or probabilistic definition, and finally to practical
interpretation. Not every page needs every stage. Include a technical detail when it
helps the reader make a decision or understand a result.

**Connect code to interpretation.** Short code fragments can clarify a choice or show
the meaning of a returned object. Explain statistically subtle results near the code,
equation, or figure that produces them. Keep complete procedural workflows in the
Examples gallery.

**Use visuals selectively.** A diagram or plot should make an important relationship
easier to understand. A simple sequence or distinction is often clearer in a short
paragraph or table.

Across these formats, use concise and professional language. Write for researchers who
may understand the scientific problem well without being specialists in machine
learning or software engineering. Define acronyms and specialized terminology when
they first appear.

## Source files and navigation

The following are project conventions. Latents uses
[Sphinx](https://www.sphinx-doc.org/) to assemble the documentation site. Sphinx
combines prose from files in `docs/source/` with API content extracted from Python
docstrings. Sphinx-Gallery also turns the scripts in `examples/` and
`benchmarks/gallery/` into executable pages with code, figures, and downloadable
notebooks.

**Source formats.** Narrative pages generally use
[MyST Markdown](https://myst-parser.readthedocs.io/), stored as `.md` files. API pages
use [reStructuredText](https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html),
stored as `.rst` files, because its directives work naturally with generated Python
documentation. A contributor does not need to learn either format in full before
making a change. A nearby page of the same kind usually provides the best template.

Organize pages around their audience and purpose; the documentation folders do not need
to reproduce the Python package structure.

**Navigation.** Add each new page to the relevant Sphinx `toctree`. The `toctree`
determines where the page appears in the documentation navigation. Avoid maintaining a
separate prose list of every source file, because such lists become outdated as pages
move or are added.

**Titles and links.** Use sentence case for page and section titles. For example, use
“Group factor analysis (GFA)” rather than “Group Factor Analysis (GFA).” A title should
describe the concept presented on the page rather than expose a private implementation
path.

Use Sphinx cross-references for other pages and documented Python objects. These links
are checked when the site builds:

```text
{doc}`GFA fitting </user_guide/methods/gfa/fitting>`
:class:`~latents.gfa.GFAModel`
:func:`~latents.gfa.simulation.simulate`
```

Use a complete reference target when a short class or function name could be ambiguous.
The leading tilde in the examples above displays only the final object name. Use ordinary
Markdown links for resources outside the Latents documentation.

## Python docstrings

Public Python interfaces use
[NumPy-style docstrings](https://numpydoc.readthedocs.io/en/latest/format.html) together
with type hints. This formatting is a project convention because Sphinx uses the
docstrings to build the API reference.

Include only the sections that an object needs:

| Object | Expected content |
| --- | --- |
| Function or method | `Parameters`, `Returns`, and `Raises` when applicable |
| Class | Constructor parameters and meaningful post-construction attributes |
| Dataclass | Fields in `Parameters`, without a duplicate `Attributes` section |
| Property | A concise summary and any non-obvious type or behavior |

For example, a tensor-processing function might begin with:

```python
def center_observations(
    observations: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    """Center observations around a fitted offset.

    Parameters
    ----------
    observations : Tensor of float, shape (n_samples, observation_dim)
        Feature-last observations to center.
    offset : Tensor of float, shape (observation_dim,)
        Offset for each observed dimension.

    Returns
    -------
    Tensor
        Centered observations with the same shape as `observations`.
    """
```

For one returned value, document the type without inventing a name. Name each value when
a function returns several values. Parameter names, defaults, returned values, and
documented exceptions must agree with the implementation.

Numpydoc recognizes names, types, and shapes in structured fields such as the
`Parameters` and `Returns` sections above, so those fields do not need additional
backticks. In descriptive prose, use backticks when referring to a parameter, attribute,
literal, or tensor shape. When a tensor can have one or more leading batch or sample
dimensions, keep the complete shape in a single inline-code span, such as
`(*sample_shape, n_samples, observation_dim)`. Otherwise, reStructuredText may interpret
the asterisks as text formatting.

A public module or subpackage docstring should usually be one concise sentence that
defines its scope. Longer explanations and usage guidance belong on the corresponding
documentation page. Private helpers need only enough documentation to explain their
non-obvious assumptions or behavior.

Docstring examples should be short enough to understand in place. An interactive
example can use Python prompts, such as `>>> model.fit(observations)`. This format is
commonly called a doctest-style example because Python's doctest tool can execute such
sessions. In Latents, use it for short statements that read naturally as an interactive
session. Use an ordinary code block for a longer or purely illustrative example.

## API reference

An API page usually draws from two places. Prose written directly in its `.rst` source
file provides headings and organization. Sphinx directives in that file import and
render module, class, and function docstrings from the Python source. The rendered page
therefore contains both forms of documentation.

For example, a shortened API page for Gaussian observations could contain:

```rst
Gaussian observations
=====================

:mod:`latents.observation.gaussian`

.. automodule:: latents.observation.gaussian
   :no-members:

.. currentmodule:: latents.observation.gaussian

.. rubric:: Parameters and samples

.. autosummary::
   :nosignatures:

   GaussianObservationParams
   sample_observations

----

.. autoclass:: GaussianObservationParams
   :members:
   :exclude-members: loading, offset, noise_precision

.. autofunction:: sample_observations
```

Here, `automodule` renders the module-level docstring, `currentmodule` establishes the
public namespace for the names that follow, and `autosummary` creates the compact table
near the top of the page. The `autoclass` and `autofunction` directives render the full
object documentation below it.

**Public namespaces.** Give the page a descriptive title. If it covers a single
module or package, put its public import path on a separate line below the title
using the `:mod:` role, as in the example above. A page that groups several modules
around a task can omit that line.

Document objects where users import them, even when their implementation lives in
a private module. For example, `GFAModel` is implemented in a private module but
documented under `latents.gfa`.

**Page organization.** An API page can organize several objects around a user-facing
concept even when their implementations occupy different files. Because `automodule`
already renders the module docstring, add prose immediately below it only when the prose
supplies additional context rather than repeating the same description.

**Summary tables.** Use summary tables when a page contains several objects. Group them
by object type or by a meaningful role, such as callbacks and utilities. A page
containing one object does not need a summary table.

**Dataclass fields.** Dataclasses need particular care. Their fields already appear in
the docstring's `Parameters` section. An unrestricted Sphinx `:members:` directive can
display those fields again as separate attributes. Exclude the field members while
retaining any public methods that belong in the reference.

These are rendering and organization conventions. The surrounding explanatory prose
can be adapted to the complexity of the interface.

## Examples gallery

Gallery examples combine executable code with a scientific narrative. They should help
a reader understand not only how to run an analysis, but also why each step is useful
and what its output means.

**Keep examples executable.** Two requirements keep the Gallery dependable: examples
must execute successfully as part of the documentation build, and their workflows
should use the public Latents interface.

**Use a coherent narrative.** Narrative structure is more flexible. A substantial
example will often:

1. introduce a concrete scientific question;
2. construct or load the relevant data;
3. fit or apply the model;
4. visualize the result; and
5. interpret the result and note important limitations.

For example, a fitting workflow can first show the fitted model's convergence and
loading structure, then explain which latent variables account for meaningful shared
variance. The interpretation gives the plots a purpose beyond demonstrating that the
functions run.

**Keep figures focused.** Plots should use clean backgrounds without grid lines. Remove
the top and right spines for ordinary axes. Matrix-like panels may retain all four
spines when a visible boundary helps the reader interpret the matrix. Beyond these
shared defaults, choose color, scale, and layout to support the scientific comparison.

## Inline comments

Comments are most valuable when they explain why the implementation takes a particular
approach. They can also make non-obvious tensor operations easier to follow. After a
complex broadcast or matrix operation, record enough input and output shapes for the
reader to verify the transformation:

```python
# latent_mean: (..., n_samples, latent_dim)
# loading.mT: (..., latent_dim, observation_dim)
# observation_mean: (..., n_samples, observation_dim)
observation_mean = latent_mean @ loading.mT
```

These are guidelines rather than a requirement to annotate every tensor expression.
Do not restate an obvious operation or repeat information already available in the
docstring. Prioritize assumptions, numerical choices, and shape transformations that a
reader would otherwise have to reconstruct.

## Building and reviewing

The `doc` dependency group requires Python 3.13 or later. With the group installed,
build the documentation with warnings treated as errors:

```sh
uv run sphinx-build -W -b html docs/source docs/_build/html
```

Use a temporary environment if your project environment uses an earlier Python version:

```sh
uv run --isolated --locked --python 3.13 --group doc \
    sphinx-build -W -b html docs/source docs/_build/html
```

When a change adds or revises external links, check them separately:

```sh
uv run sphinx-build -b linkcheck docs/source docs/_build/linkcheck
```

Serve a completed build locally with:

```sh
uv run python -m http.server -b 127.0.0.1 8000 -d docs/_build/html
```

During iterative work, `sphinx-autobuild` can rebuild and serve the site whenever a
source file changes:

```sh
uv run sphinx-autobuild docs/source docs/_build/html
```

A successful build verifies references and markup, but it cannot determine whether a
page is visually clear. Inspect the rendered pages after changing navigation, diagrams,
plots, tables, code blocks, mathematical notation, or API directives. For layouts that
might wrap or overflow, inspect both wide and narrow browser windows.
