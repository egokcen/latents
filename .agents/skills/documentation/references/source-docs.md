# Source Documentation Conventions

Conventions for Sphinx documentation in `docs/source/`.

## Source Organization

Organize source pages by their audience and role in the documentation. The source
hierarchy should make the rendered navigation easy to understand, but it does not need
to mirror the Python package exactly.

Treat the current filesystem and Sphinx toctrees as the source of truth. Do not maintain
a second inventory of documentation paths in prose because it will drift as the site
evolves.

For conceptual guides and other narrative pages, also read
[user-guide.md](user-guide.md).

## Title Conventions

Use **sentence case** for all titles (capitalize first word and proper nouns only).

| Page Type | Convention | Example |
|-----------|------------|---------|
| Top-level index | Sentence case, descriptive | "API reference" |
| Category index | Sentence case, descriptive | "Observation models" |
| Method index | Full name with abbreviation | "Group factor analysis (GFA)" |
| API group | Semantic title with module subtitle | "Simulation" followed by `latents.gfa.simulation` |
| Internal grouping | Semantic title | "Fitting and inference" |

Use a semantic title when the page groups objects around a user task or concept. Put
the public module on its own line beneath the title using the Sphinx `:mod:` role. The
separate line remains readable when a long module path wraps. Do not show a private
implementation path in a user-facing title or subtitle. A documentation-only group
that spans several modules does not need a module subtitle.

Document an object under its canonical public import namespace. An implementation
module may supply the rendered module docstring, but `currentmodule` and generated
object references should match the import path recommended to users.

**Rationale**: Sentence case is the modern convention used by NumPy, pandas, scikit-learn, and most scientific Python projects.

## Cross-Reference Style

Use Sphinx cross-references for internal links. Reserve raw URLs for truly external resources.

| Link Type | Format | Example |
|-----------|--------|---------|
| Internal doc | MyST `{doc}` or RST `:doc:` | `{doc}`../user_guide/methods/gfa/index`` |
| Internal ref | MyST `{ref}` or RST `:ref:` | `{ref}`gfa-user-guide`` |
| API class | `:class:` | `:class:`GFAModel`` |
| API function | `:func:` with full path | `:func:`~latents.gfa.simulation.simulate`` |
| External URL | Markdown link | `[paper](https://doi.org/...)` |

**Rationale**: Cross-references survive file renames and catch broken links at build time.

## RST Index Pages

Index pages introduce a section and list child pages via `toctree`.

### Category Index

For categories like `models/`, add a brief introductory paragraph:

```rst
.. _models:

Models
======

Model implementations for specific latent variable methods.

.. toctree::
    :maxdepth: 2

    Group factor analysis (GFA) <gfa/index>
    Delayed latents across multiple groups (mDLAG) <mdlag/index>
```

Use explicit toctree labels when the source page title or navigation hierarchy would
otherwise make the sidebar harder to scan.

### Subpackage Index

For subpackages like `observation/`, add explicit introductory text:

```rst
.. _observation_models:

Observation models
==================

Observation models describe how latent variables generate measured data.

.. toctree::
   :maxdepth: 1

   Gaussian observations <gaussian>
```

**Note**: Do NOT use `.. automodule::` on index pages. While it avoids duplicating the `__init__.py` docstring, it causes unintended side effects: creating API entries based on exports and adding to the documentation structure. Explicit prose gives full control over index page content.

## RST API Pages

API pages document public classes and functions. Organize them around the user-facing
concept when that is clearer than the underlying module boundary.

### Module Docstrings and Page Introductions

Let the rendered module or subpackage docstring provide one concise scope sentence.
Add page-level prose only when it contributes conceptual meaning, organization, or
usage guidance. Do not paraphrase the module docstring immediately below it.

Category pages that span multiple modules should use a handcrafted introduction and
omit `automodule`. Module and subpackage docstrings should describe the public
namespace rather than its filesystem organization.

### Standard Structure

Use an `=` underline for the sentence-case page title. Follow the title with the
public module on its own line:

```rst
:mod:`latents.module.name`

.. automodule:: latents.module.name
   :no-members:

.. currentmodule:: latents.module.name

.. rubric:: Classes

.. autosummary::
   :nosignatures:

   ClassName1
   ClassName2

.. rubric:: Functions

.. autosummary::
   :nosignatures:

   function_name

----

.. autoclass:: ClassName1
   :members:

.. autoclass:: ClassName2
   :members:

.. autofunction:: function_name
```

### When to Use Summary Tables

For modules with multiple items, include `rubric` + `autosummary` tables at the top for quick navigation. Single-item modules can skip the summary table.

### Grouping in Summary Tables

**Default**: Group by object type (`Classes`, `Functions`).

**Semantic grouping**: When a module has logical sub-categories:

```rst
.. rubric:: Callbacks

.. autosummary::
   :nosignatures:

   ProgressCallback
   LoggingCallback

.. rubric:: Utilities

.. autosummary::
   :nosignatures:

   invoke_callbacks
```

## Class Documentation

### Standard Classes

Classes with methods to document:

```rst
.. autoclass:: ClassName
   :members:
```

### Dataclasses

Dataclass fields are documented in the Parameters section of the class docstring. Using `:members:` causes redundant field documentation in both Parameters and Attributes sections.

**Pure data dataclasses** (no public methods beyond properties):

```rst
.. autoclass:: GFAFitConfig
   :no-members:
```

**Dataclasses with public methods** (e.g., `sample()`):

```rst
.. autoclass:: ObsParamsPrior
   :members:
   :exclude-members: hyperprior
```

Use `:members:` to document methods, then `:exclude-members:` to suppress the redundant field attributes.

**Rationale**: `:exclude-members:` prevents the duplicate attribute rendering that occurs when Sphinx documents dataclass fields both in Parameters (from docstring) and Attributes (from `:members:`).

### Primary User-Facing Classes

Large classes like `GFAModel` with many methods:

```rst
.. autoclass:: GFAModel
   :autosummary:
   :autosummary-nosignatures:
   :autosummary-sections: Methods
```

**Rationale**: `:autosummary:` provides a methods table for quick navigation.

Use `:inherited-members:` only when the inherited methods or properties are a meaningful
part of the public contract. Omit inherited implementation details.

## What NOT to Include

- **`:show-inheritance:`**: Most classes inherit from `object` trivially. Skip unless inheritance is semantically meaningful.
- **`:undoc-members:`**: If it's not documented, don't expose it in the API reference.

## Stub Pages

Pages for planned but unimplemented content should remain as stubs with a `toctree` only (no "coming soon" text). They will be populated in later documentation phases.
