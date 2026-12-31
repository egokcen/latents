# Sphinx source pages

Start with the [source and navigation conventions](../../../../docs/source/development/documentation.md#source-files-and-navigation).
Use a nearby page with the same purpose as a template. For explanatory prose,
also use [narrative-docs.md](narrative-docs.md).

## Navigation and links

- Trace the page through its parent `toctree` and inspect the rendered sidebar.
  Explicit labels can make a long title easier to scan. A link in introductory
  prose and an entry in a hidden `toctree` can serve different purposes.
- Use a document path to link to a page and a stable label to link to a named
  target. For example, these MyST Markdown references both lead to the
  [group factor analysis (GFA) guide](../../../../docs/source/user_guide/methods/gfa/index.md).

  ```text
  {doc}`GFA guide </user_guide/methods/gfa/index>`
  {ref}`GFA guide <gfa-method>`
  ```

- When moving a page, check incoming path references as well as the
  `toctree`. A label can survive a move if the destination retains it.
- For generated pages, edit the source script, introduction, or generator
  configuration. Check whether the Gallery build actually reran the script
  before relying on displayed output.

## API reference

Follow the [API reference example](../../../../docs/source/development/documentation.md#api-reference).
Use an `=` underline at least as wide as the page title in reStructuredText.
Choose directives according to what the page documents.

- **Several modules.** A page such as
  [Fitting and inference](../../../../docs/source/reference/models/gfa/fitting/index.rst)
  introduces a workflow and links to its parts. Give it a short introduction
  without assigning a single module to the whole page.
- **One public namespace.** A page such as
  [Plotting](../../../../docs/source/reference/plotting/index.rst) can render a
  module docstring with `automodule` even when the file is called `index.rst`.
  Use `:no-members:` when the page documents individual objects below.
- **Re-exported objects.** On the
  [model page](../../../../docs/source/reference/models/gfa/model.rst),
  `automodule` gets the description from `latents.gfa.model`, while
  `currentmodule` resolves `GFAModel` under `latents.gfa`. Verify the import,
  the rendered object name, and the destination of cross-references.

## Member selection

Compare the intended public interface with the rendered summary tables and
full entries. Follow links from the tables to check that each object has one
useful destination.

- For a dataclass whose docstring covers all public content, use `:no-members:`.
  To include methods or properties, use `:members:` with `:exclude-members:`
  for fields already described in `Parameters`. See the
  [Gaussian observation classes](../../../../docs/source/reference/observation/gaussian.rst).
- For classes with many methods, the model page illustrates how to add a
  methods table with `:autosummary:`. Check that inherited members belong to
  the public interface before including them.
- If an expected member is missing, inspect its docstring and the directive
  options before expanding member selection. A broad change such as enabling
  `:undoc-members:` can expose implementation details.
