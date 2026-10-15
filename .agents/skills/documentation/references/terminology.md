# Documentation Terminology

Canonical terms and their usage across the Latents documentation.

## Project Terms

| Canonical Term | Avoid | Notes |
|----------------|-------|-------|
| Latents | latents, LATENTS | The project's name is capitalized; the technical term can be lowercase in prose |
| GFA | gfa, Gfa | Uppercase acronym |
| mDLAG | MDLAG, mdlag | Mixed case as shown |
| group factor analysis | Group Factor Analysis | Capitalize only at the start of a sentence or title |
| delayed latents across multiple groups | Delayed Latents Across Multiple Groups | Capitalize only at the start of a sentence or title |

## Technical Terms

| Canonical Term | Avoid | Definition |
|----------------|-------|------------|
| posterior | Repeating posterior distribution after context is established | Shorthand acceptable in context |
| prior | Repeating prior distribution after context is established | Shorthand acceptable in context |
| latent variable | latent, hidden variable | Full term preferred on first use |
| observation model | emission model | Consistent with codebase |
| latent-state model | latent model | Distinguishes the model from a realized latent variable |
| loading matrix | factor loadings, weight matrix | Consistent with codebase |
| evidence lower bound | Evidence Lower Bound | Define ELBO on first use, then prefer the acronym |
| automatic relevance determination | Automatic Relevance Determination | Define ARD on first use, then prefer the acronym |
| structural group | analytical group | A group encoded by the fitted model's `GroupLayout` |
| analytical group | structural group, when the grouping is temporary | A grouping defined for a particular analysis |

Use **posterior** and **prior** after their probabilistic meaning is clear. The longer
forms are useful on first use or when a nearby point estimate or concrete sample could
make the shorthand ambiguous; they are not required mechanically.

## Variable Names in Docs

These appear frequently in docstrings and examples:

| Variable | Meaning | Type/Shape |
|----------|---------|------------|
| `latent_dim` | Number of candidate latent variables | int |
| `observation_dim` | Number of observed features across groups | int |
| `n_groups` | Number of observation groups | int |
| `n_samples` | Number of samples | int |
| `observations` | Observation data | `torch.Tensor` of shape `(..., n_samples, observation_dim)` |
| `latent_variables` | Latent-variable values | `torch.Tensor` of shape `(..., n_samples, latent_dim)` |

Use conventional symbols such as $\mathbf{x}$, $\mathbf{y}$, and $\mathbf{C}$ in
mathematical exposition where they improve readability. Do not carry those symbols
into Python examples when the public interface uses descriptive names.

## Code Object References

When referencing code objects in documentation:

| Object Type | How to Reference | Example |
|-------------|------------------|---------|
| Class | `:class:` role | `:class:`GFAModel`` |
| Method | `:meth:` role | `:meth:`GFAModel.fit`` |
| Function | `:func:` with full path | `:func:`~latents.gfa.inference.fit`` |
| Module | `:mod:` with full path | `:mod:`~latents.callbacks`` |
| Parameter | backticks | `` `x_dim` `` |
| Attribute | backticks | `` `model.obs_posterior` `` |

## Abbreviations

Define on first use, then use abbreviation:

| Abbreviation | Full Form | First Use Example |
|--------------|-----------|-------------------|
| GFA | group factor analysis | "Group factor analysis (GFA) is..." |
| mDLAG | delayed latents across multiple groups | "Delayed latents across multiple groups (mDLAG)..." |
| ELBO | evidence lower bound | "...maximizes the evidence lower bound (ELBO)..." |
| ARD | automatic relevance determination | "...uses automatic relevance determination (ARD)..." |
| API | application programming interface | "application programming interface (API)" |
| CI/CD | continuous integration and continuous delivery | "continuous integration and continuous delivery (CI/CD)" |

Expand an abbreviation on first use in explanatory prose. Established navigation and
destination labels, such as **API reference**, may use the abbreviation directly.

## Units and Formatting

| Item | Format | Example |
|------|--------|---------|
| Dimensions | descriptive lowercase name with `_dim` suffix | `latent_dim`, `observation_dim` |
| Counts | `n_` prefix | `n_groups`, `n_samples` |
| Shapes | parentheses | `(n_samples, latent_dim)` |
| Ranges | en-dash | "iterations 1–100" |
| Code literals | backticks | `` `None` ``, `` `True` `` |
