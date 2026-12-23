# Documentation Terminology

Canonical terms and their usage across the Latents documentation.

## Project Terms

| Canonical Term | Avoid | Notes |
|----------------|-------|-------|
| Latents | latents, LATENTS | The project's name is capitalized; the technical term can be lowercase in prose |
| GFA | gfa, Gfa | Uppercase acronym |
| mDLAG | MDLAG, mdlag | Mixed case as shown |

Use sentence case in headings, as in “Group factor analysis (GFA)”.
Existing NumPy docstrings also use “Group Factor Analysis” in prose.

## Technical Terms

| Canonical Term | Avoid | Definition |
|----------------|-------|------------|
| posterior | posterior distribution | Shorthand acceptable in context |
| prior | prior distribution | Shorthand acceptable in context |
| latent variable | latent, hidden variable | Full term preferred on first use |
| observation model | emission model | Consistent with codebase |
| state model | latent model | Consistent with codebase |
| loading matrix | factor loadings, weight matrix | Consistent with codebase |
| ELBO | evidence lower bound | Acronym preferred after first use |
| ARD | automatic relevance determination | Acronym preferred after first use |

## Variable Names in Docs

These appear frequently in docstrings and examples:

| Variable | Meaning | Type/Shape |
|----------|---------|------------|
| `x_dim` | Latent dimensionality | int |
| `y_dim` | Observed dimensionality summed across groups | int |
| `y_dims` | Observed dimensionalities per group | Integer array of shape `(n_groups,)` |
| `n_groups` | Number of observation groups | int |
| `n_samples` | Number of samples | int |
| `Y` | Static observations | `ObsStatic` with `Y.data` of shape `(y_dim, n_samples)` |
| `X` | Latent variables | ndarray of shape (x_dim, n_samples) |
| `C` | Loading matrix | ndarray of shape (y_dim, x_dim) |

## Code Object References

Use the [documentation guide](../../../../docs/source/development/documentation.md#pages-and-links)
for Sphinx roles. In prose, put parameters such as `x_dim` and attributes
such as `model.obs_posterior` in backticks.

## Abbreviations

Define on first use, then use abbreviation:

| Abbreviation | Full Form | First Use Example |
|--------------|-----------|-------------------|
| GFA | Group Factor Analysis | "Group Factor Analysis (GFA) is..." |
| mDLAG | Delayed Latents Across Multiple Groups | "Delayed Latents Across Multiple Groups (mDLAG)..." |
| ELBO | Evidence Lower Bound | "...maximizes the Evidence Lower Bound (ELBO)..." |
| ARD | Automatic Relevance Determination | "...uses Automatic Relevance Determination (ARD)..." |
| API | Application programming interface | "application programming interface (API)" |
| CI/CD | Continuous integration and continuous delivery | "continuous integration and continuous delivery (CI/CD)" |

## Units and Formatting

| Item | Format | Example |
|------|--------|---------|
| Dimensions | lowercase with underscore | `x_dim`, `y_dim` |
| Counts | `n_` prefix | `n_groups`, `n_samples` |
| Shapes | parentheses | `(x_dim, n_samples)` |
| Ranges | en-dash | "iterations 1–100" |
| Code literals | backticks | `` `None` ``, `` `True` `` |
