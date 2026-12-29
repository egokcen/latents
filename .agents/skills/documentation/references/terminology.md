# Documentation terminology

Use these terms to keep scientific distinctions clear. Prefer the wording of
the relevant public interface in code examples. In an audit, check whether a
change of wording would affect the reader's interpretation.

## Project and method names

Use **Latents** for the project and `latents` for the Python package. Use
sentence case for method names, including **group factor analysis (GFA)**.

Expand abbreviations on first use in explanatory prose, including **evidence
lower bound (ELBO)** and **automatic relevance determination (ARD)**. Established
navigation labels such as **API reference** can stand alone.

## Scientific distinctions

- Distinguish the **latent state model** from a particular **latent variable**
  and from a solver's **variational state**. Specify which kind of state is
  meant when several are in scope.
- Use **observation model** for the conditional distribution of observations
  given the latent variables and parameters. A column of the **loading matrix**
  describes how one latent variable contributes to the observed features.
- Use **prior** and **posterior** once their meaning is clear. Distinguish a
  distribution from its mean and from a sample drawn from it.
- A **structural group** belongs to the model's observation layout. An
  **analytical group** is defined for a particular analysis and can cross
  structural group boundaries. See [grouped observations](../../../../docs/source/user_guide/concepts/grouped_observations.md).

## Dimensions in examples

Use `n_samples` for the number of data samples, `n_groups` for the number of
groups, `observation_dim` for the total number of observed features, and
`latent_dim` for the number of latent variables in the model. Distinguish the
fitted dimension from the number selected by a dimensionality analysis.

Check shapes against the specific function. For example, `GFAModel.fit` takes
one dataset of shape `(n_samples, observation_dim)`. A batch of simulated
datasets can have shape `(*sample_shape, n_samples, observation_dim)`.
Explain what the leading dimensions count when both kinds of samples appear.

Use conventional symbols such as $\mathbf{x}$, $\mathbf{y}$, and $\mathbf{C}$
in equations. Connect them to the descriptive names used in nearby Python code.
