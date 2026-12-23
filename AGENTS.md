# AGENTS.md

These instructions apply to the NumPy implementation of Latents. Target
`dev/numpy` for NumPy contributions. Group Factor Analysis (GFA) is implemented
in `latents.gfa`. Delayed Latents Across Multiple Groups (mDLAG) has only
placeholder interfaces in `latents.mdlag`. Check the implementation before
describing a method as supported.

## Development commands

Run commands from the repository root with [uv](https://docs.astral.sh/uv/).
The `doc` group and `--all-groups` require Python 3.13 or later.

```sh
# Set up the full development environment
uv sync --python 3.13 --all-groups

# Run a focused test, the fast suite, or the full suite with coverage
uv run pytest tests/test_gfa/test_config.py::TestGFAFitConfig::test_defaults
uv run pytest -m "not fit"
uv run pytest

# Check code and build documentation with warnings treated as errors
uv run pre-commit run --all-files
uv run sphinx-build -W -b html docs/source docs/_build/html

# Build the source distribution and wheel
uv build
```

See the [development workflow](docs/source/development/workflow.md) for
dependency groups, other Python versions, Ruff commands, and dependent pull
requests.

## NumPy conventions

- Static data have one sample per column. For an `ObsStatic` instance `Y`,
  `Y.data` has shape `(y_dim, n_samples)`. Each entry in `Y.dims` gives the
  row count of one group. Use `Y.get_groups()` for views of each group.
- The latent posterior mean has shape `(x_dim, n_samples)`. The loading
  matrix has shape `(y_dim, x_dim)`.
- For a `GFAModel` instance, `model.fit(Y)` updates and returns the model. It stores the
  fitted posteriors, tracker, and flags. `model.infer_latents(Y_new)` returns
  a new posterior and leaves the training posterior in place.
- Keep method-specific fitting, simulation, and analysis in the method
  package. Check the shared data containers, callbacks, tracking classes,
  and numerical helpers before adding new ones. Look in `observation/` and
  `state/` for reusable priors, posteriors, and realizations.

Read the [package architecture](docs/source/development/architecture.md)
before changing shared interfaces. Check `src/latents/` for the current
implementation and `examples/gfa/` for complete workflows.

## Working conventions

- Keep changes focused and preserve unrelated work. Exclude generated
  documentation, coverage data, and caches from commits.
- Use type hints with `from __future__ import annotations` and NumPy-style
  docstrings. Explain non-obvious broadcasting and shape changes in comments.
  Follow the [documentation guide](docs/source/development/documentation.md).
- Add or update tests for changed behavior. Check numerical results against
  independent expectations. Use `@pytest.mark.fit` for convergence-oriented
  or materially expensive fits, including those run by fixtures. Keep
  inexpensive, bounded fits in the fast suite. See
  [testing and scientific validation](docs/source/development/testing.md)
  and the [benchmark guide](docs/source/development/benchmarks.md).
- Record user-facing changes under `[Unreleased]` in `CHANGELOG.md`. Use
  Conventional Commits with an imperative subject of at most 72 characters.
  Run `uv run git commit` so the hooks can use the project environment.
- Use the applicable issue template in `.github/ISSUE_TEMPLATE/` and follow
  `.github/PULL_REQUEST_TEMPLATE.md` for pull requests. See
  [contributing](docs/source/development/contributing.md) for review and
  changelog expectations.

## Shared skills and audit agents

`CLAUDE.md` imports this file. Keep reusable procedures and report formats
in `.agents/skills/`. Claude's skill directories link there. Keep host-specific
instructions in `.claude/agents/` and `.codex/agents/` brief.

- Use [documentation](.agents/skills/documentation/SKILL.md) to write or
  review documentation, docstrings, and comments.
- Use [audit-tests](.agents/skills/audit-tests/SKILL.md) for read-only
  reviews of tests and fixtures.
- Audit agents return findings to the requesting conversation. The parent
  agent handles validation beyond their permissions and writes a report
  only when the user explicitly requests one.
