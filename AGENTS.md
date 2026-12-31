# AGENTS.md

This file provides shared guidance to artificial intelligence (AI) coding agents
working in this repository.

## Project overview

Latents provides PyTorch tools to discover, interpret, and simulate low-dimensional
structure in data with linear probabilistic models. Group factor analysis (GFA) is the
currently supported method. Do not describe planned methods as implemented.

## Development commands

Latents uses [uv](https://docs.astral.sh/uv/) for package and environment management.

```sh
# Install all dependencies, including documentation tools (Python 3.13+)
uv sync --python 3.13 --all-groups

# Run the complete test suite with coverage
uv run pytest

# Run one test module or one test class
uv run pytest tests/test_gfa/test_model/test_fit.py
uv run pytest tests/test_gfa/test_model/test_fit.py::TestGFAModelFit

# Skip convergence-oriented or expensive fits
uv run pytest -m "not fit"

# Run code checks
uv run ruff check
uv run ruff format
uv run pre-commit run --all-files

# Build documentation with warnings treated as errors
uv run sphinx-build -W -b html docs/source docs/_build/html

# Build the source distribution and wheel
uv build
```

Use `uv sync --python 3.11 --group test` to test on Python 3.11. The `doc` group
and `--all-groups` require Python 3.13 or later. With an older project interpreter,
use the [isolated documentation build](docs/source/development/documentation.md#building-and-reviewing).
The package metadata and continuous integration matrix are the source of truth for the
complete supported range. When testing a new Python release, confirm that uv selected
a stable interpreter with `uv run --no-sync python --version`.

## Architecture

The main package boundaries are:

```text
src/latents/
├── data.py          # Shared data metadata, including grouped layouts
├── distributions.py # Shared probability objects
├── observation/     # Observation-model components
├── state/           # Latent-state components
├── plotting/        # Model-independent visualizations
├── gfa/             # GFA models, fitting, simulation, analysis, and plots
└── _internal/       # Private shared infrastructure
```

Inspect the filesystem for the exact module inventory. Do not expand this map with
individual implementation files.

The architecture follows these boundaries:

- Public tensor interfaces use feature-last shapes and preserve input data type and
  device unless an interface documents otherwise.
- Shared probability objects represent mathematical values. They do not all need to
  inherit from `torch.nn.Module`.
- `GFAModel` owns fixed priors and fitted parameter posteriors as registered buffers.
  Training-data latent posteriors belong to fit results rather than persistent model
  state.
- Pure tensor functions implement posterior updates and objectives. Solvers coordinate
  initialization, iteration, convergence, callbacks, and continuation.
- Simulation and inference reuse the same probabilistic components where their
  mathematics is shared.
- Public workflows belong in method packages. Reusable numerical or probabilistic
  components belong in the shared observation, state, data, or distribution layers.

Read the [package architecture](docs/source/development/architecture.md) before making
changes that cross these boundaries. Read
[extending Latents](docs/source/development/extending.md) before designing a new method
or major model component.

## Working conventions

- Keep changes focused. Preserve unrelated work already present in the working tree.
- Prefer existing PyTorch and Python functionality over custom infrastructure.
- Add or update tests for changed behavior. The test tree generally mirrors the source
  package; use `@pytest.mark.fit` for convergence-oriented or materially expensive
  model fits. Bounded, inexpensive fits remain in the fast test suite.
- Use NumPy-style docstrings. Add concise comments where tensor broadcasting or shape
  transformations are not immediately clear.
- Record user-facing changes under `[Unreleased]` in `CHANGELOG.md` using the existing
  Keep a Changelog categories.
- Use Conventional Commit messages with an imperative summary no longer than 72
  characters.
- Do not commit generated documentation, coverage data, caches, or local exploratory
  artifacts.

The developer guide is the canonical source for detailed policies:

- [Development workflow](docs/source/development/workflow.md)
- [Testing and scientific validation](docs/source/development/testing.md)
- [Documentation](docs/source/development/documentation.md)
- [Benchmarking](docs/source/development/benchmarks/index.md)
- [Contributing](docs/source/development/contributing.md)

## Agent infrastructure

- `AGENTS.md` is the canonical shared instruction file. `CLAUDE.md` imports it.
- `.agents/skills/` is the canonical home for reusable project skills. Use the relevant
  skill when a task matches its scope.
- `.claude/agents/` and `.codex/agents/` contain only thin, host-specific adapters.
  Keep reusable procedures and report formats in skills.
- Audit agents are read-only. They return findings to the parent agent and ask it
  to run checks that require additional permissions. The parent agent saves a report
  only when the user explicitly requests one.
