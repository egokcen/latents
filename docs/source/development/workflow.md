(development-workflow)=

# Development workflow

Latents uses [uv](https://docs.astral.sh/uv/) to manage Python environments and
dependencies. Commands run through `uv run` use the project environment without
requiring manual activation.

## Set up the environment

Latents and its tests require Python 3.11.5 or later. The documentation tools require
Python 3.13 or later. For a complete development environment, install
[uv](https://docs.astral.sh/uv/getting-started/installation/), then clone and
synchronize the repository with Python 3.13:

```sh
git clone https://github.com/egokcen/latents.git
cd latents
uv sync --python 3.13 --all-groups
```

Run the fast tests to verify the environment:

```sh
uv run pytest -m "not fit"
```

### Dependency groups

Development dependencies are organized by purpose in
[pyproject.toml](https://github.com/egokcen/latents/blob/main/pyproject.toml):

| Group | Purpose |
| --- | --- |
| `dev` | Formatting, linting, and pre-commit hooks |
| `test` | Tests and coverage reporting, with dependencies for the benchmark tests |
| `doc` | Documentation builds and Gallery generation |
| `benchmark` | Performance and scientific-recovery studies |

For code and tests alone, install the `test` group. uv includes `dev` by default.
This setup also works on Python 3.11 and 3.12.

```sh
uv sync --group test
```

## Validate a change

Run the smallest relevant check while developing, then expand validation in proportion
to the change. Common commands are:

```sh
# Focused or fast tests
uv run pytest tests/test_gfa/test_analysis.py
uv run pytest -m "not fit"

# Complete test suite with coverage
uv run pytest

# Linting and formatting
uv run ruff check
uv run ruff format

# All configured pre-commit checks
uv run pre-commit run --all-files

# Documentation with the doc group installed, with warnings treated as errors
uv run sphinx-build -W -b html docs/source docs/_build/html

# Source distribution and wheel
uv build
```

Not every change requires every command. Tests should cover changed behavior. Build the
documentation when source pages, docstrings, examples, or public interfaces change.
Build the package when packaging metadata or distributed contents may be affected. The
pull-request template records the checks expected for a submitted change.

(code-checks-and-linting)=
## Pre-commit and formatting

The configured [pre-commit](https://pre-commit.com/) hooks check file hygiene, Python
formatting and linting, and GitHub workflow syntax. Install the Git hook scripts once
per clone:

```sh
uv run pre-commit install
```

Pre-commit then runs automatically when Git creates a commit. Use `uv run` for the
commit so that hooks can use tools from the project environment:

```sh
uv run git commit -m "feat: add cross-validation support"
```

[Ruff](https://docs.astral.sh/ruff/) provides Python linting and formatting. The
current rules live in `pyproject.toml`; pre-commit remains the complete configured hook
suite.

## Supported Python versions

The package requires Python 3.11.5 or later. Continuous integration currently runs the
test suite on Python 3.11 through 3.15. To test a particular version locally,
synchronize the environment with that interpreter before running pytest.

```sh
uv sync --python 3.11 --group test
uv run pytest

uv sync --python 3.15 --group test
uv run pytest
```

uv can download a missing interpreter. Older versions of uv may select a prerelease
of a recent Python version. Check the active interpreter with
`uv run --no-sync python --version` after synchronizing. Subsequent `uv run` commands
use that project environment.

## Commits and pull requests

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):

- Begin with an appropriate type, such as `feat`, `fix`, `refactor`, `docs`, `test`,
  `chore`, `deps`, `perf`, or `ci`.
- Use present-tense, imperative language.
- Keep the first line to 72 characters or fewer.

Before opening a pull request, run the relevant commands above and review the
[pull-request template](https://github.com/egokcen/latents/blob/main/.github/PULL_REQUEST_TEMPLATE.md).
Continuous integration runs pre-commit, tests across the supported Python versions,
and a warning-as-error documentation build. See {doc}`Contributing <contributing>` for
review and changelog expectations.

## AI-assisted development

Artificial intelligence (AI) tools are optional for contributors. The repository
includes shared instructions and reusable skills for contributors who choose to use
them:

- `AGENTS.md` provides concise repository-wide guidance. `CLAUDE.md` imports the same
  instructions for Claude Code.
- `.agents/skills/` contains task-specific guidance shared across supported agent
  hosts.
- `.claude/` and `.codex/` contain the minimal configuration needed to connect each
  host to the shared instructions and skills.

Latents provides read-only agents for reviewing tests and documentation in both
Claude Code and Codex. For example, you can ask the test reviewer to check whether
a numerical test computes its expected result independently of the implementation.
The reviewer returns its findings in the conversation so you can discuss them
before making changes.

The developer guide defines project conventions. Agent instructions summarize
the essentials and link to the relevant pages.
