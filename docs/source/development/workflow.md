(development-workflow)=
# Development workflow

Use the `dev/numpy` branch to contribute to the NumPy implementation of Latents.
Start each independent change from that branch and choose it as the base of your
pull request (PR).

## Set up the environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage
Python and the project dependencies. For a complete environment, including the
documentation tools, use Python 3.13 or later.

```sh
git clone --branch dev/numpy https://github.com/egokcen/latents.git
cd latents
uv sync --python 3.13 --all-groups
uv run pytest -m "not fit"
```

The last command runs the fast tests. Run commands from the repository root.
`uv run` uses the project environment in `.venv` without manual activation.

### Dependency groups

The NumPy branch defines four dependency groups in `pyproject.toml`.

| Group | Purpose |
| --- | --- |
| `dev` | Linting, formatting, and pre-commit hooks |
| `test` | Tests and coverage reports |
| `doc` | Documentation builds and example galleries |
| `benchmark` | Statistical and performance benchmarks |

Latents and its tests require Python 3.11.5 or later. For code and tests alone,
use `uv sync --group test` in place of the full installation above. The `dev`
group is included by default.

## Make a change

Create a short-lived branch for your work. For example, starting from an
up-to-date `dev/numpy` checkout, run the following command.

```sh
git switch -c fix/covariance-validation
```

(code-checks-and-linting)=
### Code checks and formatting

Install the [pre-commit](https://pre-commit.com/) hooks once per clone.

```sh
uv run pre-commit install
```

The hooks check file hygiene, run [Ruff](https://docs.astral.sh/ruff/) for
Python linting and formatting, and validate GitHub workflow files. During
development, run Ruff on the files you changed. For example, the first two
commands below check and format one test module. The last runs all configured
checks across the repository. Review any automatic edits before staging them.

```sh
uv run ruff check tests/test_gfa/test_config.py
uv run ruff format tests/test_gfa/test_config.py
uv run pre-commit run --all-files
```

### Validate the change

Start with a focused test while developing. Before submitting code for review,
run the full suite with coverage. See {doc}`Testing and scientific validation <testing>`
for guidance on selecting tests and checking numerical results.

```sh
uv run pytest tests/test_gfa/test_config.py
uv run pytest
```

Build the documentation when you change public interfaces, docstrings, examples,
or documentation pages. See the {doc}`documentation guide <documentation>` for
writing conventions and local previews. With the `doc` group installed, run
Sphinx with warnings treated as errors.

```sh
uv run sphinx-build -W -b html docs/source docs/_build/html
```

For changes to packaging or distributed files, run `uv build` to build the
source distribution and wheel.

### Test another Python version

Continuous integration (CI) runs the tests on Python 3.11 through 3.14. To
reproduce a test job locally, select the interpreter and install the dependencies
recorded in `uv.lock`.

```sh
uv sync --python 3.11 --locked --group test
uv run --no-sync pytest
```

The `--locked` option checks that the lockfile is current. The `--no-sync`
option runs the tests in the environment you just prepared. Switching Python
versions can replace `.venv`. To restore the full development environment, run
`uv sync --python 3.13 --all-groups` again.

## Commit and submit your work

Follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).
Start the subject with a type such as `feat`, `fix`, `docs`, `test`, `refactor`,
`chore`, `deps`, `perf`, or `ci`. Use the imperative mood and keep the entire
subject line within 72 characters. After staging your changes, run Git through
uv so the hooks can use the project environment.

```sh
uv run git commit -m "fix: validate covariance dimensions"
```

Push the branch to a repository where you have write access, such as your fork.
Open a PR against `egokcen/latents` with `dev/numpy` as the base. Describe the
change, link related issues, and summarize what you tested. For numerical
changes, explain what evidence supports the result. See
{doc}`Contributing <contributing>` for review and changelog expectations.

### Dependent pull requests

When a change requires work in an open PR, you can start from its branch.
If both branches are in the same repository, target the prerequisite branch
for the initial review so reviewers can see just the additional changes.
Link the two PRs and identify which should merge first.

A squash merge combines the prerequisite commits into a single new commit.
After it lands, [rebase](https://git-scm.com/docs/git-rebase#_transplanting_a_topic_branch_with_onto)
only the follow-up commits onto the updated `dev/numpy`. Coordinate with anyone
sharing the branch before rewriting its history. Retarget the PR to `dev/numpy`
and check that the diff contains only the intended changes. The NumPy CI
workflow runs on PRs targeting `dev/numpy`.

## Optional coding assistants

If you use a coding assistant, `AGENTS.md` describes the NumPy architecture
and development conventions. Claude Code reads the same instructions through
`CLAUDE.md`. The repository also provides shared guidance for reviewing tests
and documentation in `.agents/skills/`.
