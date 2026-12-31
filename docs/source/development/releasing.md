(releasing-latents)=

# Releasing Latents

A release starts with a pull request (PR) that brings the release notes,
citation, and benchmark results up to date. Once the PR is merged, pushing
a version tag such as `v0.0.6` starts publication to the Python Package Index
(PyPI) and GitHub.
Review the package and documentation before pushing the tag.

The examples use version `0.0.6`. Substitute the version you plan to release
and run the commands from the repository root.

## Prepare the release

Once the changes intended for the release have reached `main`, start with
a clean working tree and no local-only commits on `main`. Update `main`
and create the release branch.

```sh
git switch main
git pull --ff-only
git rev-parse HEAD
git switch -c chore/release-v0.0.6
```

The `--ff-only` option lets Git advance `main` without creating a merge
commit. If the local and remote histories have diverged, Git stops so you
can inspect the differences. Save the commit ID printed by
`git rev-parse HEAD`. If you refresh any benchmarks, you'll use it to
check that you're running the same code.

Review the changes since the previous release, including any changes to
supported Python versions, dependencies, or licensing. Check that the
package metadata in `pyproject.toml` reflects them. Latents uses
`hatch-vcs` to derive the package version from the Git tag.

**Release notes.** Review the `[Unreleased]` entries in `CHANGELOG.md`.
For each breaking change, explain which analyses are affected and how to
adapt them. For example, if a function moved, show the old and new imports.

Move the entries under a dated heading such as `## [0.0.6] - YYYY-MM-DD`,
leaving an empty `[Unreleased]` section above it. The release workflow uses
the dated section as the GitHub release notes. At the bottom of the file,
update the links that show the changes between versions on GitHub.

- Change the comparison for `[Unreleased]` to `v0.0.6...HEAD`.
- Add a link for `[0.0.6]` comparing `v0.0.5...v0.0.6`.

**Citation.** In `CITATION.cff`, set `version: 0.0.6` and use the same
release date as the changelog for `date-released`. Check that `license`
matches the license for this release.

(release-benchmarks)=
## Decide which benchmarks to refresh

The {doc}`Benchmark Gallery </auto_benchmarks/index>` helps readers judge
what to expect from Latents. Review whether the published results still
support the conclusions on each page.

- A new fitting algorithm may warrant repeating both recovery and runtime
  studies.
- An optimization that preserves the fitted results may only require new
  timing measurements.
- A documentation correction may leave all measurements relevant.

Keep the original version and commit in each retained study's manifest.
If all results remain representative, skip to {ref}`release-validation`.

### Measure the release before tagging

Run the studies before tagging so the stable documentation includes the
reviewed results at release. Use a **separate, clean checkout** of the
`main` commit recorded above. Each study's manifest records that commit
alongside the version of Latents you installed.

Before building, check that `git status --short` prints nothing and that
`git rev-parse HEAD` prints the commit ID you saved when creating the
release branch.

```sh
git status --short
git rev-parse HEAD
```

The tag doesn't exist yet, so supply the intended version for this build
only. Install the locked benchmark dependencies and then the wheel built
from that checkout.

```sh
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.6 uv build --wheel
uv sync --locked --group benchmark --no-install-project
uv pip install --no-deps dist/latents-0.0.6-py3-none-any.whl
uv run --no-sync python -c \
    "import latents; print(latents.__version__, latents.__file__)"
```

Check that the version is `0.0.6` and the import path points into
`site-packages`. Keep `--no-sync` on each benchmark command so uv leaves
the installed wheel in place. Here is an example for the recovery study.

```sh
uv run --no-sync python -m benchmarks gfa recovery \
    --output benchmarks/results/recovery-0.0.6
```

See {doc}`Running benchmarks <benchmarks/running>` for the study options.
Check the version and commit in each new manifest. Follow the
{ref}`Gallery refresh instructions <refresh-benchmark-gallery>` to review
the measurements and bring the summaries and manifests into the release
branch. Rebuild the figures and check the accompanying interpretations.

(release-validation)=
## Validate the release

Back on the release branch, run the {doc}`development checks <workflow>`,
including the tests, pre-commit checks, and documentation build. Start with
an empty `dist/` directory so you can identify both files from this build.

```sh
SETUPTOOLS_SCM_PRETEND_VERSION=0.0.6 uv build
uv run --no-project python .github/scripts/validate_release.py 0.0.6
```

The validator checks the citation version, the changelog section, and the
metadata inside the wheel and source distribution. Read the release notes
it prints. Then try the wheel in an isolated environment to catch imports
that only work in a development installation.

```sh
uv run --isolated --no-project --with dist/*.whl python -I -c \
    "import latents; from latents.gfa import GFAModel; print(latents.__version__)"
```

Expect `0.0.6`. Commit the reviewed changes and open the release PR against
`main`. Summarize the checks and any benchmark refreshes. Before merging,
check whether the package code, dependencies, or study design have changed
since you ran the benchmarks. Rerun any studies those changes could affect.

## Publish the release

After the automated checks and maintainer review pass, squash-merge the
release PR. Copy the commit ID shown on the merged PR. That commit includes
the release notes, citation, and any refreshed benchmark results. Compare
it with the latest commit on `main`.

```sh
git switch main
git pull --ff-only
git log -1 --oneline
```

Another PR may have merged in the meantime. If the later changes are for
a future release, keep the tag on the release PR's commit. If they belong
in this release, update the release notes and repeat the affected checks
before tagging.

```{warning}
Pushing the tag starts publication. Replace `RELEASE_COMMIT` with the ID
of the commit you reviewed for publication.
```

```sh
git tag v0.0.6 RELEASE_COMMIT
git push origin v0.0.6
```

The release workflow reruns the automated checks, builds both distributions
from the tag, validates the metadata, and tests the wheel installation.
GitHub Actions then publishes the package to PyPI and creates the GitHub
release in separate jobs.

## Verify publication

- **PyPI.** Check the version, package description, and both distribution
  files. Try a fresh installation of the published version.
- **GitHub.** Check the release notes and attached distributions.
- **Read the Docs.** Check that `stable` serves the tagged documentation
  and `latest` reflects `main`. Inspect the Gallery pages for any refreshed
  studies.

```sh
uv run --isolated --no-project --with latents==0.0.6 python -I -c \
    "import latents; print(latents.__version__)"
```

If one publication job fails, check what is already available on both
services before retrying. For example, if the PyPI upload succeeded
and the GitHub release failed, retry only the GitHub release job.
