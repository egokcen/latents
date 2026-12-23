# Contributing to Latents

Thank you for contributing to Latents! Your time and effort are deeply
appreciated!

## Code of conduct

Everyone participating in this project is expected to uphold the
[Latents Code of Conduct](https://github.com/egokcen/latents/blob/main/CODE_OF_CONDUCT.md).
Please read it before getting started.

## New contributors

See the {doc}`Development workflow <workflow>` for environment setup, local checks,
and instructions for submitting changes to the NumPy branch.

If you haven't already, we strongly recommend checking out the
[user guide](../user_guide/index) for a conceptual overview of the project, including
its goals, design philosophy, and core methods.

New to collaborating and contributing with Git and GitHub? The
[GitHub Docs](https://docs.github.com/en) provide many
resources for getting acquainted with these tools. Here are a few entry points:

- [Set up Git](https://docs.github.com/en/get-started/git-basics/set-up-git)
- [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow)
- [Collaborating with pull requests](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests)

(types-of-contributions)=
## Types of contributions

There are many ways to meaningfully contribute to the Latents project. The types of
contributions we welcome include, but are not limited to, the following.

### Bug reports and fixes

Simply creating an Issue to point out a bug helps improve this project. If you already
have an idea on how to fix the bug, consider submitting a Pull Request - we might ask
you to submit one ourselves!

### Feature or method requests and enhancements

Enhancements can include API improvements, runtime improvements, or better support for
pre- and post-processing of data and model fits. At a larger scale, we might consider
additional statistical methods if they fit within the scope of this project.

### Documentation improvements

We strive to keep documentation comprehensive, clear, and correct. Reports of missing,
unclear, or incorrect documentation (including simple typos), and suggestions for
improvement are all welcome. See the {doc}`documentation guide <documentation>`
for help with docstrings, reference pages, gallery examples, and inline comments.

### API and usage tutorials

We welcome suggested improvements to the existing
[examples](../auto_examples/index).
Other cool usage examples, or tutorials on the statistical methods themselves are also
valuable contributions.

### Unit and integration tests

Add or update tests for bug fixes and changes in behavior. Contributions that
close gaps in existing coverage are also welcome. See
{doc}`Testing and scientific validation <testing>` for test selection,
numerical assertions, and examples of scientific checks.

### Benchmarks

Benchmarks can include runtime or statistical performance. For example, how well
does each method in Latents recover ground truth parameters as a function of number
of training samples?

See {doc}`benchmarks` for architecture details, how to run benchmarks, and how to
extend them for new methods.

## How to contribute

### Issues

We use [Issues](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/creating-an-issue)
to track work that needs to be done. When you open an issue, consider using an
[Issue Template](https://github.com/egokcen/latents/tree/main/.github/ISSUE_TEMPLATE).
We have Issue Templates for each of the [contribution types](types-of-contributions)
above.

### Pull requests

To add your contribution to the Latents project, create a
[Pull Request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/getting-started/helping-others-review-your-changes).
Check out our
[pull request template](https://github.com/egokcen/latents/blob/main/.github/PULL_REQUEST_TEMPLATE.md).
Keep pull requests and individual commits narrow in scope. A maintainer reviews
each pull request before merging it into `dev/numpy`. For pull requests targeting
that branch, GitHub Actions runs the {ref}`code checks <code-checks-and-linting>`,
test suite, and {ref}`documentation build <documentation-build>`.

### Changelog

We maintain a [CHANGELOG.md](https://github.com/egokcen/latents/blob/main/CHANGELOG.md) following
[Keep a Changelog](https://keepachangelog.com/) conventions. For user-facing changes,
add an entry under the `[Unreleased]` section:

- **Added** — new features
- **Changed** — changes to existing functionality
- **Deprecated** — soon-to-be removed features
- **Removed** — removed features
- **Fixed** — bug fixes
- **Security** — vulnerability fixes
