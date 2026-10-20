# Contributing

Contributions to Latents can improve its scientific methods, software implementation,
tests, documentation, examples, and benchmarks. This page explains how to propose and
submit a change. See the {doc}`development workflow <workflow>` to prepare an
environment and validate an implementation. See {doc}`testing and scientific
validation <testing>` for the project's testing conventions.

## Code of conduct

Everyone participating in this project is expected to uphold the
[Latents Code of Conduct](https://github.com/egokcen/latents/blob/main/CODE_OF_CONDUCT.md).
Please read it before getting started.

## Before contributing

The {doc}`user guide </user_guide/index>` provides the scientific concepts and current
model behavior that contributions should preserve. For substantial new methods,
architectural changes, or public-interface changes, open an issue before investing in
a complete implementation so that the intended scope and design can be discussed.

New to collaborating and contributing with Git and GitHub? The
[GitHub Docs](https://docs.github.com/en) provide many
resources for getting acquainted with these tools. Here are a few entry points:

- [Set up Git](https://docs.github.com/en/get-started/git-basics/set-up-git)
- [GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow)
- [Collaborating with pull requests](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests)

(types-of-contributions)=
## Types of contributions

The project welcomes several forms of contribution.

### Bug reports and fixes

Bug reports are valuable even when they do not include a proposed fix. Describe the
observed behavior, expected behavior, and a minimal reproduction when possible.

### Feature or method requests and enhancements

Enhancements can include public-interface improvements, numerical or runtime
improvements, analytical tools, and additional statistical methods that fit the scope
of the library.

### Documentation improvements

Reports of missing, unclear, or incorrect documentation are welcome. Contributions can
also improve the {doc}`examples gallery </auto_examples/index>` with representative,
executable scientific workflows.

### Unit and integration tests

Bug fixes and feature enhancements should include tests for the behavior they change.
Independent improvements to scientific, numerical, and failure-path coverage are also
valuable.

### Benchmarks

Benchmarks can evaluate computational performance or scientific recovery across
controlled conditions.

See {doc}`benchmarks` for the principles used to design performance and scientific-
recovery studies.

## How to contribute

### Issues

Use [GitHub Issues](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/creating-an-issue)
to report problems or propose work. Select the relevant
[issue template](https://github.com/egokcen/latents/tree/main/.github/ISSUE_TEMPLATE)
when one applies.

### Pull requests

Submit code and documentation through a
[pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/getting-started/helping-others-review-your-changes).
Keep each pull request focused and follow the repository's
[pull-request template](https://github.com/egokcen/latents/blob/main/.github/PULL_REQUEST_TEMPLATE.md).
Automated checks and maintainer review must complete before a change can be merged. See
{ref}`code-checks-and-linting`, {doc}`testing and scientific validation <testing>`, and
{doc}`documentation <documentation>` for the corresponding local checks.

### Artificial intelligence-assisted review

External pull requests receive an automated initial review covering code quality,
potential bugs, performance, security, and test coverage. A human maintainer also
reviews each change.

You can mention `@claude` in any issue or pull-request comment to ask questions or
request assistance.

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

The release workflow uses this entry when preparing GitHub release notes.
