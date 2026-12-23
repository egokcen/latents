# Contributing

Latents welcomes contributions to its NumPy implementation on `dev/numpy`.
You can report a problem, improve an example, add a test, or propose a new
method. Everyone participating in the project is expected to follow the
[Latents Code of Conduct](https://github.com/egokcen/latents/blob/main/CODE_OF_CONDUCT.md).

## Report a problem or propose a change

Search the [existing issues](https://github.com/egokcen/latents/issues) first.
If you [open an issue](https://github.com/egokcen/latents/issues/new/choose),
choose the closest template and mention `dev/numpy`.

- **Bug reports.** Describe what you expected and what happened. Include a
  small example that reproduces the problem and the version or commit you used.
  For a numerical problem, include the input shapes and random seed if relevant.
- **Documentation feedback.** Link to the page or name the Python object.
  Explain what you were trying to do and where you got stuck.
- **New methods and substantial changes.** Discuss the scientific goal,
  proposed interface, and how to check the results before implementing the
  full change. The [user guide](../user_guide/index.md) and
  [package architecture](architecture.md) describe the existing methods
  and shared components.

## Prepare a pull request

Follow the [development workflow](workflow.md) to set up a local environment,
run checks, and open a pull request (PR) against `dev/numpy`. Keep each PR
focused on one change that a maintainer can review on its own. Use the
repository's PR template to explain the motivation, link related issues, and
summarize what you checked. Identify any work you plan to submit separately.

Choose evidence that helps a reviewer evaluate the change.

- For a bug fix, add a test that reproduces the failure before the fix.
- For a numerical change, explain how you established the expected result.
  For example, compare an inference update with a hand calculation on a small
  dataset. See [testing and scientific validation](testing.md).
- For a performance claim, describe the comparison and the conditions under
  which you measured it. See [benchmarks](benchmarks.md).
- For changes to public behavior, update the affected docstrings, reference
  pages, and examples. Follow the [documentation guide](documentation.md)
  to build and inspect the result.

## Review

A maintainer reviews the proposed behavior, the evidence for it, and how the
change fits the NumPy implementation. For example, when adding a method,
look for existing data containers and validation helpers you can reuse.
Explain any differences in behavior that the method requires.

GitHub Actions runs code checks, the test suite, and the documentation build
for PRs targeting `dev/numpy`. Address review comments and check failures
before merging. When you push revisions, summarize what changed and flag
any questions that still need discussion.

## Changelog

Record user-facing changes in `CHANGELOG.md` under `[Unreleased]`. On
`dev/numpy`, this section tracks changes available from the branch. It
does not imply a scheduled package release.

Use the appropriate [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
category (`Added`, `Changed`, `Deprecated`, `Removed`, `Fixed`, or `Security`).
Describe the effect on users and any action they need to take. For example,
if a default changes, give the old and new values and explain how to retain
the previous behavior. Changes confined to tests, internal refactoring, or
contributor instructions usually need no entry.
