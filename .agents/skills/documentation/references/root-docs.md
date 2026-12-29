# Root documentation

Check each document against its purpose and the audience that will read it.
Use the [development workflow](../../../../docs/source/development/workflow.md)
for contributor commands and the [contributing guide](../../../../docs/source/development/contributing.md)
for submission and changelog policies.

## README

The [README](../../../../README.md) also serves as the package description on
the Python Package Index (PyPI). Review both reading contexts.

- Check installation instructions against the published package and the Python
  requirements in [pyproject.toml](../../../../pyproject.toml). Distinguish a
  released interface from changes available only in the checkout.
- Run the quick start from its first import in a fresh process. Check the printed
  output and its interpretation. For a factor model, distinguish a change in
  column order or sign from a change in the recovered structure.
- Use fenced code blocks with a language identifier. Separate expected output
  from copyable commands.
- Use absolute links and image URLs that also work on PyPI. Check that links to
  versioned documentation describe the interface readers can install.
- Compare the project name, license, repository links, and badges with the
  package metadata and the files they describe.

## Contributor instructions

Keep [CONTRIBUTING.md](../../../../CONTRIBUTING.md) a short entry point to the
contributing guide. Check commands in root files against the environment and
dependency groups specified in the development workflow. For example, a
documentation build requires additional dependencies beyond the test group.

## Changelog

Apply the [changelog policy](../../../../docs/source/development/contributing.md#changelog)
to the user-visible difference from the previous release. A series of internal
refactors may warrant a single entry describing how a workflow changed. For a
breaking change, identify the affected interface and the replacement when one
exists.

Check the section headings and comparison links in
[CHANGELOG.md](../../../../CHANGELOG.md) against the release history. Preserve
historical descriptions of earlier interfaces when reviewing a new release.
