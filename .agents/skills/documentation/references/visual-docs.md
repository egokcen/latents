# Rendered documentation conventions

Audit rendered HTML only when a current build is available or the requesting agent can
produce one with:

```sh
uv run sphinx-build -W -b html docs/source docs/_build/html
```

If the build cannot be run, state the build age or absence as a limitation. Do not infer
visual correctness from source markup alone.

## Inspection priorities

Inspect representative user journeys and page types:

- project landing page
- installation or getting-started page
- representative core-concept and model-guide pages
- principal example gallery page
- main model API page
- a dataclass or configuration API page
- developer guide and its contributor workflows
- Benchmark Gallery and its figures and tables

For every reported visual finding, capture direct evidence from the rendered page or
HTML. Check:

- every intended source page has a rendered destination
- mathematical notation is rendered rather than exposed as raw LaTeX
- local image and gallery references resolve to existing assets
- diagrams, admonitions, and in-page navigation render clearly
- signatures, tables, code blocks, and navigation remain usable at representative widths
- related-reading sections remain focused enough to scan

Long signatures, large tables, and raw LaTeX-like strings are candidates, not findings.
Report layout problems only after observing overflow, clipping, or unusable navigation.
