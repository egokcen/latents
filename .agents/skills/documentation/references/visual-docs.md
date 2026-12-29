# Rendered documentation conventions

Use a current build. Follow the [build instructions](../../../../docs/source/development/documentation.md#building-and-reviewing)
for the available Python environment. A read-only reviewer can ask the parent
agent to build the site. If only an older build is available, identify which
changes could not be verified.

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

Inspect a browser rendering for layout, mathematics, and diagrams. Page source
can contain unprocessed notation that renders correctly after scripts run.
Report layout problems only after observing overflow, clipping, or unusable navigation.
