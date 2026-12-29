# Docstring conventions

Use the
[documentation guide](../../../../docs/source/development/documentation.md#python-docstrings)
as the canonical style policy. Use this reference for audit judgment that is specific
to Python docstrings.

## Determine the public contract

Prioritize objects exported through package namespaces, listed in `__all__`, or used in
the user guide and examples. A name without a leading underscore is an audit candidate,
not proof that it is a supported public interface.

Private helpers generally need only enough documentation to explain non-obvious
assumptions. Do not require full public-interface sections for simple accessors or private
implementation details.

## Module and subpackage docstrings

Read the module docstring alongside the page that renders it. Check that it
describes the public namespace and that any additional introduction helps
readers understand the objects or choose among them.

## Compare signatures and docstrings

For each public callable:

1. Compare parameter names, order, types, and defaults with the signature.
2. Compare documented returns and exceptions with actual behavior.
3. Confirm array shapes and semantic dimensions against the implementation.
4. Check examples against current imports and construction patterns.

Equivalent type phrasing is acceptable. Examples include `int | None` in a signature and
`int or None` in a NumPy-style docstring, or `list[Callback]` and `list of Callback`.
Report only inconsistencies that could mislead a caller or break rendered documentation.

Use the guide's table of expected sections for each object type. For a
dataclass, check the rendered page before attributing repeated field descriptions
to the docstring. The [Sphinx member selection](source-docs.md#member-selection)
can also cause duplication.

## Check references and inline code

- Use Sphinx roles for documented classes, methods, functions, and modules when a
  clickable reference helps the reader.
- Use a fully qualified target where short names are ambiguous. A leading tilde may
  shorten the displayed name.
- In descriptive prose, use backticks for parameters, attributes, shapes, and
  literals. Ordinary names and types in structured fields need no extra markup.
- Wrap shapes containing starred dimensions in inline code, such as
  `(*sample_shape, observation_dim)`. Otherwise, reStructuredText may interpret the
  asterisks as emphasis markers.
- Treat searches for snake-case or CamelCase terms only as candidate discovery. Natural
  prose and established scientific notation are not formatting violations.

## Scientific terminology

Define acronyms on first use in a document or self-contained section. Standard symbols
such as `mu`, `sigma`, `alpha`, and `beta` are acceptable when their meaning is clear from
the mathematical context. Use [terminology.md](terminology.md) for project terms and
semantic dimension names.
