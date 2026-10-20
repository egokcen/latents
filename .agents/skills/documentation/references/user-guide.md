# User guide conventions

Guidance for conceptual user guides and other narrative documentation in
`docs/source/`.

## Documentation roles

Keep each documentation area focused on its primary question:

| Area | Primary question |
|---------|------------------|
| User guide | How do I begin, what does the model assume, and how should I interpret its results? |
| Examples gallery | What does a complete scientific workflow look like in executable code and figures? |
| API reference | What public objects exist, and what do their arguments and returns mean? |
| Benchmarks | How does the implementation scale, and when does it recover known structure? |
| Developer guide | How is Latents implemented, tested, extended, and maintained? |

Avoid duplicating a complete workflow or object reference in the user guide. Explain
the concept or decision there, then link to the examples gallery or API reference for
the corresponding details.

## Audience and scope

Write first for researchers who want to analyze data correctly, including readers who
are not machine-learning specialists. Preserve enough mathematical and probabilistic
precision for computational researchers to understand assumptions and extend a
workflow.

Use neuroscience as a motivating domain where useful, but keep explanations applicable
to grouped, multi-view, and multimodal datasets more generally.

Document implemented public behavior. Do not present planned models or speculative
interfaces as current functionality. Put package architecture and extension mechanics
in developer documentation.

## Progressive disclosure

Present a topic in this order when the content supports it:

1. State the scientific question or practical motivation.
2. Introduce the central intuition.
3. Define the mathematical or probabilistic object.
4. Explain practical consequences, limitations, and interpretation.
5. Link to complete examples and exact API details.

This order is a guide, not a required page template. Omit layers that do not help the
reader.

## Narrative flow

Treat narrative structure as adaptable editorial guidance rather than a fixed
template.

- Motivate a scientific question or practical decision before explaining its
  mechanics.
- Use transitions to show why the next concept follows. Do not make the reader infer
  the connection between adjacent sections or paragraphs.
- Use short paragraph headings when a dense section moves among several distinct
  ideas.
- Prefer a concise, concrete example when abstract terminology would require a reader
  to reconstruct the intended meaning.
- Define specialized terms on first use. Replace internal project language and
  software-engineering jargon when plainer language is equally precise.
- Distinguish firm requirements, such as documented public behavior or buildable
  cross-references, from stylistic suggestions that should adapt to the topic.

## Code, mathematics, and interpretation

- Use short code fragments when they clarify a concept, choice, or returned object.
  Keep complete procedural workflows in the examples gallery.
- Introduce notation before relying on it. Pair equations with a concise explanation of
  what the quantities mean scientifically.
- Explain statistically subtle outputs close to the code or equation that produces
  them. Do not leave interpretation entirely to another page.
- Distinguish model assumptions, approximate inference, concrete samples, and
  post-processing choices.
- Use diagrams when relationships or data flow are materially clearer than in prose.

## Page structure and links

Split a long guide when its sections correspond to distinct user tasks and can be read
independently. Keep closely coupled concepts together even when that produces a
substantial page.

Use concise, descriptive link text. Place cross-references near the concept they
support. A final **Further reading** section should contain a small, curated set of
useful next destinations rather than repeating every related page.

Avoid language tied to the documentation's construction history, such as promises that
content will be added later. Describe the current workflow directly.
