# Narrative documentation

Editorial guidance for the user and developer guides, examples gallery, and
benchmark gallery. Adapt it to the reader and the purpose of the page.

## Documentation roles

Each documentation area serves a different reader need.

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

Researchers reading or contributing to Latents may know the scientific problem
well and have little experience with machine learning or software engineering.
Define specialized terms on first use. Preserve enough mathematical detail for
readers to understand assumptions and extend a workflow.

Use neuroscience as a motivating domain where useful, but keep explanations applicable
to grouped, multi-view, and multimodal datasets more generally.

Document implemented public behavior. Do not present planned models or speculative
interfaces as current functionality. Put package architecture and extension mechanics
in developer documentation.

## Purpose and voice

Orient readers to what the page will help them understand or do. Match the
opening to the breadth of the topic. A focused example can open with a specific
research question. A design guide may need to establish the broader purpose
before introducing one study or implementation.

Choose the voice that serves the reader's task. Make shifts clear when a page
serves several purposes.

- **Concepts and design.** Explain why a choice matters. Use a Latents example
  to illustrate the reasoning and clarify which choices depend on that example.
  For instance, holding the total feature count fixed helps isolate the effect
  of grouping. The particular number of features belongs to the study.
- **Procedures.** Give direct instructions and explain how readers can tell
  whether a step succeeded. Distinguish required steps from optional advice.
- **Project conventions.** State requirements explicitly. Keep editorial
  suggestions flexible.
- **Findings.** Describe what the measurements show before interpreting them.
  Distinguish observed trends from theoretical expectations and possible causes.

When reviewing a draft, read across section boundaries. Can readers tell when
the text moves from describing an existing study to recommending an approach
for their own work?

## Progressive disclosure

For a conceptual explanation, the following progression often works well.

1. State the scientific question or practical motivation.
2. Introduce the central intuition.
3. Define the mathematical or probabilistic object.
4. Explain practical consequences, limitations, and interpretation.
5. Link to complete examples and exact API details.

Adapt the order and omit steps that do not help the reader.

## Narrative flow

- Use transitions to show why the next concept follows. Do not make the reader infer
  the connection between adjacent sections or paragraphs.
- Use short paragraph headings when a dense section moves among several distinct
  ideas.
- Prefer a concise, concrete example when abstract terminology would require a reader
  to reconstruct the intended meaning.
- Replace internal project language and software-engineering jargon when plainer
  language is equally precise.

## Code, mathematics, and interpretation

- Use short code fragments when they clarify a concept, choice, or returned object.
  Keep complete analysis workflows in the examples gallery and contributor
  procedures in the developer guide.
- Introduce notation before relying on it. Pair equations with a concise explanation of
  what the quantities mean scientifically.
- Check equations against the implementation. Verify which quantities are estimated,
  transformed, selected, and aggregated. Choose notation that makes the scientific
  comparison easy to see.
- Place numerical examples where readers can follow how the values were calculated.
  Omit examples that add arithmetic without improving intuition.
- Explain statistically subtle outputs close to the code or equation that produces
  them. Do not leave interpretation entirely to another page.
- Distinguish model assumptions, approximate inference, concrete samples, and
  post-processing choices.
- For quantitative comparisons, explain what varied, what stayed fixed, which
  results contributed to a summary, and what any uncertainty bands represent.
  Include the details that affect how readers interpret the comparison.
- Match the reach of a claim to the evidence. A single case can illustrate how
  an outcome arises. Estimating how often it occurs calls for observations
  representative of the population or conditions of interest.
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
