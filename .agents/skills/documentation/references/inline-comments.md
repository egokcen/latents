# Inline comments

Use the [inline comment guidance](../../../../docs/source/development/documentation.md#inline-comments)
for source code, tests, and benchmarks. Read the surrounding calculation before
judging whether a comment would help.

## Tensor shapes

Trace the input and output shapes through a non-obvious broadcast, reshape, or
matrix product. Check which axes represent observations, latent variables,
groups, or independent draws. Two axes of the same length can still play
different roles.

For example, a comment can explain why the offset needs a singleton axis when
each simulated dataset contains many samples.

```python
# Share each dataset's offset across its samples.
# offset: (n_datasets, observation_dim) -> (n_datasets, 1, observation_dim)
# mean: (n_datasets, n_samples, observation_dim)
mean = signal + offset[:, None, :]
```

Use the names and shape convention of the surrounding code. An existing
docstring or a nearby comment may already explain the transformation.

## Numerical choices

Look for thresholds, tolerances, and constants whose purpose a reader would
have to infer. A helpful explanation might connect a statistical tolerance to
the sampling variability expected for the number of draws, or explain which
numerical failure a variance floor prevents. Check the rationale against the
calculation before suggesting a comment.

## Maintenance notes

Check whether a comment still describes the current algorithm and assumptions.
For a `TODO` or `FIXME`, identify the outstanding work. If it references an
issue, verify the resolution before concluding that the note is stale.
