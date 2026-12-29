# Test audit procedure

## 1. Establish scope

- Record the requested tests, source files cross-referenced, commands run, exclusions,
  and relevant coverage data.
- Inspect `conftest.py` files and helper modules that affect the selected tests.
- Map tests to behavior through imports, fixtures, and call paths. Do not assume that
  matching filenames prove coverage.

## 2. Gather evidence

- Read both the test and the implementation before judging adequacy.
- Run the smallest relevant test or coverage command when permissions allow. Record the
  command and exit status. Do not imply that a command ran when it did not.
- Use searches only to identify candidates. A regex match is not a finding.
- Check whether another test already verifies the behavior. For benchmark code,
  use the [separate benchmark report](../../../../docs/source/development/testing.md#inspect-coverage).
  Verify which tests produced the data before inferring a gap from a missed line.
- Consolidate repeated symptoms under one root-cause finding.

## 3. Check registry

The listed severity is the default. Adjust it only when demonstrated impact warrants a
change, and explain the adjustment.

### Numerical behavior

| Rule | Severity | Report when |
|---|---|---|
| `TST-NUM-001` | High | A tolerance can conceal a meaningful regression or reject valid numerical variation |
| `TST-NUM-002` | Medium | Exact comparison of floating-point values can reject valid rounding differences |
| `TST-NUM-003` | Medium | A test misses a required property such as finiteness, symmetry, shape, data type, device, or gradient behavior |
| `TST-NUM-004` | Medium | A test assumes convergence behavior the algorithm does not guarantee |

**Floating-point comparisons.** Check what `torch.testing.assert_close` already
verifies before asking for additional assertions. Judge tolerances against the
operation, data type, and expected scale. Near zero, check the absolute tolerance.
Exact comparisons can be appropriate for structurally masked zeros, saved tensor
values, and exact continuation under the same execution settings.

**Gradients.** Check whether the test verifies that gradients reach an input,
their numerical accuracy, or both. A finite, nonzero gradient can still have the
wrong sign. Look for an independent derivative or a finite-difference check
such as `torch.autograd.gradcheck` where accuracy matters. For a mask, check
both active and inactive entries so a disconnected calculation cannot pass
simply by returning zeros. Respect deliberate gradient boundaries such as
the solver's use of `torch.no_grad()`.

### Randomness and reproducibility

| Rule | Severity | Report when |
|---|---|---|
| `TST-RNG-001` | Medium | A test depends on global random state or changes it in a way that can affect other tests |
| `TST-RNG-002` | High | Random behavior can produce an irreproducible failure or bypass the intended assertion |
| `TST-RNG-003` | Medium | A test of seed or generator propagation would still pass if the implementation ignored it |

Trace each random draw to its seed or local generator, including draws in
fixtures. Benchmark tests may derive several PyTorch or NumPy streams from one
seed. Check which inputs should be shared across conditions and which should
vary independently.

For a statistical assertion, check the fixed seed, sample size, and rationale
for the tolerance. Replaying the same draws can verify reproducibility, but
cannot establish that the draws follow the intended distribution.

### Reference calculations and behavioral coverage

| Rule | Severity | Report when |
|---|---|---|
| `TST-ORC-001` | High | A reference calculation used to establish correctness would reproduce the same defect as the implementation |
| `TST-COV-001` | High | A test's name or stated contract is not actually verified |
| `TST-COV-002` | Medium | A value-producing behavior is protected only by a shape or no-exception assertion |
| `TST-COV-003` | Medium | The implementation and available tests show a material behavior or branch is unprotected |

Judge independence against the question the test asks.

- **Composition.** Comparing `model(observations)` with
  `model.posterior(observations).mean` can verify what the model returns. Look
  elsewhere for an independent check of the posterior calculation.
- **Scientific recovery.** Check which quantities the simulation makes
  identifiable. Matching signs and column order cannot resolve arbitrary
  rotations. A subspace comparison may better capture the intended claim.
- **Continuation.** A checkpoint round trip can preserve every field while a
  resume bug changes later iterations. Check whether the resumed solver history
  and fitted values match an uninterrupted run from the same initialization.
- **Benchmarks.** A small test can verify that precision comparisons use the
  same data or that a failed fit is counted correctly. Performance trends and
  recovery across problem sizes belong in the studies themselves.

Indirect coverage is sufficient when the assertion would catch the regression.
Plotting tests can inspect the relevant Matplotlib objects directly.

### Isolation, failures, and runtime

| Rule | Severity | Report when |
|---|---|---|
| `TST-ISO-001` | High | Shared mutable fixtures, global state, or test ordering can change outcomes |
| `TST-ISO-002` | Medium | A test relies unnecessarily on the working directory, wall-clock timing, or files outside pytest temporary paths |
| `TST-ERR-001` | Medium | A material documented error or warning path is untested |
| `TST-PERF-001` | Medium | A convergence-oriented or materially expensive model fit runs in the fast suite |
| `TST-STR-001` | Low | Repetition or control flow materially obscures which cases ran or allows zero assertions |

Check whether the `fit` marker applies through the test, class, or module.
Include fits triggered by fixtures. A small fit capped at a few iterations
can stay in the fast suite.
When setup changes process-wide settings such as PyTorch's thread count, check
that they are restored even on failure.

Do not require `match` on every `pytest.raises` call. Require it when message text is part
of the contract or distinguishes multiple branches with the same exception type. Loops,
conditionals, classes, and section comments are not findings by themselves. Leave unused
imports and formatting to Ruff.

## 4. Assign confidence

- **High**: directly reproduced or proven from the test and production path
- **Medium**: strong evidence remains but one relevant condition could not be verified
- **Low**: investigate further or record as a limitation rather than a finding

Use one severity scale:

- **Blocker**: a demonstrated merge or release blocker
- **High**: a likely escaped correctness failure or seriously unreliable test signal
- **Medium**: a material coverage, reproducibility, or maintainability weakness
- **Low**: a localized improvement with limited risk

Do not create informational findings. Put useful context in the scope or residual-risk
section.

## 5. Return findings

Use sequential finding identifiers local to the response and stable rule codes from the
registry above.

```markdown
## Scope

- Target:
- Test files inspected:
- Source files cross-referenced:
- Commands run:
- Exclusions or limitations:

## Findings

### TST-001: Brief title

- Rule: TST-ORC-001
- Severity: High
- Confidence: High
- Location: `tests/path/test_module.py:42`
- Evidence: Concise evidence from the test and production path.
- Impact: Concrete regression that could escape or valid behavior that could fail.
- Recommendation: Specific next action.

## Residual risk

- Areas not evaluated:
```

If there are no material findings, say so directly and retain the scope and limitations.
Add a severity summary only when it improves navigation through several findings.
