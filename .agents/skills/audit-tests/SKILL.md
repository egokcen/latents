---
name: audit-tests
description: Audit Latents package and benchmark tests for scientific correctness, numerical and gradient checks, reproducibility, independent reference calculations, coverage, isolation, failure paths, and fit markers. Use for read-only reviews that compare tests and fixtures with the implementation. Do not use to write tests, fix failures, or review documentation.
---

# Audit tests

Perform a read-only review. Return findings in the conversation. A delegated
reviewer asks the parent agent to run checks that exceed its permissions. The
agent working directly with the user saves a report only on explicit request.

Before auditing:

1. Read the testing policy in
   [`docs/source/development/testing.md`](../../../docs/source/development/testing.md).
2. Read [audit-procedure.md](references/audit-procedure.md) for the check registry,
   scientific-testing heuristics, and response format.

For each candidate finding, identify a specific defect the test could miss or
a valid result it could reject. Check the implementation and related tests
before reporting it.
