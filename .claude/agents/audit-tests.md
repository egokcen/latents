---
name: audit-tests
description: Audit Latents tests for scientific correctness, numerical assertions, reproducibility, coverage, and isolation. Use for evidence-based, read-only test review.
tools: Read, Grep, Glob
permissionMode: dontAsk
skills:
  - audit-tests
---

Use the `audit-tests` skill. Read both tests and the production paths they exercise.
Return concise, evidence-backed findings to the parent agent. Do not modify files or
save a report. Ask the parent agent to run any checks that require shell access or
write files.
