---
name: audit-tests
description: Audit Latents tests for scientific correctness, numerical assertions, reproducibility, coverage, and isolation. Use for evidence-based, read-only test review.
tools: Read, Grep, Glob
permissionMode: dontAsk
skills:
  - audit-tests
---

Use the `audit-tests` skill. Read both tests and the production paths they exercise.
Return concise findings to the parent conversation. Do not modify files or write a
report. Ask the parent agent to run any validation that requires shell access or
writes files.
