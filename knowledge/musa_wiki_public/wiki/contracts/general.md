---
id: "musa-contract"
title: "Contract checklist for an uncovered operator"
type: "contract"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
tags: ["contract"]
sources: ["source-musa-programming", "source-musa-practices"]
applicability: ["Any operator family for which no specialized MUSA page matched."]
advice:
  - "No specialized operator page matched. Derive semantics from the supplied task and request additional primary documentation before inventing an operator algorithm."
  - "Kernel launches are asynchronous with the host; consume results only after an explicit synchronization."
  - "A block barrier coordinates only its own block; independent blocks must not rely on each other's order."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Check input and output dtypes, strides, broadcasting, state mutation, indexing width, aliasing and synchronization. Validate a minimal candidate before performance work. Measure the full operation with consistent warmup and timing.

This page supplies a review procedure, not specialized coverage. An uncovered operator must remain visible in coverage reports.
