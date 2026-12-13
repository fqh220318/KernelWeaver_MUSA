---
id: "musa-contract"
title: "Contract checklist for an uncovered MUSA operator"
type: "contract"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
tags: ["contract", "checklist"]
sources: ["source-musa-pg-ch05-execution", "source-musa-pg-ch05-async", "source-musa-pg-ch05-sync"]
applicability: ["Any operator family for which no specialized MUSA page matched."]
advice:
  - "No specialized operator page matched. Derive dtype, layout, broadcasting, indexing, state updates and synchronization from the supplied task; request a primary MUSA source before inventing an algorithm."
  - "MUSA kernel launches are asynchronous with the host; consume results only after an explicit host/device synchronization, and do not assume a barrier coordinates independent blocks."
  - "Validate a minimal correct candidate before performance work, then measure the complete operation with consistent warmup and timing."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---

Check input and output dtypes, strides, broadcasting, state mutation, indexing width, aliasing and synchronization. Derive the execution configuration from the current task rather than from an example. A block barrier synchronizes only the threads of that block; independent blocks must not rely on each other's ordering.

This page is a review procedure for uncovered operators, not specialized MUSA coverage. An operator with no matching specialized page must remain visible in coverage reports.
