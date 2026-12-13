---
id: "musa-pooling"
title: "Pooling as local reduction"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["maxpool", "avgpool"]
tags: ["maxpool", "avgpool", "pooling", "adaptive-pooling"]
priority: 52
sources: ["source-musa-pg-ch09-reduction", "source-musa-pg-ch09-reduction-shared", "source-musa-pg-ch09-memory"]
applicability: ["Max, average and adaptive pooling over 1D, 2D or 3D windows; preserve window, stride, padding and count-include-padding semantics from the reference."]
advice:
  - "Treat each pooling window as a local reduction: max and min are valid reduction operators and average is a sum divided by the window size; read the exact semantics from the reference."
  - "Reduce partial values in registers, combine block partials in shared memory, and let one thread write the final value; synchronize between shared-memory stages."
  - "Arrange the thread-to-window mapping so global reads are coalesced, and vectorize where the window layout permits."
  - "The cited guide has no dedicated pooling section; this page composes its public reduction and memory guidance."
acceptance: ["Validate window, stride, padding and output-shape semantics against the reference before timing; retain a change only after measured validation."]
---

Pooling maps a window of inputs to one output. Max pooling takes the maximum over the window, min pooling the minimum, and average pooling the sum divided by the window size, so the same reduction machinery applies. The public MUSA guide's reduction example combines elements in registers and shared memory before writing one result per block, and its memory section asks for coalesced global reads. Adaptive pooling derives window boundaries from input and output sizes, so boundary handling must follow the reference instead of a fixed window. This page is an inferred composition: the cited guide has no dedicated pooling section.
