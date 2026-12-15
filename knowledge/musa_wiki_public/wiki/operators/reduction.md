---
id: "musa-reduction"
title: "Reduction axes and layout"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["reduction"]
tags: ["reduction"]
priority: 60
sources: ["source-torch-ops", "source-musa-practices"]
applicability: ["Sum, mean, minimum and maximum reductions; cumulative scans are a separate contract (see scan.md) and are not covered by the cited reduction sources."]
advice:
  - "Preserve reduced axes, retained dimensions and dtype rules."
  - "Reduce in registers first, combine block partials through shared memory, then write the block result to global memory."
  - "Insert a block barrier between shared-memory stages; a block barrier cannot coordinate independent blocks."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
The public MUSA guide's reduction example explains that a tree reduction over global memory is unsafe without synchronization, then presents the shared-memory variant with a block barrier between stages. Registers are the fastest storage, shared memory the practical block-communication level, and global memory the slowest, so partial results should be combined before the final global write. Read actual strides before assigning lanes to input or output axes.
