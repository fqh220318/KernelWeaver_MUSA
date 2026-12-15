---
id: "musa-elementwise"
title: "Elementwise activation expressions"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["elementwise"]
tags: ["elementwise"]
priority: 40
sources: ["source-torch-activation", "source-musa-practices"]
applicability: ["Elementwise expressions including activation compositions; inspect broadcasting and aliasing."]
advice:
  - "Keep slopes, approximation modes and in-place requirements; confirm dtype and out behavior against the reference program."
  - "SiLU is the input multiplied by its sigmoid."
  - "Vectorize adjacent element reads and keep thread-to-element mapping coalesced; reduce divergent branches where the expression permits."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
The public MUSA guide recommends vectorized reads, coalesced access and fewer divergent branches. Implementation inference: a pure pointwise pass has no inter-thread data reuse, so shared-memory staging is not indicated by the cited contracts; the launch geometry still has to respect the per-block resource limits. Evaluate fusion only within the permitted expression, handle remainders for vectorized access, and preserve the exact activation contract from the reference program.
