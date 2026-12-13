---
id: "musa-transposed_convolution"
title: "Transposed convolution (inferred composition)"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["transposed_convolution"]
tags: ["transposed_convolution", "convtranspose", "deconvolution"]
priority: 62
sources: ["source-musa-pg-ch09-gemm", "source-musa-pg-ch09-memory", "source-musa-pg-ch05-execution"]
applicability: ["ConvTranspose1d/2d/3d and deconvolution-shaped operators; preserve output shape, padding, stride and groups from the reference."]
advice:
  - "The cited MUSA SDK programming guide has no dedicated transposed-convolution section; treat this page as an inferred composition of its public GEMM and memory guidance."
  - "Express the operation as a linear map/GEMM where possible and reuse the guide's GEMM tiling pattern: stage operand tiles in shared memory and accumulate each output tile in registers."
  - "If the implementation scatters contributions instead, keep global accesses coalesced and derive the mapping from the reference's padding, stride and output-shape rules."
  - "Do not present the inferred mapping as a measured performance result; validate it against the reference first."
acceptance: ["Validate output shape and numerical equivalence against the reference before timing; retain a change only after measured validation."]
---

The public MUSA programming guide documents convolution, GEMM tiling and memory-access rules but has no transposed-convolution section. This page records an inference: a transposed convolution is a linear operator and can reuse GEMM-shaped tiling, or it can be implemented by scattering input contributions into an output buffer. Both mappings must reproduce the reference's output shape, padding, stride and grouping. The shared-memory and coalescing rules cited here are public MUSA guidance; the mapping itself is not source-reported, so it must be validated before it is retained.
