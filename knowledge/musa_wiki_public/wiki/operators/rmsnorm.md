---
id: "musa-rmsnorm"
title: "RMS normalization domains"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["rmsnorm"]
tags: ["rmsnorm"]
priority: 80
sources: ["source-musa-practices", "source-torch-norm"]
applicability: ["Inferred scope: RMSNorm with the configured trailing dimensions; the pinned PyTorch 2.2.0 tree defines no RMSNorm contract."]
advice:
  - "Inferred definition: normalize using the root mean square and epsilon, without subtracting the mean; PyTorch 2.2.0 fixes no RMSNorm defaults, so take epsilon from the task contract."
  - "Retain the optional elementwise weight when the contract defines it; dtype-dependent defaults are not fixed by the cited sources."
  - "Verify the exact domain and accumulation precision before changing the reduction algorithm."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Inferred page: PyTorch 2.2.0 does not expose an RMSNorm module or functional in the pinned documentation tree, so the operator contract is inferred from the RMS definition and the public MUSA reduction guidance. Normalize with the root mean square and epsilon, combine the scaling pass with permitted downstream elementwise work only after checking semantics, and record the missing PyTorch 2.2.0 contract in RESTRUCTURE_GAPS.md. The pinned PyTorch 2.2.0 tree defines no RMSNorm module, so epsilon, affine weight and dtype defaults must come from the task contract; see RESTRUCTURE_GAPS.md #3.
