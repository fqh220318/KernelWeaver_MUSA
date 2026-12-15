---
id: "musa-layernorm"
title: "Layer normalization domains"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["layernorm"]
tags: ["layernorm"]
priority: 80
sources: ["source-torch-norm", "source-musa-practices"]
applicability: ["LayerNorm; inspect the full normalized_shape at runtime."]
advice:
  - "Normalize over all configured trailing dimensions and retain the biased variance, epsilon and optional elementwise affine parameters."
  - "Inferred strategy: select a statistics strategy based on both domain size and available independent rows."
  - "Inferred: a single last-axis assumption is insufficient; derive the normalized domain from normalized_shape."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Inferred MUSA mapping: combine the public block-level reduction guidance with a pointwise affine pass. The statistics domain comes from the current normalized_shape, not from a fixed assumption. Numerical cancellation needs validation before replacing the variance algorithm. This corpus contains no MUSA-specific numerical-semantics or kernel-implementation source for layer normalization; see RESTRUCTURE_GAPS.md #7.

PyTorch 2.2.0 LayerNorm normalizes over the last D dimensions where D = len(normalized_shape); eps defaults to 1e-5; elementwise_affine defaults to True, which adds a per-element weight of normalized_shape initialized to 1; an additive bias of normalized_shape (initialized to 0) is added only when elementwise_affine=True and bias=True; bias defaults to True; when elementwise_affine=False, both weight and bias are absent (None); variance is biased; input/output shape (N, *) is preserved.
