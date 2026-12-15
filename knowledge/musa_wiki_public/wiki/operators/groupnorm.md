---
id: "musa-groupnorm"
title: "Group normalization domains"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["groupnorm"]
tags: ["groupnorm"]
priority: 80
sources: ["source-torch-norm", "source-musa-practices"]
applicability: ["GroupNorm; channels must satisfy the configured grouping."]
advice:
  - "Compute statistics independently for each sample and group, including the spatial domain."
  - "Preserve biased variance, epsilon and channel-wise affine behavior."
  - "Inferred caution: reusing batch-normalization reductions would mix independent samples and change the operator."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Inferred MUSA mapping: compute per-sample per-group mean and variance with the public block-level reduction pattern, then apply the affine transform as a pointwise pass. This corpus contains no MUSA-specific numerical-semantics or kernel-implementation source for group normalization; the mapping is inferred from the public reduction and memory guidance. See RESTRUCTURE_GAPS.md #7.

PyTorch 2.2.0 GroupNorm requires num_channels divisible by num_groups; each group contains num_channels/num_groups channels; affine parameters are per-channel vectors of size num_channels; eps defaults to 1e-5; input/output shape (N, C, *) is preserved; variance is biased.
