---
id: "musa-softmax"
title: "Softmax axis and stable normalization"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["softmax"]
tags: ["softmax"]
priority: 65
sources: ["source-torch-ops", "source-torch-activation", "source-musa-practices"]
applicability: ["Softmax or LogSoftmax along the requested axis."]
advice:
  - "Preserve axis, output dtype and the distinction between probabilities and log probabilities."
  - "Subtract the maximum before exponentiation and normalize with a sum on that same domain (inferred numerical-stability technique; not stated in the cited softmax/LogSoftmax excerpts)."
  - "Handle nonfinite values according to the task contract."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Inferred MUSA mapping: use the public reduction guidance to build a stable normalization and the memory guidance for the pointwise pass. Tile sizes are workload decisions, and changing them requires fresh correctness validation. The PyTorch 2.2.0 source points softmax at the functional implementation; inspect the reference program for the exact axis and dtype contract. This corpus contains no MUSA-specific numerical-semantics or kernel-implementation source for softmax; see RESTRUCTURE_GAPS.md #6/#9.

PyTorch 2.2.0 Softmax is defined as exp(x_i) / sum_j exp(x_j); input and output have the same shape; output values lie in [0,1]. For sparse input, unspecified values are treated as -inf. dim is Optional and defaults to None. Softmax does not work directly with NLLLoss; use LogSoftmax instead.
