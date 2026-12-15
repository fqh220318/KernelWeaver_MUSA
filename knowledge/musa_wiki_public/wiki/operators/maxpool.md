---
id: "musa-maxpool"
title: "Maximum pooling boundaries"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["maxpool"]
tags: ["maxpool"]
priority: 80
sources: ["source-torch-pool", "source-musa-practices"]
applicability: ["Regular max pooling from the cited contract; adaptive pooling and unpooling are out of scope and need separate contracts."]
advice:
  - "Respect window, stride, dilation, padding, ceil_mode and optional returned indices."
  - "Implicit padding uses negative infinity for floating-point maximum pooling."
  - "Inferred mapping: compare output-oriented mappings and reuse windows only when they overlap."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Inferred MUSA mapping: treat each pooling window as a local maximum reduction and combine block partials with the public shared-memory reduction pattern. Validate boundary outputs and index semantics, and derive every extent from the current parameters. No MUSA-specific max-pooling document was found.

PyTorch 2.2.0 MaxPool2d computes H_out = floor((H_in + 2*padding[0] - dilation[0]*(kernel_size[0] - 1) - 1) / stride[0] + 1) and W_out analogously when ceil_mode=False. With ceil_mode=True, the output shape uses ceil instead of floor, and sliding windows that would start in the right padded region are ignored. Padding is implicitly negative infinity; dilation controls spacing between kernel points; return_indices=True returns the max indices along with the outputs. Max pooling has no averaging divisor; do not apply AvgPool2d's count_include_pad/divisor_override logic. This output formula applies only to MaxPool2d; a 3D pooling task (MaxPool3d) has its own 3D contract and must derive its output extent from the 3D source/reference rather than applying this 2D formula.
