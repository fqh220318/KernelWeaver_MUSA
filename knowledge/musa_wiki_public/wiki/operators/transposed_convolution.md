---
id: "musa-transposed_convolution"
title: "Transposed convolution indexing"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["transposed_convolution"]
tags: ["transposed_convolution"]
priority: 85
sources: ["source-torch-conv", "source-musa-practices"]
applicability: ["Inferred scope: transposed convolution in the declared spatial dimensionality; the stored excerpt only covers Conv2d."]
advice:
  - "Inferred from PyTorch ConvTranspose2d semantics (not in the stored Conv2d excerpt): preserve transposed weight layout, groups, stride, dilation, padding and output_padding."
  - "Inferred from PyTorch ConvTranspose2d semantics: the last parameter resolves output extent and does not append a zero-filled output border."
  - "Inferred algorithm: derive inverse coordinates and divisibility conditions; never assume one input contributes to a disjoint output."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Inferred MUSA mapping: gather all valid input contributors per output, or safely accumulate scatter contributions, then reuse the public shared-memory and coalescing guidance. Derive inverse coordinates and output extents from the current parameters. The verbatim source record keeps the contiguous PyTorch 2.2.0 convolution contract; the transposed-convolution argument and output-extent details are inferred from that contract and no MUSA-specific transposed-convolution document was found.
