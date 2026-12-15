---
id: "musa-attention"
title: "Attention compositions and IO-aware tiling"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["attention"]
tags: ["attention"]
priority: 100
sources: ["source-torch-sdpa", "source-flashattention", "source-musa-practices"]
applicability: ["SDPA, or a possible matrix-product/softmax composition. Co-occurring API calls are only a retrieval hint; confirm the dataflow."]
advice:
  - "Verify scale, mask convention, dropout and output shape from the SDPA contract; derive softmax axis and head broadcasting from the shape legend and record any unstated convention as an assumption."
  - "Boolean SDPA masks select participating elements; additive masks alter logits."
  - "The paper motivates tiling to reduce intermediate memory traffic; mapping tiles through shared memory is a MUSA implementation inference; check the current dimensions and per-block limits before applying it."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
The paper source describes an IO-aware exact attention algorithm that tiles the computation to reduce traffic between memory levels. This corpus has no MUSA-specific attention implementation document, so the MUSA mapping is inferred from the public memory and reduction guidance. A composed matrix product plus softmax is not automatically equivalent to SDPA; confirm semantics before fusion and validate partial tiles and numerical behavior. No architecture-specific kernel or measured speed claim is supplied.
