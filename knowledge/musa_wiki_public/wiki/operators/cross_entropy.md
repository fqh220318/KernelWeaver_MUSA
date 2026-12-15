---
id: "musa-cross_entropy"
title: "Cross entropy target and reduction modes"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["cross_entropy"]
tags: ["cross_entropy"]
priority: 90
sources: ["source-torch-loss", "source-torch-ops", "source-musa-practices"]
applicability: ["CrossEntropyLoss from the cited contract; equivalent functional calls only when the reference program confirms identical target/reduction semantics."]
advice:
  - "Class-index and probability targets have distinct contracts."
  - "Preserve weights, label smoothing, ignore_index where applicable, and none/sum/mean reduction."
  - "For weighted class-index targets, mean divides by the applicable target-weight total."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Inferred MUSA hypothesis: combine stable log-probability computation with loss evaluation when semantics permit, and use the public reduction guidance for the final reduction. Retain integer indices and check all-ignored and boundary-label cases against the reference instead of choosing a new convention. No MUSA-specific cross-entropy document was found.

PyTorch 2.2.0 CrossEntropyLoss input is unnormalized logits with shape (C), (N, C) or (N, C, d1, ..., dK); ordinary class-index targets have shape (), (N) or (N, d1, ..., dK) with values in [0, C); if ignore_index is specified, that index may lie outside the class range and is accepted only for class-index targets; probability targets have the same shape as the input with values in [0,1]; output is scalar unless reduction='none'. weight has size C.
