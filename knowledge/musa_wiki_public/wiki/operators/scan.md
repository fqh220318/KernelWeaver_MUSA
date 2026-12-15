---
id: "musa-scan"
title: "Prefix scans and carry propagation"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["scan"]
tags: ["scan"]
priority: 85
sources: ["source-torch-ops", "source-scan-algorithm", "source-musa-programming"]
applicability: ["Cumulative operators along a specified axis; respect additive versus multiplicative operation."]
advice:
  - "Cumsum is an inclusive sum along its requested dimension; its output retains all prefix positions."
  - "Inferred algorithm family (not documented in the cited MUSA excerpt): for larger domains, scan chunks, scan chunk totals, then propagate carries; this is an algorithm family, not a chosen launch configuration."
  - "Maintain synchronization between stages (supported by the MUSA block-sync guidance) and validate remainder chunks and floating-point reassociation (inferred)."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
The PyTorch cumulative-operation contracts define the inclusive prefix operation and its axis. The cited MUSA programming guide includes a small warp-subgroup prefix-sum example. Its hard-coded subgroup and lane mask have not been validated for this mp_22 target and are not launch defaults. The guide does not document a block-level scan, scanned block totals or a carry-propagation scheme; those larger-domain steps are inferred from the operator semantics, not taken from a MUSA source. Keep the operation and axis from the current reference, do not substitute a total reduction, and validate remainder chunks and floating-point reassociation. No architecture tuning constants are imported from any source.
