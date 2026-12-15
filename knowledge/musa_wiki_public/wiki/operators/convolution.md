---
id: "musa-convolution"
title: "Convolution and grouped connectivity"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["convolution"]
tags: ["convolution"]
priority: 75
sources: ["source-torch-conv", "source-musa-practices"]
applicability: ["Convolution with ordinary or grouped channel connectivity."]
advice:
  - "Preserve stride, dilation, padding mode, bias and group-specific weight layout."
  - "Derive the weight shape from out_channels, in_channels/groups and the kernel extent; do not assume an independent dense channel reduction."
  - "The public guide presents img2col as a way to reuse matrix-multiplication tiling at the cost of extra storage; stage tiles through shared memory and keep global accesses coalesced."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
The public MUSA guide describes img2col as a transformation that exposes the multiplication stage to GEMM tiling with better data locality; feature-map expansion happens at inference time and adds storage. Outside that transformation, the public MUSA memory guidance applies by inference: coalesced global loads, shared-memory staging of tiles and fewer global-memory round trips; confirm against the current access pattern. Derive output extents and every connectivity parameter from the current reference. Inferred: depthwise connectivity is a specialization of the grouped case when the task fixes groups=in_channels; the cited excerpt states only the groups parameter and weight shape, so verify the specialization against the reference. Library-level operator details are not covered by the cited MUSA sources; see RESTRUCTURE_GAPS.md.
