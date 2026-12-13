---
id: "musa-convolution"
title: "Convolution and im2col/GEMM lowering"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["convolution"]
tags: ["convolution", "conv2d", "conv3d", "img2col", "mudnn"]
priority: 68
sources: ["source-musa-pg-ch09-kernel", "source-musa-pg-ch09-memory", "source-musa-pg-ch09-gemm", "source-musa-pg-ch10-mudnn"]
applicability: ["Convolution over 1D, 2D or 3D tensors, including grouped and multi-channel forms; preserve padding, stride, dilation and layout from the reference."]
advice:
  - "The framework operator layer can dispatch to the muDNN operator library; verify that the required operator and mode are supported before relying on it."
  - "img2col expresses convolution as matrix multiplication and improves locality in the GEMM stage, at extra memory cost; a weight expansion can be prepared ahead of inference."
  - "Stage input and weight tiles through shared memory and keep global accesses coalesced; this reduces global-memory traffic in the im2col/GEMM path."
  - "Read padding, stride, dilation, groups and channel layout from the current reference instead of assuming a window or tile."
acceptance: ["Validate output shape and numerical equivalence for the complete operator contract before timing; retain a change only after measured validation."]
---

The public MUSA guide describes img2col as a step that converts a 4D feature map and weight into 2D matrices so the multiplication stage can use GEMM tiling with better data locality. Feature-map expansion happens at inference time and adds storage, so the trade-off between memory and locality must be considered. Outside img2col, convolution follows the same access rules as other kernels: coalesced global loads, shared-memory staging of tiles, and reduction of global-memory round trips. For the framework operator layer, the muDNN operator library is the documented dispatch target; its supported operators and modes must be checked before use. Every shape and layout parameter comes from the current task.
