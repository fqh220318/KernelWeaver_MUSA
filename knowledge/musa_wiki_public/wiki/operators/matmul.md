---
id: "musa-matmul"
title: "Matrix multiplication and GEMM tiling"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["matmul"]
tags: ["matmul", "gemm", "tiling", "mublas"]
priority: 70
sources: ["source-musa-pg-ch07-mublas", "source-musa-pg-ch09-gemm", "source-musa-pg-ch09-memory", "source-musa-pg-ch09-kernel"]
applicability: ["Matrix products, batched products, linear layers and any GEMM-shaped contraction; derive rank, batch broadcasting and transpose from the current expression."]
advice:
  - "For the library tier, muBLAS is the public MUSA linear-algebra library and covers matrix-matrix operations on MTGPU."
  - "For a custom kernel, partition the output into tiles, stage tiles of both operands through shared memory with a k-dimension tile, and accumulate each output tile in registers before writing it back."
  - "Keep global loads coalesced; when the operand layout would break coalescing, stage the transpose through shared memory."
  - "img2col lets a convolution path reuse this GEMM tiling, at the cost of extra storage for the expanded operand."
  - "Read batch, transpose and broadcasting semantics from the current expression instead of assuming a GEMM shape."
acceptance: ["Validate the complete operator contract (batch broadcasting, transpose, dtype promotion) before timing; retain a change only after measured validation."]
---

A naive matrix product reloads operands from global memory for every output element. The public MUSA guide instead describes block tiling: divide the output matrix into tiles, stage A and B tiles through shared memory with a further k-dimension tile, accumulate in registers, and write each output tile once. Shared memory is finite, so the k dimension may need several stages. Coalesced global loads and shared-memory transposes keep the staging traffic efficient. For the library tier, muBLAS provides MTGPU-optimized matrix-matrix operations; img2col can reuse the same GEMM structure for convolution. Tiling factors and launch geometry must come from the current dimensions and the device resource limits, not from an example.
