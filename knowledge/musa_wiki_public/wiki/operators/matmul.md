---
id: "musa-matmul"
title: "Matrix multiplication and batching"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["matmul"]
tags: ["matmul"]
priority: 60
sources: ["source-torch-ops", "source-musa-libraries", "source-musa-practices"]
applicability: ["Matrix products and batched products; linear layers only when they reduce to the documented matmul cases, deriving rank and broadcasting from the current expression."]
advice:
  - "Preserve vector promotion and batch broadcasting; check layout/stride assumptions against the reference program."
  - "For a custom kernel, stage operand tiles through shared memory with a k-dimension tile and accumulate each output tile in registers before writing it back."
  - "muBLAS is the public MUSA linear-algebra library; use it for the library tier where the required matrix-matrix operation is supported."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
The public MUSA guide describes block tiling: divide the output into tiles, stage operands through shared memory with a further k-dimension tile, accumulate in registers and write each output tile once. Coalesced global loads and shared-memory transposes keep staging traffic efficient. muBLAS provides the library-level matrix-matrix operations; derive tiling factors and launch geometry from the current dimensions and device resource limits rather than from an example.
