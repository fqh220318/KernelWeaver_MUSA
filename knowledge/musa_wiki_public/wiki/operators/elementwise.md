---
id: "musa-elementwise"
title: "Elementwise and activation functions"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["elementwise"]
tags: ["elementwise", "activation", "elu", "leaky_relu", "gelu", "relu", "sigmoid", "tanh"]
priority: 54
sources: ["source-musa-pg-ch09-kernel", "source-musa-pg-ch09-memory", "source-musa-pg-ch05-execution"]
applicability: ["Pointwise activations and fused pointwise chains (ELU, LeakyReLU, GELU, ReLU, sigmoid, tanh) whose output shape equals the input shape."]
advice:
  - "Pointwise work is memory-bound: vectorize reads of adjacent elements and keep thread-to-element mapping coalesced."
  - "Reduce divergent branches; where the operator semantics permit, a conditional expression can replace if/else and keep a warp on one path."
  - "Launch enough warps to hide memory latency, but derive block size from the warp size and per-block resource limits instead of copying an example."
  - "Preserve the activation's exact parameter semantics (for example the negative slope) from the reference program."
acceptance: ["Validate the pointwise contract and dtype promotion before timing; retain a change only after measured validation."]
---

Elementwise operators read each element, apply a scalar function and write the result; arithmetic intensity is low, so memory access dominates. The public MUSA guide recommends vectorized reads so each thread fetches several adjacent elements, coalesced access so consecutive threads touch consecutive addresses, and reduced branch divergence. Registers and shared memory are not needed for a pure pointwise pass, but the launch geometry still has to respect the device's per-block limits. Do not fuse across an operator boundary unless the fused result preserves the reference contract within the evaluation tolerance.
