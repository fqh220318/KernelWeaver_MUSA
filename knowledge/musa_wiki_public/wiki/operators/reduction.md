---
id: "musa-reduction"
title: "Reduction and block-level tree combination"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["reduction"]
tags: ["reduction", "sum", "mean", "amax", "amin", "min", "max"]
priority: 50
sources: ["source-musa-pg-ch09-reduction", "source-musa-pg-ch09-reduction-shared", "source-musa-pg-ch09-memory", "source-musa-pg-ch05-sync"]
applicability: ["Sum, mean, minimum and maximum reductions over one or more axes; scans and prefix operations need a different algorithm."]
advice:
  - "Reduce in registers first, combine block-level partials through shared memory, then write the block result to global memory; this avoids repeated global-memory round trips."
  - "Insert __syncthreads() between shared-memory reduction stages; the barrier synchronizes one block, not independent blocks."
  - "Sum, max and min are valid reduction operators with associative combination orders; preserve the reduced axes, retained dimensions and dtype rules from the reference."
  - "Use shared memory to transpose when the thread-to-data mapping would otherwise make global reads uncoalesced."
acceptance: ["Validate the complete operator contract (axes, retained dimensions, accumulation dtype) before timing; retain a change only after measured validation."]
---

The public MUSA guide explains that a naive tree reduction over global memory is unsafe without synchronization: two different threads may update and read the same element without ordering, so a block barrier is required between stages. It then presents the shared-memory variant: load block elements into shared memory, combine with a tree whose stride halves each step, insert __syncthreads() between steps, and let one thread write the block result. Registers are the fastest storage, shared memory the next practical level for block communication, and global memory the slowest; the guide therefore recommends reducing in registers and shared memory before writing global memory. Block barriers do not order independent blocks.
