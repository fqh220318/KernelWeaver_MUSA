---
id: "musa-groupnorm"
title: "GroupNorm statistics and affine pass (inferred)"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["groupnorm"]
tags: ["groupnorm", "group-normalization", "reduction", "elementwise"]
priority: 60
sources: ["source-musa-pg-ch09-reduction", "source-musa-pg-ch09-reduction-shared", "source-musa-pg-ch09-memory", "source-musa-pg-ch09-kernel"]
applicability: ["Group normalization that computes per-group mean and variance over the normalized axes and then applies an affine transform."]
advice:
  - "GroupNorm needs per-group mean and variance over the normalized axes; compute them with the block-level reduction pattern: registers first, shared-memory partials next, a single global write last."
  - "Apply the affine transform as a pointwise pass with vectorized, coalesced accesses after the statistics are available."
  - "Keep the group count, epsilon, affine parameters and accumulation dtype from the reference; do not change the reduction order beyond the reference tolerance."
  - "The cited MUSA SDK guide has no dedicated GroupNorm section; this page infers the mapping from its public reduction and memory guidance."
acceptance: ["Validate mean/variance, epsilon and affine semantics against the reference before timing; retain a change only after measured validation."]
---

GroupNorm normalizes each group of channels with its own mean and variance and then applies a per-channel affine transform, so it combines a reduction phase with a pointwise phase. The public MUSA guide's reduction pattern applies: combine partial sums in registers, communicate block partials through shared memory, synchronize between stages, and write one result per block to global memory. The normalize-and-affine phase is pointwise and benefits from vectorized, coalesced access. The guide has no dedicated GroupNorm section, so the mapping from its general reduction guidance to GroupNorm statistics is an inference that must be validated numerically.
