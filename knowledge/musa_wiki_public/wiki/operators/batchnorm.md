---
id: "musa-batchnorm"
title: "Batch normalization state and statistics"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["batchnorm"]
tags: ["batchnorm"]
priority: 80
sources: ["source-torch-batchnorm", "source-musa-practices"]
applicability: ["Batch normalization only; check training, running buffers and affine mode."]
advice:
  - "Training statistics are computed per channel over batch and spatial dimensions."
  - "Normalization uses biased variance while the running-variance update uses an unbiased estimate."
  - "Preserve momentum, epsilon, affine parameters and every buffer mutation."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Evaluation may use running statistics; disabling their tracking changes this behavior. Inferred MUSA hypothesis: compute the required per-channel statistics with a block-level reduction, then fuse the elementwise transform only after the statistics are available. This corpus contains no MUSA-specific numerical-semantics or kernel-implementation source for batch normalization; the mapping is inferred from the public reduction and memory guidance. See RESTRUCTURE_GAPS.md #7.

PyTorch 2.2.0 BatchNorm momentum defaults to 0.1 and updates running statistics as x_hat_new = (1 - momentum) × x_hat + momentum × x_t; eps defaults to 1e-5; affine parameters are vectors of size C (gamma initialized to 1, beta to 0). If track_running_stats=False, running_mean/running_var are None and batch statistics are used in evaluation as well. Input/output shapes are (N, C), (N, C, L)/(N, C, H, W)/(N, C, D, H, W) with the same output shape.
