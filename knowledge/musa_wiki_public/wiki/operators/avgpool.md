---
id: "musa-avgpool"
title: "Average pooling divisors"
type: "kernel"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "inferred"
reproducibility: "documentation"
architectures: ["mp_22"]
backends: ["musa"]
operator_families: ["avgpool"]
tags: ["avgpool"]
priority: 80
sources: ["source-torch-pool", "source-musa-practices"]
applicability: ["Regular average pooling from the cited contract; adaptive pooling is out of scope and requires a separate contract."]
advice:
  - "Preserve ceil_mode, count_include_pad and any divisor_override supported by the API."
  - "At boundaries, derive the divisor from count_include_pad/divisor_override instead of assuming it equals the number of valid samples (inference from the documented flags)."
  - "Inferred MUSA mapping: treat each window as a small local reduction; keep boundary work explicit and derive window extents from the current parameters."
acceptance: ["Check the complete operator contract before timing; retain a change only after measured validation."]
---
Inferred MUSA mapping: optimize interior and boundary windows with explicit guards, using the public reduction and memory guidance as the starting point. Check both output extent and denominator before changing the reduction mapping; no MUSA-specific average-pooling document was found.

PyTorch 2.2.0 AvgPool2d computes H_out = floor((H_in + 2*padding[0] - kernel_size[0]) / stride[0] + 1) and W_out analogously when ceil_mode=False. With ceil_mode=True, the output shape uses ceil instead of floor, and sliding windows that would start in the right padded region are ignored. count_include_pad=True includes zero padding in the averaging calculation; divisor_override, if specified, is used as the divisor, otherwise the size of the pooling region is used. At boundaries, verify the actual divisor from these flags and the current window; do not assume a fixed valid-sample count or fixed window area.
