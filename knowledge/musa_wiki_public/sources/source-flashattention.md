---
id: "source-flashattention"
title: "FlashAttention original paper"
type: "source"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
url: "https://arxiv.org/abs/2205.14135v1"
revision: "arXiv 2205.14135v1"
fetched_on: "2026-12-13"
verbatim_doc: true
sha256: "2313eea59bd428db0a2876a8bc992d0ba69a11c44316253c91380f42629273a6"
---
Transformers are slow and memory-hungry on long sequences, since the time and memory complexity of self-attention are quadratic in sequence length. Approximate attention methods have attempted to address this problem by trading off model quality to reduce the compute complexity, but often do not achieve wall-clock speedup. We argue that a missing principle is making attention algorithms IO-aware -- accounting for reads and writes between levels of GPU memory. We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM. We analyze the IO complexity of FlashAttention, showing that it requires fewer HBM accesses than standard attention, and is optimal for a range of SRAM sizes.
