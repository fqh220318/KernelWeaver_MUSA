---
id: "source-mthreads-musa-porting-supported"
title: "摩尔线程 MUSA 移植文档：已支持的运行时与算子层（节选）"
type: "source"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
url: "https://raw.githubusercontent.com/MooreThreads/CV-CUDA_musa/release/v0.16.0-musa-public/docs/musa/musa.md"
revision: "CV-CUDA_musa release/v0.16.0-musa-public"
fetched_on: "2026-12-11"
verbatim_doc: true
sha256: "e69ddc1eb90d821b799c040203d52a675fea6d131775f9375bc79d8cbceaab10"
excerpt_start: 211
excerpt_end: 217
---
## Supported areas

The port covers the core runtime and operator layers needed for the verified flow:

- core CV-CUDA / NVCV runtime
- MUSA runtime, driver, math, random, BLAS, SOLVER, and CUB/Thrust compatibility paths
- legacy operators used by smoke coverage, including BndBox, BoxBlur, and OSD
