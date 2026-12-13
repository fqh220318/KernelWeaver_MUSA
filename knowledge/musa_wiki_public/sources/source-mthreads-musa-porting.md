---
id: "source-mthreads-musa-porting"
title: "摩尔线程 MUSA 移植文档：构建与运行时状态（节选）"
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
sha256: "430056ba68d13c236a0e506c0cc4c13cc0f172e2aea8eeeb1c84d8308c7dc58d"
excerpt_start: 15
excerpt_end: 21
---
## Build and runtime status

The MUSA build path is working with the standard CMake flow:

- `USE_MUSA=ON` switches the project to the MUSA toolchain and MUSA source overlays.
- The validated compiler is `/usr/local/musa/bin/mcc` with `CMAKE_MUSA_STANDARD=17`.
- `CV_CUDA_MUSA_ARCH` is optional. The validated configuration used `mp_22` for S4000. For S5000, use `CV_CUDA_MUSA_ARCH=mp_31`.
