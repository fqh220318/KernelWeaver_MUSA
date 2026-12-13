---
id: "source-musa-pg-ch09-gemm"
title: "MUSA 编程指南 4.3.x 第 9 章：GEMM 分块基本思路（节选）"
type: "source"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
url: "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter09/"
revision: "MUSA SDK 4.3.x"
fetched_on: "2026-12-11"
verbatim_doc: true
sha256: "bbd670b41b3c0dc2d63f21d731f3626f207e66c30c67534e26b1413dd8276567"
excerpt_start: 639
excerpt_end: 663
---
#### 9.5.2.2. 基本思路

将矩阵C换分为若干个块的子矩阵，由每个线程块计算一个子矩阵Block_C

矩阵C的m和n维度分别按照tile_m和tile_n大小进行划分，即子矩阵块

Block_C : shape (tile_m, tile_n)

则矩阵A和矩阵B也自然被划分为：

Block_A : shape (tile_m, k)

Block_B : shape (k, tile_n)

将线程划分为若干线程块，每块内每条线程计算Block_C中的N个元素，整体完成子矩阵的计算

线程块总共有thread_per_block个线程， 每个线程处理N个元素， 最终完成tile_m*tile_n个元素

因为共享内存大小有限， 多数情况下没法将Block_A和Block_B一次性加载完全， 所以关于维度k也可以进行进一步的的划分tile_k：

Block_A : shape (tile_m, tile_k)

Block_B : shape (tile_k, tile_n)

其中关键点在于映射好矩阵块和线程块的关系，包括内存的划分和搬运，以及数据的计算和写回。从全局内存加载对应的矩阵块到共享内存，再到寄存器，然后每个线程计算相应划分的结果，最终写回全局内存，完成矩阵块的乘积，进而得到整个矩阵乘积的结果。
