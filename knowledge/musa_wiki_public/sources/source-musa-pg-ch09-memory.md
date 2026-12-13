---
id: "source-musa-pg-ch09-memory"
title: "MUSA 编程指南 4.3.x 第 9 章：访存优化（节选）"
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
sha256: "0f8d8c5f082b7de7d5836540356758ba1cbf6f5a5a1420ddcfa357377cce9ff0"
excerpt_start: 105
excerpt_end: 118
---
## 9.2. 访存优化

MUSA可用的存储器的速度由快到慢是, 通用寄存器 > 常量内存 > 共享内存 > L1/L2/LLC > 全局内存. 优化GPU访存的核心是让操作尽量发生在速度快的存储器中. 注意, 共享内存和全局内存的访问都存在访存合并行为, 即连续的线程访问连续的地址则请求可以合并, 以充分利用存储器的带宽. 所有线程访问相同的地址会触发广播, 即实际只有一条真实的访存请求被下发给存储器, 其请求的数据会被分发给不同的线程, 降低存储器的压力.

reduce变量尽量在寄存器上reduce完再写回全局内存

block内不同线程reduce数据通过共享内存进行

在共享内存中做转置保证不同线程读写全局内存可以合并, 一般情况下共享内存的速度远快于全局内存

访存和计算是不同的硬件单元, 可以通过double buffer等手段在线程层面让访存和计算并行, 也可以通过提高occupancy增加线程间的计算和访存并行

当线程间对全局内存的访问无法合并时应尽量提升单个线程访问全局内存的量, 以提升cacheline利用率
