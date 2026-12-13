---
id: "source-musa-pg-ch02-simt"
title: "MUSA 编程指南 4.3.x 第 2 章：SIMT 架构与硬件多线程（节选）"
type: "source"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
url: "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter02/"
revision: "MUSA SDK 4.3.x"
fetched_on: "2026-12-11"
verbatim_doc: true
sha256: "69a68c3e71f2b1aed0bf764a3c5f1fe86e9bbae44338eb86dd0ca9d6ab80352a"
excerpt_start: 17
excerpt_end: 30
---
# 2. MUSA 硬件架构

## 2.1. SIMT 架构

一个 MUSA GPU 是由许多处理器核心组成的，我们将其称为 MUSA 处理器（MUSA Processor，MP），每个处理器执行单指令多线程（Single Instruction Multiple Thread，SIMT）。在 SIMT 中，程序指令被同时发送给多个线程执行。MUSA 处理器创建、管理、调度和执行 128 个线程组成的线程束，在 MUSA 中将线程束称为 warp。一个 MUSA 处理器上通常可以运行上千条线程，它们被组织成一个或多个线程块分配给 MUSA 处理器执行，MUSA 处理器会将线程块划分为 warp，每个 warp 由 warp 调度器安排执行。warp 的各个线程从同一程序地址同时开始执行，它们共享一个程序计数器，但是不同线程具有不同寄存器状态。warp 一次执行一条通用指令，因此，当 warp 的 128 个线程都在其执行路径上达成一致时，可以实现最高的效率。如果 warp 的线程通过依赖于数据的条件分支发散，则 warp 执行采用的每个分支路径，禁用不在该路径上的线程。

SIMT 类似于 SIMD（Single Instruction Multiple Data, 单指令多数据）向量组织，因为一条指令可控制多个处理元素。 一个主要区别是 SIMD 向量组织将 SIMD 宽度公开给软件，而 SIMT 指令指定单个线程的执行和分支行为。 与 SIMD 向量机相反，SIMT 使程序员能够为独立的标量线程编写线程级并行代码，并为协调线程编写数据并行代码。

## 2.2. 硬件多线程

每个 MUSA 处理器处理的 warp 的执行上下文（程序计数器，寄存器等）在 warp 的整个生命周期内都保持在芯片上。 因此，从一个执行上下文切换到另一个执行上下文是没有代价的，并且在每个指令发出时间，warp 调度程序都会选择一个准备好执行下一条指令的线程的 warp（活动 warp），然后将指令发给这些线程。每个 MUSA 处理器都具有一组分配给 warp 的寄存器，这些寄存器在 warp 之间进行划分，并且有一个并行数据缓存或共享内存，这些缓存在线程块之间进行划分。

对于给定核函数（Kernel），可以在 MUSA 处理器上驻留并一起处理的线程块和 warp 的数量取决于核函数使用的寄存器和共享内存的数量，以及 MUSA 处理器上可用的寄存器和共享内存的数量。 每个 MUSA 处理器还具有最大数量的驻留块和最大数量的驻留线程。 这些限制以及 MUSA 处理器上可用的寄存器和共享内存的数量是设备计算能力的函数。 如果每个 MUSA 处理器没有足够的寄存器或共享内存来处理至少一个线程块，则核函数将无法启动。
