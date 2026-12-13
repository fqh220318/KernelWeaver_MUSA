---
id: "source-musa-pg-ch05-async"
title: "MUSA 编程指南 4.3.x 第 5 章：__global__ 执行与异步调用（节选）"
type: "source"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
url: "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter05/"
revision: "MUSA SDK 4.3.x"
fetched_on: "2026-12-11"
verbatim_doc: true
sha256: "2dc15ab0e6177cee5cb2caaf2b37c7d813e0b4fab856cc58c1355a0ba04e69c0"
excerpt_start: 266
excerpt_end: 276
---
__global__ 执行空间说明符将函数声明为内核。这样的函数：

在设备上执行

可以从主机调用

__global__ 函数必须具有void返回类型，并且不能是类的成员。

对 __global__ 函数的任何调用都必须指定其执行配置。

对 __global__ 函数的调用是异步的，这意味着它在设备完成执行之前返回。
