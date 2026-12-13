---
id: "source-musa-pg-ch07-mublas"
title: "MUSA 编程指南 4.3.x 第 7 章：muBLAS 线性代数库（节选）"
type: "source"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
url: "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter07/"
revision: "MUSA SDK 4.3.x"
fetched_on: "2026-12-11"
verbatim_doc: true
sha256: "e8fe8ab329dd3c5d13d2411034fa247f47b764402c653e58bf57c8d97d6e0538"
excerpt_start: 17
excerpt_end: 33
---
# 7. MUSA数学加速库

在本章中，我们将给出几个最常用数学库的使用方法以及使用案例。MUSA数学库主要包含以下几部分：

muBLAS(Basic Linear Algebra subroutines based on MUSA)：基于 MUSA开发的基本线性代数运算库。

muFFT(Fast Fourier Transform based on MUSA) ：基于MUSA开发的快速傅里叶变换库。

muRAND(pseudo-random and quasi-random numbers based on MUSA) ：基于MUSA随机数生成库。

muSPARSE(basic linear algebra subroutines for sparse matrices based on MUSA): 基于MUSA 开发的稀疏矩阵数学库。

muPP(Performance Primitives based on MUSA): 基于MUSA加速的图像和信号处理的函数库。

## 7.1. 线性代数库 muBLAS

muBLAS是基于MUSA开发的基础线性代数库，在MTGPU上经过深度优化，在AI和HPC场景下被广泛使用。按照计算复杂性，muBLAS函数可分为三类，第一类用来处理标量、向量和向量与向量间的运算，第二类用来处理向量与矩阵之间的运算， 第三类用来进行矩阵与矩阵间的运算。下面代码展示muBLAS的使用
