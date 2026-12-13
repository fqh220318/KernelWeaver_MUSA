---
id: "source-musa-pg-ch09-reduction-shared"
title: "MUSA 编程指南 4.3.x 第 9 章：共享内存归约（节选）"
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
sha256: "3e9535f7e31eac193710b66b8553e12c34b2ee6ef13db7086a42022f9fd99035"
excerpt_start: 403
excerpt_end: 413
---
#### 9.5.1.2. 使用共享内存优化

上一小节的内容中的代码版本对全局内存的访问时很频繁的，在上一章的内容中提过，全局内存的访问速度是所有内存中最低的，实际应用中应该尽量减少对它的使用。所有设备内存里最高效的是寄存器，但是大量的数据导致寄存器的数量可能是不够的，尤其是需要线程和做的问题中应该使用对整个线程块可见的共享内存。

核函数中，若想定义一个共享内存变量，需要加上限定符 shared。在数组归约求和问题中，需要的是一个大小等于线程块大小的数组，于是我们可以定义变量：

__shared__ real s_y[BLOCK_SIZE]; // 变量名s前缀一般代表"shared"，同理d前缀意义为"device"，即设备上的变量，方便区分

若没有限定符修饰，则该变量可能是一段局部内存的变量。值得注意的是，在核函数中定义一个共享内存变量相当于在每个线程块中有一个该变量的副本，副本并不相同只是名称一样的变量，所有核函数中的操作都对各个线程块中的副本生效。

下面列出使用共享内存计算归约求和的核函数代码：
