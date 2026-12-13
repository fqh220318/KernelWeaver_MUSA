---
id: "source-musa-pg-ch10-mudnn"
title: "MUSA 编程指南 4.3.x 第 10 章：muDNN 自定义函数实现注意事项（节选）"
type: "source"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
url: "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter10/"
revision: "MUSA SDK 4.3.x"
fetched_on: "2026-12-11"
verbatim_doc: true
sha256: "5c4fb11f6e84b685db17cac6cd714a3bd7acf6b05d03a0654e1a3c90b30429b2"
excerpt_start: 112
excerpt_end: 114
---
由于函数声明中使用的数据类型是 PyTorch 框架 C++ 扩展模块 ATen 中的相关数据类型，而算字库有自己的一套数据类型。因此，自定义函数中首先需要根据框架中的 Tensor 数据信息来创建 muDNN 中的 Tensor 数据类型，这个操作可以借助 CreatMTensor 函数来完成，该函数主要提取了框架中 Tensor 的 dim、size、type 和 addr 等信息，返回一个 muDNN 的 mTensor 数据类型。mTensor 数据类型都创建完成后，接着需要创建 mHandle 句柄和具体 op 的实例对象，并根据相关 op 的具体情况，设置相应的如 mode、axis、alpha 等超参信息，最后将符合 muDNN 类型要求的参数传入 op 的 Run 方法中运行得到输出结果。

另外，由于 PyTorch 的数据类型的 storage 具有 offset 属性，当多个 tensor 共用一块 storage 时，tensor 的 offset 可能不为零，此时 PyTorch 中打印 tensor 的地址信息可以发现该地址是经过 PyTorch 计算后得到的地址信息，即 storage 首地址 + offset * sizeof(type)。另外，算子库目前也不支持不连续的 tensor，因此在自定义函数中，往往需要进行 tensor 的连续性检测和连续性处理，这个操作可以借助 MusaContiguous 完成。
