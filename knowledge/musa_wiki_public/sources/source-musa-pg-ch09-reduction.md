---
id: "source-musa-pg-ch09-reduction"
title: "MUSA 编程指南 4.3.x 第 9 章：Reduction 归约与同步（节选）"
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
sha256: "3f18cd96cda40a0a306b73ff6f35f23f5ddd62db2815665a0f67eb43b2fa1526"
excerpt_start: 261
excerpt_end: 292
---
#### 9.5.1.1. 使用全局内存

并行归约（Reduction）是一种基础的并行算法，简单来说，我们有N个输入数据，使用一个符合结合律的二元操作符作用其上，最终生成1个结果。这个二元操作符可以是求和、取最大、取最小、平方、逻辑与或等等。

由于加法的交换律和结合律，数组可以以任意顺序求和。所以我们会自然而然产生这样的思路：首先把输入数组划分为更小的数据块，之后用一个线程计算一个数据块的部分和，最后把所有部分和再求和得出最终结果。

假设数组元素总数为2的整数次方，我们就可以将数组后半部分的各个元素与前半部分对应的数组相加。重复此过程，最后得到的第一个数就是最初数组的元素之和。这种方法叫做“折半归约”。如果使用一维网格和线程块，并将网格大小和线程块大小的乘积取N，可以写出一个简单的核函数，最后的结果就保存在 d_x[0]中：

void __global__ reduce(real *d_x, int N) {
int n = blockDim.x * blockIdx.x + threadIdx.x;
for (int offset = N / 2; offset > 0; offset /= 2) {
if (n < offset) {
d_x[n] += d_x[n + offset];
}
}
}

实际上该核函数并不能得到正确的结果，因为多线程的MUSA程序，两个不同线程中质量的执行顺序可能和代码中所展现的有所不同。

在循环的前两次迭代中有：

if (n < N / 2) {
d_x[n] += d_x[n + n / 2];
}

if (n < N / 4) {
d_x[n] += d_x[n + n / 4];
}

考虑第一次迭代中会有向数组元素 d_x[N / 4]写入数据的操作；在第二次迭代中会有从 d_x[N / 4]读取数据的操作，但是这两个迭代并不是在同一个线程中完成的，有一种可能的情况：当某线程执行第二行语句时，另一个执行第一行语句的线程还没有执行完毕。这种情况下，就有可能出现错误的结果。

那么如果要保证核函数中语句的执行顺序与出现顺序一致，则需要使用一种同步机制。MUSA中提供了一个同步函数 syncthreads()。这个函数只能用在核函数中，其常用方法就是不带任何参数的使用它。这个函数可以保证一个线程块中的所有线程，或者说是所有线程束在执行该语句后面的语句之前都执行了该语句前面的语句。但这个函数只能保证同一个线程块之内的线程同步，不同线程块之间的执行次序依旧是不确定的。基于这个函数我们实现正确的数组归约求和MUSA程序代码如下：
