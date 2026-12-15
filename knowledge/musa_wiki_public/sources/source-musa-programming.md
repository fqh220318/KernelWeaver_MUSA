---
id: "source-musa-programming"
title: "MUSA programming guide: execution model and synchronization (verbatim excerpts)"
type: "source"
knowledge_scope: "public_general"
origin: "public_documentation"
status: "reviewed"
confidence: "source-reported"
reproducibility: "documentation"
url: "https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter05/"
revision: "MUSA SDK 4.3.x"
fetched_on: "2026-12-13"
verbatim_doc: true
sha256: "620f74806e56a3b5738b7ca67dd0f0b3a94415cf11bf71767cf5fa317445f7c3"
---
### 5.1.2. kernel

以上流程中最重要的部分是调用MUSA的kernel函数来执行指定的任务，MUSA C++通过允许程序员定义被称为kernel的C++函数作为C++语法的扩展。kernel函数是MUSA中的重要概念，指的是在Host端调用、在Device端执行的函数；当用户调用kernel时，Device上会启动N个不同的MUSA线程并行执行N次，而不是跟普通的C++函数那样只执行一次。跟普通的C++函数相比，kernel函数需要用__global__符号声明，并且返回值类型必须为void；调用kernel时需要用<<

>>来指定kernel需要执行的block数量和线程数量划分，注意"<<<"和">>>"中间不能有空格。同一任务中的每个线程都执行相同的kernel函数，并且每个线程会被分配到唯一的线程ID，该ID值可以通过内置的变量来获得。kernel的调用方式如下所示。

kernel<<<gridSize, blockSize>>>(prams...);

作为说明，以下代码中会用到内置变量threadIdx，将两个大小为N的向量x和y相加，并将结果存储到向量z中。

// Kernel definition
__global__ void vecAdd(float* x, float* y, float* z) {
int i = threadIdx.x;
z[i] = x[i] + y[i];
}

int main() {
...
// Kernel invocation with N threads
vecAdd<<<1, N>>>(x, y, z);
...
}

在这个例子中，Device上的N个VecAdd()线程对向量x、y和z的每个元素都执行了一组加法，注意x、y和z三个指针都指向GPU内存中的数据。threadIdx的含义是线程在当前block中的索引。

### 5.1.3. 线程层次结构

kernel执行的block和线程数量划分是MUSA程序实现高效运行的关键之一，要理解这一点，需要对kernel的线程层次结构有清晰的认识。我们知道，GPU上可以并行执行大量轻量级的线程，这是由GPU的硬件特性决定的，用户需要对这些线程进行层次化的组织，以充分利用硬件特性。

kernel在Device上执行时会启动若干个线程，单个kernel启动的所有线程被称为grid，同一个grid上的所有线程共享相同的全局内存空间，这是线程结构的第一层。而grid又可以分为一个或者多个thread block，每个block里面包含一个或多个线程，这些线程共享同一个MP内的资源，这是第二层。线程两层组织结构如下图所示，图中的gird和block均为2维的线程组织。

对于图1中的结构(水平方向为x轴)，其中的grid和block大小如以下代码中的gridSize和blockSize变量所示，

dim3 gridSize(3, 2);
dim3 blockSize(5, 3);
kernel<<<gridSize, blockSize>>>(prams...);

其中，gridSize和blockSize分别表示该grid内block的数量划分和单个block内thread的数量划分，这两者都是定义为 dim3 类型的变量。 dim3 可以视为包含三个无符号整数(x，y，z)的结构体变量，在定义时缺省值初始化为1，因此grid和block可以灵活地定义为一维、二维或三维结构。前面说到，每一个线程都会被分配唯一的线程ID。在上面的例子里，这个唯一的线程ID需要用两个内置变量blockIdx和threadIdx来唯一标识，它们都是 dim3 类型变量，其中blockIdx指明线程所属的block在grid中的索引，而threaIdx指明线程所在block中的索引，如图1中的Thread(3, 2)满足：

threadIdx.x = 3
threadIdx.y = 2
blockIdx.x = 1
blockIdx.y = 1

在这个例子里，Thread(1,1)的索引是第(1,1)个block内的第(3,2)个线程。在实际编程中，用户可以按需任意指定grid和block的数量，但需要注意这两者的数量是有限制的。在MUSA中，grid每个维度不能超过2147483647，grid中的每个block起码要有1个thread。同时，每个block的线程数量是有限制的，因为一个block的所有线程都需要驻留在同一个MP核心上，并且必须共享该MP核心的有限资源，比如register file和shared memory。在现有的GPU上，一个block最多可包含1024个线程。

通常来说，同一个问题可以有不同的grid/block大小配置(尽管在性能上可能会有一些差异)。一个具体的例子如下，以下代码将大小为MxN的两个矩阵A和B相加，并将结果存储到矩阵C中：

// Kernel definition
__global__ void MatAdd(float A[M][N], float B[M][N],
float C[M][N]) {
int i = threadIdx.x;
int j = threadIdx.y;
C[j][i] = A[j][i] + B[j][i];
}

int main() {
...
// Kernel invocation with one block of M * N * 1 threads
int numBlocks = 1;
dim3 threadsPerBlock(M, N);
MatAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
...
}

此处执行的是block数量为1的kernel，其中唯一的一个block里面有MxN个线程。当MxN的大小超过单个block允许的最大值时，这样的线程划分就无法执行了，需要考虑其他做法。首先，在上面的代码中block数量由实参numBlocks指定为1，但同一个kernel是可以由很多个block并行执行的，这些block有同样的大小。因此在上面这个例子里，我们可以把矩阵分为若干个相同大小的子块，每个子块由一个与子块同样大小的block执行。此外，我们还需要计算当前线程在所有线程中的位置。这个位置可以用到前文中的线程ID，也就是blockIdx和threadIdx，以及另一个内置变量blockDim，也就是每个block的尺寸来求得：因为矩阵每个子块的大小都是相同的，分别求x和y方向上每个线程对应的矩阵索引(j, i)即可，代码如下：

// Kernel definition
__global__ void MatAdd(float A[N][N], float B[N][N],
float C[N][N]) {
int i = blockIdx.x * blockDim.x + threadIdx.x;
int j = blockIdx.y * blockDim.y + threadIdx.y;
if (i < N && j < N)
C[j][i] = A[j][i] + B[j][i];
}

int main() {
...
// Kernel invocation
dim3 threadsPerBlock(16, 16);
dim3 numBlocks(N / threadsPerBlock.x, N / threadsPerBlock.y);
MatAdd<<<numBlocks, threadsPerBlock>>>(A, B, C);
...
}

这里每个block的大小为16x16(共256个线程)，该大小可以任意指定(16x16是常见的划分)。上述例子中假设MxN矩阵的每个维度都可以由blcok中相同维度的线程数整除，但是在实际编程中更常见的情况是没法整除的，此时需要添加一些条件语句来判断是否属于可执行的thread，同时block数量要向上取整。所有block都是独立执行的，MUSA规定所有block可以以任何顺序执行(并行或串行)。这种独立性允许block以任意顺序在任意数量的内核上进行调度，从而使程序员能够编写随硬件核心数量扩展的代码。

同一block内的线程可以通过shared memory来共享数据，并通过同步block内所有线程的执行来协调内存的访问，以此进行协作。更准确地说，可以通过调用内联函数__syncthreads()来指定kernel中的同步点；__syncthreads()可以充当屏障，这意味着同一block内的所有线程都必须在该同步点等待，直到所有线程都运行到这一点才能继续往前执行。为了高效协作和执行，上述shared memory应该是每个MUSA核心附近的低延迟内存，并且__syncthreads()本身应该是轻量级的。

__global__ 执行空间说明符将函数声明为内核。这样的函数：

在设备上执行

可以从主机调用

__global__ 函数必须具有void返回类型，并且不能是类的成员。

对 __global__ 函数的任何调用都必须指定其执行配置。

对 __global__ 函数的调用是异步的，这意味着它在设备完成执行之前返回。

### 5.2.5. 同步函数

void __syncthreads();

在线程块中的所有线程都达到这一点，并且这些线程在 __syncthreads() 之前进行的所有全局和共享内存访问对块中的所有线程都可见之前等待。

__syncthreads() 用于协调同一块的线程之间的通信。当块中的某些线程访问共享内存或全局内存中的相同地址时，其中一些内存访问可能存在写后读、读后写或写后写风险。可以通过在这些访问之间同步线程来避免这些访存风险。

__syncthreads() 在条件代码中是允许的，但前提是条件在整个线程块中的计算方式相同，否则代码执行可能会挂起或产生意外的副作用。
