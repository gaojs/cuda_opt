# 优化 CUDA 中的并行归约

**Mark Harris**  
NVIDIA 开发者技术部

> 原文：Optimizing Parallel Reduction in CUDA（Mark Harris, NVIDIA Developer Technology）

---

## 2. 并行归约

- 一种常见且重要的数据并行原语
- 在 CUDA 中易于实现
- 但很难做到正确高效
- 是一个极佳的性能优化示例
- 我们将逐步讲解 7 个不同版本
- 展示若干重要的优化策略

---

## 3. 并行归约

- 在每个线程块内使用基于树的方法
- 需要能够使用多个线程块
  - 以处理非常大的数组
  - 以让 GPU 上的所有多处理器保持忙碌
- 每个线程块归约数组的一部分
- 但如何在各个线程块之间传递部分结果？

```text
4  7  5  9        3  1  7  0  4  1  6  3
   \ /  \ /          \ /  \ /  \ /  \ /
   11   14           4    7    5    9
     \  /               \  /    \  /
      25                 11      14
                            \   /
                             25
```

---

## 4. 问题：全局同步

- 如果能够跨所有线程块同步，就能轻松归约超大数组，对吗？
- 每个块产生结果后进行全局同步
- 当所有块都到达同步点后，递归继续
- 但 CUDA 没有全局同步。为什么？
  - 对于处理器数量众多的 GPU，在硬件中实现代价高昂
  - 会迫使程序员限制运行的块数（不得超过“多处理器数量 × 每个多处理器的常驻块数”）以避免死锁，这可能会降低整体效率
- 解决方案：分解为多个内核
  - 内核启动充当全局同步点
  - 内核启动的硬件开销可忽略，软件开销也很低

---

## 5. 解决方案：内核分解

- 通过将计算分解为多次内核调用来避免全局同步
- 对于归约而言，各层的代码相同
  - 递归地调用内核

```text
第 0 层：8 个块
4 7 5 9 | 11 14 | 25 | 3 1 7 0 | 4 1 6 3 | ...
    第 1 层：1 个块
4 7 5 9 | 11 14 | 25 | 3 1 7 0 | 4 1 6 3 | ...
```

---

## 6. 我们的优化目标是什么？

- 我们应该努力达到 GPU 的峰值性能
- 选择正确的指标：
  - GFLOP/s：适用于计算受限的内核
  - 带宽：适用于内存受限的内核
- 归约的算术强度非常低
  - 每加载一个元素只做 1 次浮点运算（带宽最优）
- 因此我们应追求峰值带宽
- 本示例使用 G80 GPU
  - 384 位内存接口，900 MHz DDR
  - 384 × 1800 / 8 = 86.4 GB/s

---

## 7. 归约 #1：交错寻址

```cuda
__global__ void reduce0(int *g_idata, int *g_odata) {
    extern __shared__ int sdata[];
    // each thread loads one element from global to shared mem
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    sdata[tid] = g_idata[i];
    __syncthreads();

    // do reduction in shared mem
    for(unsigned int s=1; s < blockDim.x; s *= 2) {
        if (tid % (2*s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // write result for this block to global mem
    if (tid == 0) g_odata[blockIdx.x] = sdata[0];
}
```

---

## 8. 并行归约：交错寻址

初始值（共享内存）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 10 | 1 | 8 | -1 | 0 | -2 | 3 | 5 | -2 | -3 | 2 | 7 | 0 | 11 | 0 | 2 |

第 1 步（步长 1，活动线程 ID：0、2、4、6、8、10、12、14）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 11 | 1 | 7 | -1 | -2 | -2 | 8 | 5 | -5 | -3 | 9 | 7 | 11 | 11 | 2 | 2 |

第 2 步（步长 2，活动线程 ID：0、4、8、12）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 18 | 1 | 7 | -1 | 6 | -2 | 8 | 5 | 4 | -3 | 9 | 7 | 13 | 11 | 2 | 2 |

第 3 步（步长 4，活动线程 ID：0、8）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 24 | 1 | 7 | -1 | 6 | -2 | 8 | 5 | 17 | -3 | 9 | 7 | 13 | 11 | 2 | 2 |

第 4 步（步长 8，活动线程 ID：0）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 41 | 1 | 7 | -1 | 6 | -2 | 8 | 5 | 17 | -3 | 9 | 7 | 13 | 11 | 2 | 2 |

---

## 9. 归约 #1：交错寻址

```cuda
__global__ void reduce1(int *g_idata, int *g_odata) {
    extern __shared__ int sdata[];
    // each thread loads one element from global to shared mem
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
    sdata[tid] = g_idata[i];
    __syncthreads();

    // do reduction in shared mem
    for (unsigned int s=1; s < blockDim.x; s *= 2) {
        if (tid % (2*s) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // write result for this block to global mem
    if (tid == 0) g_odata[blockIdx.x] = sdata[0];
}
```

**问题：高度分化的 warp 效率非常低，而且 `%` 运算符非常慢。**

---

## 10. 400 万元素归约的性能

| 步骤 | 时间（2²² 个 int） | 带宽 |
|---|---|---|
| 内核 1：交错寻址，存在分化分支 | 8.054 ms | 2.083 GB/s |

注：所有测试的块大小均为 128 个线程。

---

## 11. 归约 #2：交错寻址

只需将内层循环中的分化分支：

```cuda
for (unsigned int s=1; s < blockDim.x; s *= 2) {
    if (tid % (2*s) == 0) {
        sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
}
```

替换为跨步索引和非分化分支：

```cuda
for (unsigned int s=1; s < blockDim.x; s *= 2) {
    int index = 2 * s * tid;
    if (index < blockDim.x) {
        sdata[index] += sdata[index + s];
    }
    __syncthreads();
}
```

---

## 12. 并行归约：交错寻址

初始值（共享内存）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 10 | 1 | 8 | -1 | 0 | -2 | 3 | 5 | -2 | -3 | 2 | 7 | 0 | 11 | 0 | 2 |

第 1 步（步长 1，活动线程 ID：0–7）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 11 | 1 | 7 | -1 | -2 | -2 | 8 | 5 | -5 | -3 | 9 | 7 | 11 | 11 | 2 | 2 |

第 2 步（步长 2，活动线程 ID：0–3）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 18 | 1 | 7 | -1 | 6 | -2 | 8 | 5 | 4 | -3 | 9 | 7 | 13 | 11 | 2 | 2 |

第 3 步（步长 4，活动线程 ID：0–1）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 24 | 1 | 7 | -1 | 6 | -2 | 8 | 5 | 17 | -3 | 9 | 7 | 13 | 11 | 2 | 2 |

第 4 步（步长 8，活动线程 ID：0）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 41 | 1 | 7 | -1 | 6 | -2 | 8 | 5 | 17 | -3 | 9 | 7 | 13 | 11 | 2 | 2 |

**新问题：共享内存 bank 冲突。**

---

## 13. 400 万元素归约的性能

| 步骤 | 时间（2²² 个 int） | 带宽 | 加速比 | 累计加速比 |
|---|---|---|---|---|
| 内核 1：交错寻址，存在分化分支 | 8.054 ms | 2.083 GB/s | — | — |
| 内核 2：交错寻址，存在 bank 冲突 | 3.456 ms | 4.854 GB/s | 2.33x | 2.33x |

---

## 14. 并行归约：顺序寻址

初始值（共享内存）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 10 | 1 | 8 | -1 | 0 | -2 | 3 | 5 | -2 | -3 | 2 | 7 | 0 | 11 | 0 | 2 |

第 1 步（步长 8，活动线程 ID：0–7）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 8 | -2 | 10 | 6 | 0 | 9 | 3 | 7 | -2 | -3 | 2 | 7 | 0 | 11 | 0 | 2 |

第 2 步（步长 4，活动线程 ID：0–3）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 8 | 7 | 13 | 13 | 0 | 9 | 3 | 7 | -2 | -3 | 2 | 7 | 0 | 11 | 0 | 2 |

第 3 步（步长 2，活动线程 ID：0–1）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 21 | 20 | 13 | 13 | 0 | 9 | 3 | 7 | -2 | -3 | 2 | 7 | 0 | 11 | 0 | 2 |

第 4 步（步长 1，活动线程 ID：0）：

| 线程 ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 值 | 41 | 20 | 13 | 13 | 0 | 9 | 3 | 7 | -2 | -3 | 2 | 7 | 0 | 11 | 0 | 2 |

顺序寻址不会产生 bank 冲突。

---

## 15. 归约 #3：顺序寻址

只需将内层循环中的跨步索引：

```cuda
for (unsigned int s=1; s < blockDim.x; s *= 2) {
    int index = 2 * s * tid;
    if (index < blockDim.x) {
        sdata[index] += sdata[index + s];
    }
    __syncthreads();
}
```

替换为反向循环和基于线程 ID 的索引：

```cuda
for (unsigned int s=blockDim.x/2; s>0; s>>=1) {
    if (tid < s) {
        sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
}
```

---

## 16. 400 万元素归约的性能

| 步骤 | 时间（2²² 个 int） | 带宽 | 加速比 | 累计加速比 |
|---|---|---|---|---|
| 内核 1：交错寻址，存在分化分支 | 8.054 ms | 2.083 GB/s | — | — |
| 内核 2：交错寻址，存在 bank 冲突 | 3.456 ms | 4.854 GB/s | 2.33x | 2.33x |
| 内核 3：顺序寻址 | 1.722 ms | 9.741 GB/s | 2.01x | 4.68x |

---

## 17. 空闲线程

```cuda
for (unsigned int s=blockDim.x/2; s>0; s>>=1) {
    if (tid < s) {
        sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
}
```

**问题：在第一次循环迭代时，一半的线程处于空闲状态！**

这是一种浪费……

---

## 18. 归约 #4：加载时完成第一次相加

将“每个线程从全局内存加载一个元素到共享内存”：

```cuda
// each thread loads one element from global to shared mem
unsigned int tid = threadIdx.x;
unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
sdata[tid] = g_idata[i];
__syncthreads();
```

替换为两次加载并在加载时完成归约的第一次相加（同时将块数减半）：

```cuda
// perform first level of reduction,
// reading from global memory, writing to shared memory
unsigned int tid = threadIdx.x;
unsigned int i = blockIdx.x*(blockDim.x*2) + threadIdx.x;
sdata[tid] = g_idata[i] + g_idata[i+blockDim.x];
__syncthreads();
```

---

## 19. 400 万元素归约的性能

| 步骤 | 时间（2²² 个 int） | 带宽 | 加速比 | 累计加速比 |
|---|---|---|---|---|
| 内核 1：交错寻址，存在分化分支 | 8.054 ms | 2.083 GB/s | — | — |
| 内核 2：交错寻址，存在 bank 冲突 | 3.456 ms | 4.854 GB/s | 2.33x | 2.33x |
| 内核 3：顺序寻址 | 1.722 ms | 9.741 GB/s | 2.01x | 4.68x |
| 内核 4：全局加载时完成第一次相加 | 0.965 ms | 17.377 GB/s | 1.78x | 8.34x |

---

## 20. 指令瓶颈

- 在 17 GB/s 下，我们离带宽上限还很远
- 而且我们知道归约的算术强度很低
- 因此可能的瓶颈是指令开销
- 辅助指令：不属于核心计算的加载、存储或算术指令
  - 换句话说：地址运算和循环开销
- 策略：展开循环

---

## 21. 展开最后一个 warp

- 随着归约进行，“活动”线程数不断减少
- 当 `s <= 32` 时，只剩一个 warp
- 在一个 warp 内，指令是 SIMD 同步的
- 这意味着当 `s <= 32` 时：
  - 不需要 `__syncthreads()`
  - 不需要 `if (tid < s)`，因为它不会节省任何工作
- 让我们展开内层循环的最后 6 次迭代

---

## 22. 归约 #5：展开最后一个 warp

```cuda
__device__ void warpReduce(volatile int* sdata, int tid) {
    sdata[tid] += sdata[tid + 32];
    sdata[tid] += sdata[tid + 16];
    sdata[tid] += sdata[tid +  8];
    sdata[tid] += sdata[tid +  4];
    sdata[tid] += sdata[tid +  2];
    sdata[tid] += sdata[tid +  1];
}

// later…
for (unsigned int s=blockDim.x/2; s>32; s>>=1) {
    if (tid < s)
        sdata[tid] += sdata[tid + s];
    __syncthreads();
}
if (tid < 32) warpReduce(sdata, tid);
```

注意：这能节省所有 warp 中的无用工作，而不仅仅是最后一个 warp！如果不展开，所有 warp 都会执行 `for` 循环和 `if` 语句的每一次迭代。

**重要：为了确保正确性，我们必须使用 `volatile` 关键字！**

---

## 23. 400 万元素归约的性能

| 步骤 | 时间（2²² 个 int） | 带宽 | 加速比 | 累计加速比 |
|---|---|---|---|---|
| 内核 1：交错寻址，存在分化分支 | 8.054 ms | 2.083 GB/s | — | — |
| 内核 2：交错寻址，存在 bank 冲突 | 3.456 ms | 4.854 GB/s | 2.33x | 2.33x |
| 内核 3：顺序寻址 | 1.722 ms | 9.741 GB/s | 2.01x | 4.68x |
| 内核 4：全局加载时完成第一次相加 | 0.965 ms | 17.377 GB/s | 1.78x | 8.34x |
| 内核 5：展开最后一个 warp | 0.536 ms | 31.289 GB/s | 1.8x | 15.01x |

---

## 24. 完全展开

- 如果在编译时知道迭代次数，就可以完全展开归约
- 幸运的是，GPU 将块大小限制为 512 个线程
- 而且我们坚持使用 2 的幂作为块大小
- 因此可以很容易地针对固定块大小进行展开
- 但我们需要通用性——如何对编译时未知的块大小进行展开？
- 模板可以解决这个问题！
- CUDA 支持在设备函数和主机函数上使用 C++ 模板参数

---

## 25. 使用模板展开

将块大小指定为函数模板参数：

```cuda
template <unsigned int blockSize>
__global__ void reduce5(int *g_idata, int *g_odata)
```

---

## 26. 归约 #6：完全展开

```cuda
if (blockSize >= 512) {
    if (tid < 256) { sdata[tid] += sdata[tid + 256]; } __syncthreads(); }
if (blockSize >= 256) {
    if (tid < 128) { sdata[tid] += sdata[tid + 128]; } __syncthreads(); }
if (blockSize >= 128) {
    if (tid <  64) { sdata[tid] += sdata[tid +  64]; } __syncthreads(); }
if (tid < 32) warpReduce<blockSize>(sdata, tid);
```

注意：上述所有 `if (blockSize >= ...)` 判断都会在编译期求值，从而得到非常高效的内层循环！

```cuda
template <unsigned int blockSize>
__device__ void warpReduce(volatile int* sdata, int tid) {
    if (blockSize >= 64) sdata[tid] += sdata[tid + 32];
    if (blockSize >= 32) sdata[tid] += sdata[tid + 16];
    if (blockSize >= 16) sdata[tid] += sdata[tid +  8];
    if (blockSize >=  8) sdata[tid] += sdata[tid +  4];
    if (blockSize >=  4) sdata[tid] += sdata[tid +  2];
    if (blockSize >=  2) sdata[tid] += sdata[tid +  1];
}
```

---

## 27. 调用模板内核

难道我们仍然需要在编译时确定块大小吗？

不需要，只需用一个 `switch` 语句处理 10 种可能的块大小：

```cuda
switch (threads)
{
case 512:
    reduce5<512><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case 256:
    reduce5<256><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case 128:
    reduce5<128><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case 64:
    reduce5< 64><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case 32:
    reduce5< 32><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case 16:
    reduce5< 16><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case  8:
    reduce5<  8><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case  4:
    reduce5<  4><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case  2:
    reduce5< 2><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
case  1:
    reduce5<  1><<< dimGrid, dimBlock, smemSize >>>(d_idata, d_odata); break;
}
```

---

## 28. 400 万元素归约的性能

| 步骤 | 时间（2²² 个 int） | 带宽 | 加速比 | 累计加速比 |
|---|---|---|---|---|
| 内核 1：交错寻址，存在分化分支 | 8.054 ms | 2.083 GB/s | — | — |
| 内核 2：交错寻址，存在 bank 冲突 | 3.456 ms | 4.854 GB/s | 2.33x | 2.33x |
| 内核 3：顺序寻址 | 1.722 ms | 9.741 GB/s | 2.01x | 4.68x |
| 内核 4：全局加载时完成第一次相加 | 0.965 ms | 17.377 GB/s | 1.78x | 8.34x |
| 内核 5：展开最后一个 warp | 0.536 ms | 31.289 GB/s | 1.8x | 15.01x |
| 内核 6：完全展开 | 0.381 ms | 43.996 GB/s | 1.41x | 21.16x |

---

## 29. 并行归约的复杂度

- 共有 log(N) 个并行步骤，第 S 步执行 N/2^S 次独立操作
- 步骤复杂度为 O(log N)
- 对于 N=2^D，共执行 Σ(S∈[1..D]) 2^(D−S) = N−1 次操作
- 工作复杂度为 O(N)——它是工作高效的
  - 即执行的运算次数不多于串行算法
- 当有 P 个线程（P 个处理器）物理并行时，时间复杂度为 O(N/P + log N)
  - 与串行归约的 O(N) 相比
- 在线程块内，N=P，因此为 O(log N)

---

## 30. 成本如何？

- 并行算法的成本 = 处理器数 × 时间复杂度
- 分配线程而不是处理器：O(N) 个线程
- 时间复杂度为 O(log N)，因此成本为 O(N log N)：不具备成本效率！
- 布伦特（Brent）定理建议使用 O(N/log N) 个线程
  - 每个线程执行 O(log N) 的串行工作
  - 然后所有 O(N/log N) 个线程协作 O(log N) 步
- 成本 = O((N/log N) × log N) = O(N)，具备成本效率
  - 有时称为算法级联（algorithm cascading）
  - 在实践中可以带来显著的加速

---

## 31. 算法级联

- 结合串行归约和并行归约
- 每个线程加载多个元素并将它们求和后写入共享内存
- 在共享内存中进行基于树的归约
- 布伦特定理指出，每个线程应对 O(log n) 个元素求和
  - 即每个块 1024 或 2048 个元素，而不是 256 个
- 根据我的经验，进一步增大这个数量是有益的
  - 每个线程做更多工作可能带来更好的延迟隐藏
  - 每个块更多线程可减少递归内核调用的层数
  - 最后几层块数很少时，内核启动开销很高
- 在 G80 上，最佳性能配置为 64–256 个块、每块 128 个线程
  - 每个线程处理 1024–4096 个元素

---

## 32. 归约 #7：每线程多次相加

将“加载两个元素并相加”：

```cuda
unsigned int tid = threadIdx.x;
unsigned int i = blockIdx.x*(blockDim.x*2) + threadIdx.x;
sdata[tid] = g_idata[i] + g_idata[i+blockDim.x];
__syncthreads();
```

替换为用 `while` 循环按需累加尽可能多的元素：

```cuda
unsigned int tid = threadIdx.x;
unsigned int i = blockIdx.x*(blockSize*2) + threadIdx.x;
unsigned int gridSize = blockSize*2*gridDim.x;
sdata[tid] = 0;
while (i < n) {
    sdata[tid] += g_idata[i] + g_idata[i+blockSize];
    i += gridSize;
}
__syncthreads();
```

---

## 33. 归约 #7：每线程多次相加

将“加载两个元素并相加”：

```cuda
unsigned int tid = threadIdx.x;
unsigned int i = blockIdx.x*(blockDim.x*2) + threadIdx.x;
sdata[tid] = g_idata[i] + g_idata[i+blockDim.x];
__syncthreads();
```

替换为用 `while` 循环按需累加尽可能多的元素：

```cuda
unsigned int tid = threadIdx.x;
unsigned int i = blockIdx.x*(blockSize*2) + threadIdx.x;
unsigned int gridSize = blockSize*2*gridDim.x;
sdata[tid] = 0;
while (i < n) {
    sdata[tid] += g_idata[i] + g_idata[i+blockSize];
    i += gridSize;
}
__syncthreads();
```

注意：使用 `gridSize` 作为循环步长以保持内存访问合并（coalescing）！

---

## 34. 400 万元素归约的性能

| 步骤 | 时间（2²² 个 int） | 带宽 | 加速比 | 累计加速比 |
|---|---|---|---|---|
| 内核 1：交错寻址，存在分化分支 | 8.054 ms | 2.083 GB/s | — | — |
| 内核 2：交错寻址，存在 bank 冲突 | 3.456 ms | 4.854 GB/s | 2.33x | 2.33x |
| 内核 3：顺序寻址 | 1.722 ms | 9.741 GB/s | 2.01x | 4.68x |
| 内核 4：全局加载时完成第一次相加 | 0.965 ms | 17.377 GB/s | 1.78x | 8.34x |
| 内核 5：展开最后一个 warp | 0.536 ms | 31.289 GB/s | 1.8x | 15.01x |
| 内核 6：完全展开 | 0.381 ms | 43.996 GB/s | 1.41x | 21.16x |
| 内核 7：每线程处理多个元素 | 0.268 ms | 62.671 GB/s | 1.42x | 30.04x |

内核 7 处理 3200 万元素时：73 GB/s！

---

## 35. 最终优化内核

```cuda
template <unsigned int blockSize>
__device__ void warpReduce(volatile int *sdata, unsigned int tid) {
    if (blockSize >=  64) sdata[tid] += sdata[tid + 32];
    if (blockSize >=  32) sdata[tid] += sdata[tid + 16];
    if (blockSize >=  16) sdata[tid] += sdata[tid +  8];
    if (blockSize >=   8) sdata[tid] += sdata[tid +  4];
    if (blockSize >=   4) sdata[tid] += sdata[tid +  2];
    if (blockSize >=   2) sdata[tid] += sdata[tid +  1];
}

template <unsigned int blockSize>
__global__ void reduce6(int *g_idata, int *g_odata, unsigned int n) {
    extern __shared__ int sdata[];
    unsigned int tid = threadIdx.x;
    unsigned int i = blockIdx.x*(blockSize*2) + tid;
    unsigned int gridSize = blockSize*2*gridDim.x;
    sdata[tid] = 0;
    while (i < n) { sdata[tid] += g_idata[i] + g_idata[i+blockSize];  i += gridSize;  }
    __syncthreads();
    if (blockSize >= 512) { if (tid < 256) { sdata[tid] += sdata[tid + 256]; } __syncthreads(); }
    if (blockSize >= 256) { if (tid < 128) { sdata[tid] += sdata[tid + 128]; } __syncthreads(); }
    if (blockSize >= 128) { if (tid <  64) { sdata[tid] += sdata[tid +  64]; } __syncthreads(); }
    if (tid < 32) warpReduce(sdata, tid);
    if (tid == 0) g_odata[blockIdx.x] = sdata[0];
}
```

---

## 36. 性能对比

图中横轴为元素数量（131072 至 33554432），纵轴为时间（0.01 至 10 ms，对数坐标），曲线分别对应：

1. 交错寻址：存在分化分支
2. 交错寻址：存在 bank 冲突
3. 顺序寻址
4. 全局加载时完成第一次相加
5. 展开最后一个 warp
6. 完全展开
7. 每线程处理多个元素（最多 64 个块）

---

## 37. 优化类型

一个有趣的观察：

- **算法优化**
  - 寻址方式的变化、算法级联
  - 合计带来 **11.84x** 的加速！
- **代码优化**
  - 循环展开
  - 合计带来 **2.54x** 的加速

---

## 38. 结论

- 理解 CUDA 的性能特征
  - 内存合并（memory coalescing）
  - 分化分支（divergent branching）
  - bank 冲突（bank conflicts）
  - 延迟隐藏（latency hiding）
- 使用峰值性能指标来指导优化
- 理解并行算法复杂度理论
- 知道如何识别瓶颈类型
  - 例如内存、核心计算或指令开销
- 先优化算法，再展开循环
- 使用模板参数生成最优代码

有问题请联系：mharris@nvidia.com
