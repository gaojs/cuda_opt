// 数组加法（C = A + B），用于演示「合并访存 / Coalesced Memory Access」
//
// 同一个加法逻辑用两种线程-元素映射方式实现：
//   1. add_coalesced : 相邻线程访问相邻元素 —— 一个 warp 的 32 个线程访问
//                      连续 128 字节，被合并成 4 个 32B sector，一次事务取完
//   2. add_strided   : 相邻线程访问间隔 cols 个元素 —— 一个 warp 的 32 个线程
//                      落在 32 条相距 64KB 的地址上，需要 32 次独立事务
//
// 两者读取的元素总数完全一样，只是访存模式不同，ncu 报告里
// "Sectors per Request" 会分别是 4 和 32，耗时也会差一个数量级。

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CHECK_CUDA(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                         \
                    cudaGetErrorString(err), __FILE__, __LINE__);               \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

constexpr int N     = 1 << 24;   // 16M 个 float = 64 MB（每个数组）
constexpr int BLOCK = 256;
constexpr int ROWS  = 1024;      // 非合并版本：把数组看成 ROWS x COLS 的列主序

// ---------------------------------------------------------------------------
// 合并访存：线程 i 处理元素 i
//   warp 内 32 个线程 -> 地址 a+0, a+4, ..., a+124  => 连续 128B
//   128B = 4 个 32B sector，只需 4 次内存事务
// ---------------------------------------------------------------------------
__global__ void add_coalesced(const float* __restrict__ a,
                              const float* __restrict__ b,
                              float* __restrict__ c,
                              int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// ---------------------------------------------------------------------------
// 非合并访存：相邻线程处理的元素下标相差 cols（此处 cols = 16384，即 64KB）
//   warp 内 32 个线程 -> 32 条互不相邻的地址 => 32 个独立 sector
//   每次事务只用到其中 4 字节，带宽利用率被浪费掉 8 倍
// ---------------------------------------------------------------------------
__global__ void add_strided(const float* __restrict__ a,
                            const float* __restrict__ b,
                            float* __restrict__ c,
                            int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) return;

    const int cols = n / ROWS;
    int row = tid % ROWS;
    int col = tid / ROWS;
    int i = row * cols + col;   // 相邻线程的地址相差 cols * 4 字节

    c[i] = a[i] + b[i];
}

// ---------------------------------------------------------------------------
// 计时辅助
// ---------------------------------------------------------------------------
float timeit(void (*launch)(const float*, const float*, float*, int),
             const float* d_a, const float* d_b, float* d_c, int n,
             int iters, dim3 grid, dim3 block) {
    // warmup
    launch<<<grid, block>>>(d_a, d_b, d_c, n);
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    CHECK_CUDA(cudaEventRecord(start));
    for (int k = 0; k < iters; k++) {
        launch<<<grid, block>>>(d_a, d_b, d_c, n);
    }
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / iters;
}

// 把 __global__ 函数包成普通函数指针，便于复用计时函数
static void launch_coalesced(const float* a, const float* b, float* c, int n) {
    add_coalesced<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(a, b, c, n);
}
static void launch_strided(const float* a, const float* b, float* c, int n) {
    add_strided<<<(n + BLOCK - 1) / BLOCK, BLOCK>>>(a, b, c, n);
}

int main() {
    // ---------------- 打印设备信息 ----------------
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    int smCount = prop.multiProcessorCount;
    // GDDR6X 显存位宽 336 bit，等效频率 21 Gbps
    double peakBW = 2.0 * prop.memoryClockRate * 1e3 * (prop.memoryBusWidth / 8) / 1e9;

    printf("Device            : %s\n", prop.name);
    printf("SM count          : %d\n", smCount);
    printf("Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("Memory bus width  : %d bit\n", prop.memoryBusWidth);
    printf("Peak DRAM BW      : %.1f GB/s (理论值)\n", peakBW);
    printf("N                 : %d floats (%.0f MB / 数组)\n\n", N, N * 4.0 / (1 << 20));

    // ---------------- 申请主机/设备内存 ----------------
    size_t bytes = (size_t)N * sizeof(float);
    float *h_a = (float*)malloc(bytes);
    float *h_b = (float*)malloc(bytes);
    float *h_c = (float*)malloc(bytes);
    float *d_a, *d_b, *d_c;
    CHECK_CUDA(cudaMalloc(&d_a, bytes));
    CHECK_CUDA(cudaMalloc(&d_b, bytes));
    CHECK_CUDA(cudaMalloc(&d_c, bytes));

    for (int i = 0; i < N; i++) {
        h_a[i] = 1.0f;
        h_b[i] = 2.0f;
    }
    CHECK_CUDA(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    dim3 grid((N + BLOCK - 1) / BLOCK);
    dim3 block(BLOCK);
    const int iters = 20;

    // ---------------- 合并访存 ----------------
    float ms_coalesced = timeit(launch_coalesced, d_a, d_b, d_c, N, iters, grid, block);
    CHECK_CUDA(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    bool ok1 = true;
    for (int i = 0; i < N; i++) {
        if (h_c[i] != 3.0f) { ok1 = false; break; }
    }

    // ---------------- 非合并访存 ----------------
    CHECK_CUDA(cudaMemset(d_c, 0, bytes));
    float ms_strided = timeit(launch_strided, d_a, d_b, d_c, N, iters, grid, block);
    CHECK_CUDA(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    bool ok2 = true;
    for (int i = 0; i < N; i++) {
        if (h_c[i] != 3.0f) { ok2 = false; break; }
    }

    // 每个元素读 a、b 各 4B，写 c 4B => 12 B/element
    double gbytes = 3.0 * bytes / 1e9;
    double bw_coalesced = gbytes / (ms_coalesced * 1e-3);
    double bw_strided   = gbytes / (ms_strided   * 1e-3);

    printf("--------------------------------------------------------------------\n");
    printf("%-16s %12s %12s %12s %8s\n", "kernel", "time(us)", "BW(GB/s)", "BW/peak", "check");
    printf("--------------------------------------------------------------------\n");
    printf("%-16s %12.2f %12.1f %11.1f%% %8s\n", "add_coalesced",
           ms_coalesced * 1e3, bw_coalesced, bw_coalesced / peakBW * 100, ok1 ? "OK" : "FAIL");
    printf("%-16s %12.2f %12.1f %11.1f%% %8s\n", "add_strided",
           ms_strided * 1e3, bw_strided, bw_strided / peakBW * 100, ok2 ? "OK" : "FAIL");
    printf("--------------------------------------------------------------------\n");
    printf("strided 比 coalesced 慢 %.2fx\n", ms_strided / ms_coalesced);

    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_c));
    free(h_a); free(h_b); free(h_c);
    return 0;
}
