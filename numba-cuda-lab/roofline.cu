#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>

// ============================================================
// CUDA error checking
// ============================================================

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                       \
            fprintf(stderr, "CUDA Error at %s:%d: %s\n",                \
                    __FILE__, __LINE__, cudaGetErrorString(err));       \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)

constexpr int N = 2'000'000;
constexpr int TOTAL_FMA_PER_THREAD = 2048;

constexpr int NUM_WARMUP = 5;
constexpr int NUM_REPEAT = 20;


// ============================================================
// FP32 compute-bound kernel
//
// ACCUMULATORS: number of independent FMA chains
// UNROLL: loop unrolling factor
//
// Each thread executes:
// ACCUMULATORS * ITERATIONS = 2048 FMA
//
// Each FMA = 2 FLOPs
// Total = 4096 FLOPs per element
// ============================================================

template<int ACCUMULATORS, int UNROLL>
__global__ void compute_bound_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int n)
{
    static_assert(ACCUMULATORS == 1 ||
                  ACCUMULATORS == 2 ||
                  ACCUMULATORS == 4 ||
                  ACCUMULATORS == 8 ||
                  ACCUMULATORS == 16,
                  "Unsupported accumulator count");

    static_assert(UNROLL == 1 || UNROLL == 4 || UNROLL == 8,
                  "Unsupported unroll factor");

    constexpr int ITERATIONS =
        TOTAL_FMA_PER_THREAD / ACCUMULATORS;

    static_assert(TOTAL_FMA_PER_THREAD % ACCUMULATORS == 0,
                  "Invalid FMA count");

    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    const float base = a[idx] + b[idx];

    constexpr float c_mult = 1.00001f;
    constexpr float c_add  = 0.00002f;

    // --------------------------------------------------------
    // Initialize independent accumulators
    // --------------------------------------------------------

    float x[ACCUMULATORS];

    #pragma unroll
    for (int i = 0; i < ACCUMULATORS; ++i) {
        x[i] = base * (1.0f + 0.1f * i);
    }

    // --------------------------------------------------------
    // Main FMA loop
    // --------------------------------------------------------

    constexpr int OUTER_ITERATIONS = ITERATIONS / UNROLL;

    #pragma unroll 1
    for (int i = 0; i < OUTER_ITERATIONS; ++i) {

        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {

            #pragma unroll
            for (int j = 0; j < ACCUMULATORS; ++j) {
                x[j] = fmaf(x[j], c_mult, c_add);
            }
        }
    }

    // --------------------------------------------------------
    // Reduce accumulators
    // --------------------------------------------------------

    float sum = 0.0f;

    #pragma unroll
    for (int i = 0; i < ACCUMULATORS; ++i) {
        sum += x[i];
    }

    c[idx] = sum * (1.0f / ACCUMULATORS);
}


// ============================================================
// Benchmark one kernel configuration
// ============================================================

template<int ACCUMULATORS, int UNROLL>
double benchmark_kernel(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int n,
    int threads_per_block)
{
    const int blocks =
        (n + threads_per_block - 1) / threads_per_block;

    // Warmup
    for (int i = 0; i < NUM_WARMUP; ++i) {

        compute_bound_kernel<ACCUMULATORS, UNROLL>
            <<<blocks, threads_per_block>>>(
                d_a, d_b, d_c, n);
    }

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < NUM_REPEAT; ++i) {

        compute_bound_kernel<ACCUMULATORS, UNROLL>
            <<<blocks, threads_per_block>>>(
                d_a, d_b, d_c, n);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    CUDA_CHECK(cudaGetLastError());

    float total_ms = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &total_ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return static_cast<double>(total_ms) / NUM_REPEAT;
}


// ============================================================
// Run one configuration
// ============================================================

template<int ACCUMULATORS, int UNROLL>
void run_configuration(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int threads_per_block,
    double& best_ms)
{
    constexpr double FLOPS_PER_ELEMENT =
        TOTAL_FMA_PER_THREAD * 2.0;

    const double avg_ms =
        benchmark_kernel<ACCUMULATORS, UNROLL>(
            d_a, d_b, d_c, N, threads_per_block);

    const double total_flops =
        static_cast<double>(N) * FLOPS_PER_ELEMENT;

    const double tflops =
        total_flops / (avg_ms * 1.0e-3) / 1.0e12;

    printf("%12d %12d %12d %15.6f %15.3f\n",
           ACCUMULATORS,
           UNROLL,
           threads_per_block,
           avg_ms,
           tflops);

    best_ms = std::min(best_ms, avg_ms);
}


// ============================================================
// Dispatch templates
// ============================================================

template<int ACCUMULATORS>
void run_unroll_configs(
    const float* d_a,
    const float* d_b,
    float* d_c,
    int threads,
    double& best_ms)
{
    run_configuration<ACCUMULATORS, 1>(
        d_a, d_b, d_c, threads, best_ms);

    run_configuration<ACCUMULATORS, 4>(
        d_a, d_b, d_c, threads, best_ms);

    run_configuration<ACCUMULATORS, 8>(
        d_a, d_b, d_c, threads, best_ms);
}


template<int ACCUMULATORS>
void run_block_configs(
    const float* d_a,
    const float* d_b,
    float* d_c,
    double& best_ms)
{
    constexpr int BLOCK_SIZES[] = {
        128, 256, 512, 1024
    };

    for (int threads : BLOCK_SIZES) {

        run_unroll_configs<ACCUMULATORS>(
            d_a, d_b, d_c, threads, best_ms);
    }
}


// ============================================================
// Main
// ============================================================

int main()
{
    printf("============================================\n");
    printf(" CUDA FP32 Throughput Benchmark\n");
    printf("============================================\n");

    // --------------------------------------------------------
    // GPU information
    // --------------------------------------------------------

    int device_id = 0;

    CUDA_CHECK(cudaGetDevice(&device_id));

    cudaDeviceProp prop;

    CUDA_CHECK(cudaGetDeviceProperties(
        &prop, device_id));

    printf("GPU:              %s\n", prop.name);
    printf("Compute Capability: %d.%d\n",
           prop.major, prop.minor);
    printf("SM Count:         %d\n",
           prop.multiProcessorCount);
    printf("Max Threads/SM:   %d\n",
           prop.maxThreadsPerMultiProcessor);
    printf("Max Clock:        %.3f GHz\n",
           prop.clockRate / 1.0e6);

    // --------------------------------------------------------
    // Allocate host memory
    // --------------------------------------------------------

    std::vector<float> h_a(N, 1.0f);
    std::vector<float> h_b(N, 1.0f);
    std::vector<float> h_c(N, 0.0f);

    // --------------------------------------------------------
    // Allocate device memory
    // --------------------------------------------------------

    float *d_a = nullptr;
    float *d_b = nullptr;
    float *d_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_c, N * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(
        d_a, h_a.data(), N * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_b, h_b.data(), N * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(
        d_c, 0, N * sizeof(float)));

    // --------------------------------------------------------
    // Benchmark
    // --------------------------------------------------------

    printf("\nN = %d\n", N);
    printf("FMA per thread = %d\n", TOTAL_FMA_PER_THREAD);
    printf("FLOPs per element = %d\n",
           TOTAL_FMA_PER_THREAD * 2);

    printf("\n");
    printf("%12s %12s %12s %15s %15s\n",
           "Accumulators",
           "Unroll",
           "BlockSize",
           "Time(ms)",
           "TFLOPS");

    printf("--------------------------------------------------------------------------\n");

    double best_ms = 1.0e30;

    run_block_configs<1>(
        d_a, d_b, d_c, best_ms);

    run_block_configs<2>(
        d_a, d_b, d_c, best_ms);

    run_block_configs<4>(
        d_a, d_b, d_c, best_ms);

    run_block_configs<8>(
        d_a, d_b, d_c, best_ms);

    run_block_configs<16>(
        d_a, d_b, d_c, best_ms);

    // --------------------------------------------------------
    // Best result
    // --------------------------------------------------------

    const double total_flops =
        static_cast<double>(N) *
        TOTAL_FMA_PER_THREAD * 2.0;

    const double best_tflops =
        total_flops / (best_ms * 1.0e-3) / 1.0e12;

    printf("\n============================================\n");
    printf("Best Performance\n");
    printf("============================================\n");

    printf("Best kernel time: %.6f ms\n", best_ms);
    printf("Best FP32:        %.3f TFLOPS\n", best_tflops);

    // --------------------------------------------------------
    // Validation
    // --------------------------------------------------------

    CUDA_CHECK(cudaMemcpy(
        h_c.data(),
        d_c,
        N * sizeof(float),
        cudaMemcpyDeviceToHost));

    printf("\nOutput sample: %.8f\n", h_c[0]);

    // --------------------------------------------------------
    // Cleanup
    // --------------------------------------------------------

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));

    printf("\nBenchmark finished.\n");

    return 0;
} 