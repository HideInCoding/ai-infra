#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <iostream>

// 测试设定的超参数
#define BR 3    // Q 的分块大小 (Row Block)
#define BC 2    // K, V 的分块大小 (Col Block)
#define D 2     // Head Dimension (hidden_dim)

/**
 * FlashAttention-v1 风格简易 Kernel (无 Softmax)
 * 适配 N=6, BR=3, BC=2, D=2
 * 
 * 架构特点：Grid 按 K/V 划分（grid_size = N/BC），每个 Block 内部外层循环遍历 Q 分块。
 * 多线程并行计算后，通过 atomicAdd 累加写入 Global Memory 中的 O。
 */
__global__ void flash_attn_no_softmax_kernel_v1(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const int N
) {
    // 1. 当前 CUDA Block 处理 K, V 的第 k_block_idx 个分块 [BC, D]
    const int k_block_idx = blockIdx.x;
    const int tid = threadIdx.x; // blockDim.x = BC = 2

    // 2. Shared Memory 空间
    __shared__ float k_smem[BC][D];
    __shared__ float v_smem[BC][D];
    __shared__ float q_smem[BR][D];

    // 3. 协同加载当前 K_j 和 V_j 分块到 Shared Memory
    for (int row = tid; row < BC; row += blockDim.x) { //似乎多余
        const int global_k_row = k_block_idx * BC + row;
        if (global_k_row < N) {
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                k_smem[row][d] = K[global_k_row * D + d];
                v_smem[row][d] = V[global_k_row * D + d];
            }
        } else {
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                k_smem[row][d] = 0.0f;
                v_smem[row][d] = 0.0f;
            }
        }
    }
    __syncthreads();

    // 4. 外层循环：遍历 Q 的所有 Row Blocks (大小为 BR x D)
    const int num_q_blocks = (N + BR - 1) / BR;

    for (int q_block_idx = 0; q_block_idx < num_q_blocks; ++q_block_idx) {
        // 4.1 协同加载当前 Q_i 分块到 Shared Memory
        // 注意：由于 BC < BR (2 < 3)，跨步循环 (stride = blockDim.x = 2) 将触发跨步加载
        for (int row = tid; row < BR; row += blockDim.x) {
            const int global_q_row = q_block_idx * BR + row;
            if (global_q_row < N) {
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    q_smem[row][d] = Q[global_q_row * D + d];
                }
            } else {
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    q_smem[row][d] = 0.0f;
                }
            }
        }
        __syncthreads();

        // 4.2 计算贡献：每个线程 (tid) 负责当前 K/V 块中的第 tid 行
        if (tid < BC) { //似乎多余
            const int k_row = tid;
            const int global_k_row = k_block_idx * BC + k_row;

            if (global_k_row < N) {
                // 遍历当前 Q_i 分块中的每一行 i (0 ~ BR-1)
                for (int i = 0; i < BR; ++i) {
                    const int global_q_row = q_block_idx * BR + i;
                    if (global_q_row < N) {
                        // 计算点积 S_ij = Q_i[i] . K_j[k_row]
                        float S_ij = 0.0f;
                        #pragma unroll
                        for (int d = 0; d < D; ++d) {
                            S_ij += q_smem[i][d] * k_smem[k_row][d];
                        }

                        // FA-1 核心特征与瓶颈：
                        // 不同 Block 会并发访问并写回相同的全局内存位置 global_q_row，因此必须使用 atomicAdd
                        #pragma unroll
                        for (int d = 0; d < D; ++d) {
                            atomicAdd(&O[global_q_row * D + d], S_ij * v_smem[k_row][d]);
                        }
                    }
                }
            }
        }
        __syncthreads(); // 确保 q_smem 使用完毕，才能进入下一轮加载
    }
}

// C++ 包装 API
torch::Tensor flash_attn_forward_v1(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Inputs must be contiguous");

    const int N = Q.size(0);
    const int d = Q.size(1);
    TORCH_CHECK(d == D, "Head dimension must match defined D=2");

    // FA-1 依赖 atomicAdd 累加结果，必须零初始化全局张量 O
    auto O = torch::zeros_like(Q);

    const int grid_size = (N + BC - 1) / BC; // Grid 块数量由 BC 划分（6/2 = 3 个 Block）
    const int block_size = BC;              // 每个 Block 内线程数为 BC = 2

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    flash_attn_no_softmax_kernel_v1<<<grid_size, block_size, 0, stream>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        N
    );

    return O;
}

// 测试函数：构建 N=6, D=2, BR=3, BC=2 测试样例并验证 FA-1 正确性
void run_test() {

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    // 保持与 v2 测试相同的输入数据
    torch::Tensor Q = torch::tensor({
        {1.0f, 0.0f},
        {0.0f, 2.0f},
        {1.0f, 1.0f},
        {2.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 2.0f}
    }, options);

    torch::Tensor K = torch::tensor({
        {1.0f, 1.0f},
        {2.0f, 0.0f},
        {0.0f, 1.0f},
        {1.0f, 2.0f},
        {2.0f, 1.0f},
        {0.0f, 2.0f}
    }, options);

    torch::Tensor V = torch::tensor({
        {1.0f, 0.0f},
        {0.0f, 1.0f},
        {2.0f, 1.0f},
        {1.0f, 1.0f},
        {0.0f, 2.0f},
        {2.0f, 2.0f}
    }, options);

    // 1. PyTorch 标准矩阵乘法参考基准计算: O_ref = (Q @ K.T) @ V
    torch::Tensor O_ref = torch::matmul(torch::matmul(Q, K.t()), V);

    // 2. 自定义 FlashAttention-v1 Kernel 计算
    torch::Tensor O_kernel = flash_attn_forward_v1(Q, K, V);

    // 同步 CUDA 流
    cudaDeviceSynchronize();

    // 3. 输出打印对比
    std::cout << "=== Reference Result (PyTorch MatMul) ===\n" << O_ref << "\n\n";
    std::cout << "=== CUDA Kernel Result (FA-v1) ===\n" << O_kernel << "\n\n";

    // 4. 数值精度断言检查
    if (torch::allclose(O_ref, O_kernel, /*rtol=*/1e-4, /*atol=*/1e-4)) {
        std::cout << "[SUCCESS] FlashAttention-v1 计算结果与标准矩阵乘法一致！" << std::endl;
    } else {
        std::cout << "[FAILED] FA-v1 计算结果存在偏差！" << std::endl;
    }
}

int main() {
    if (!torch::cuda::is_available()) {
        std::cerr << "CUDA 不可用，请检查环境！" << std::endl;
        return -1;
    }
    run_test();
    return 0;
}