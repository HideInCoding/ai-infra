#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <iostream>

#define BR 3    // Q 的分块大小 (Row Block)
#define BC 2    // K, V 的分块大小 (Col Block)
#define D 2     // Head Dimension (hidden_dim)


/**
 * 严格按照 FA-1 Algorithm 1 循环顺序实现的 Kernel (无 Softmax 简化版)
 * 循环结构：外层 j 遍历 K/V 分块，内层 i 遍历 Q 分块
 */
__global__ void flash_attn_no_softmax_kernel_v0(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const int N
) {
    const int tid = threadIdx.x; // blockDim.x = BR = 3

    __shared__ float k_smem[BC][D];
    __shared__ float v_smem[BC][D];
    __shared__ float q_smem[BR][D];

    const int num_q_blocks = (N + BR - 1) / BR;
    const int num_k_blocks = (N + BC - 1) / BC;

    // 1. 【FA-1 核心特征】外层循环：遍历 K_j 和 V_j 分块
    for (int k_block_idx = 0; k_block_idx < num_k_blocks; ++k_block_idx) {

        // 1.1 加载 K_j, V_j 到 SRAM 并使其驻留
        for (int row = tid; row < BC; row += blockDim.x) {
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
        __syncthreads(); // 确保 K_j, V_j 加载完成

        // 2. 【FA-1 核心特征】内层循环：遍历所有 Q_i 分块
        for (int q_block_idx = 0; q_block_idx < num_q_blocks; ++q_block_idx) {

            // 2.1 搬入当前 Q_i 到 SRAM
            const int global_q_row = q_block_idx * BR + tid;
            if (global_q_row < N) {
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    q_smem[tid][d] = Q[global_q_row * D + d];
                }
            } else {
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    q_smem[tid][d] = 0.0f;
                }
            }
            __syncthreads();

            // 2.2 读取 HBM 中上一次外层循环写下的中间结果 O_old
            float o_accum[D] = {0.0f};
            if (global_q_row < N) {
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    o_accum[d] = O[global_q_row * D + d];
                }
            }

            // 2.3 计算当前分块贡献 S_ij * V_j，累加到 o_accum
            if (global_q_row < N) {
                for (int j = 0; j < BC; ++j) {
                    const int global_k_row = k_block_idx * BC + j;
                    if (global_k_row < N) {
                        float S_ij = 0.0f;
                        #pragma unroll
                        for (int d = 0; d < D; ++d) {
                            S_ij += q_smem[tid][d] * k_smem[j][d];
                        }

                        #pragma unroll
                        for (int d = 0; d < D; ++d) {
                            o_accum[d] += S_ij * v_smem[j][d];
                        }
                    }
                }

                // 2.4 写回（覆写）HBM 中的 O（串行更新，无需 atomicAdd）
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    O[global_q_row * D + d] = o_accum[d];
                }
            }
            __syncthreads(); // 确保 q_smem 可被下一个 Q_i 安全覆盖
        }
    }
}

// C++ 包装函数
torch::Tensor flash_attn_forward_v0(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Inputs must be contiguous");

    const int N = Q.size(0);
    const int d = Q.size(1);
    TORCH_CHECK(d == D, "Head dimension must match template dimension D=2");
 
    auto O = torch::zeros_like(Q);

    // 核心改造：启动单 Block (grid_size = 1)，串行完成全局归约
    const int grid_size = 1;
    const int block_size = BR; // 线程数与 BR 对齐

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    flash_attn_no_softmax_kernel_v0<<<grid_size, block_size, 0, stream>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        N
    );

    return O;
}

// 测试函数
void run_test() {

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    torch::Tensor Q = torch::tensor({
        {1.0f, 0.0f}, {0.0f, 2.0f}, {1.0f, 1.0f},
        {2.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 2.0f}
    }, options);

    torch::Tensor K = torch::tensor({
        {1.0f, 1.0f}, {2.0f, 0.0f}, {0.0f, 1.0f},
        {1.0f, 2.0f}, {2.0f, 1.0f}, {0.0f, 2.0f}
    }, options);

    torch::Tensor V = torch::tensor({
        {1.0f, 0.0f}, {0.0f, 1.0f}, {2.0f, 1.0f},
        {1.0f, 1.0f}, {0.0f, 2.0f}, {2.0f, 2.0f}
    }, options);

    // 1. 参考基准
    torch::Tensor O_ref = torch::matmul(torch::matmul(Q, K.t()), V);

    // 2. 无 atomicAdd 的 FA-v1 Kernel
    torch::Tensor O_kernel = flash_attn_forward_v0(Q, K, V);

    cudaDeviceSynchronize();

    std::cout << "=== Reference Result (PyTorch MatMul) ===\n" << O_ref << "\n\n";
    std::cout << "=== CUDA Kernel Result (FA-v0 No Atomic) ===\n" << O_kernel << "\n\n";

    if (torch::allclose(O_ref, O_kernel, 1e-4, 1e-4)) {
        std::cout << "[SUCCESS] 验证成功！无 atomicAdd 的 FA-v0 结果与 Torch 完全一致！" << std::endl;
    } else {
        std::cout << "[FAILED] 计算结果存在偏差！" << std::endl;
    }
}

int main() {
    if (!torch::cuda::is_available()) return -1;
    run_test();
    return 0;
}