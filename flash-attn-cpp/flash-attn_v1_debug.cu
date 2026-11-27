#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <cfloat>

#define BR 3    // Q 的分块大小 (Row Block)
#define BC 2    // K, V 的分块大小 (Col Block)
#define D 2     // Head Dimension (hidden_dim)


__global__ void flash_attn_v1(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ L,      // HBM 中维护的 l_i 向量 (大小 N)
    float* __restrict__ M,      // HBM 中维护的 m_i 向量 (大小 N)
    const int N,
    const float softmax_scale
) {
    const int tid = threadIdx.x; // blockDim.x = BR = 3

    __shared__ float k_smem[BC][D];
    __shared__ float v_smem[BC][D];
    __shared__ float q_smem[BR][D];

    const int num_q_blocks = (N + BR - 1) / BR;
    const int num_k_blocks = (N + BC - 1) / BC;

    // Line 5: 外层循环遍历 K_j, V_j 分块
    for (int k_block_idx = 0; k_block_idx < num_k_blocks; ++k_block_idx) {

        // Line 6: 加载 K_j, V_j 到 SRAM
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
        __syncthreads();

        // Line 7: 内层循环遍历 Q_i 分块
        for (int q_block_idx = 0; q_block_idx < num_q_blocks; ++q_block_idx) {

            // Line 8: 加载 Q_i 到 SRAM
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

            if (global_q_row < N) {
                // Line 8: 从 HBM 读取历史状态 O_i, l_i, m_i
                float m_i = M[global_q_row];
                float l_i = L[global_q_row];
                float o_i[D];
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    o_i[d] = O[global_q_row * D + d];
                }

                // Line 9: 计算 S_ij = Q_i * K_j^T * scale
                float S_ij[BC];
                #pragma unroll
                for (int j = 0; j < BC; ++j) {
                    const int global_k_row = k_block_idx * BC + j;
                    if (global_k_row < N) {
                        float score = 0.0f;
                        #pragma unroll
                        for (int d = 0; d < D; ++d) {
                            score += q_smem[tid][d] * k_smem[j][d];
                        }
                        S_ij[j] = score * softmax_scale;
                    } else {
                        S_ij[j] = -FLT_MAX;
                    }
                }

                // Line 10: 计算 \tilde{m}_{ij} = rowmax(S_ij)
                float m_tilde_ij = -FLT_MAX;
                #pragma unroll
                for (int j = 0; j < BC; ++j) {
                    m_tilde_ij = fmaxf(m_tilde_ij, S_ij[j]);
                }

                // Line 10: 计算 \tilde{P}_{ij} = exp(S_ij - \tilde{m}_{ij}) 及 \tilde{\ell}_{ij} = rowsum(\tilde{P}_{ij})
                float P_tilde_ij[BC];
                float l_tilde_ij = 0.0f;
                #pragma unroll
                for (int j = 0; j < BC; ++j) {
                    const int global_k_row = k_block_idx * BC + j;
                    if (global_k_row < N) {
                        P_tilde_ij[j] = expf(S_ij[j] - m_tilde_ij);
                        l_tilde_ij += P_tilde_ij[j];
                    } else {
                        P_tilde_ij[j] = 0.0f;
                    }
                }

                // Line 11: 计算 m_i^{new} 与 \ell_i^{new}
                float m_new = fmaxf(m_i, m_tilde_ij);
                
                // \ell_i^{new} = e^{m_i - m_new} * \ell_i + e^{\tilde{m}_{ij} - m_new} * \tilde{\ell}_{ij}
                float alpha = expf(m_i - m_new);
                float beta = expf(m_tilde_ij - m_new);
                float l_new = alpha * l_i + beta * l_tilde_ij;

                // Line 12: 计算归一化后的 O_i^{new}
                // O_i^{new} = ( \ell_i * e^{m_i - m_new} * O_i + e^{\tilde{m}_{ij} - m_new} * \tilde{P}_{ij} * V_j ) / \ell_i^{new}
                float inv_l_new = (l_new > 0.0f) ? (1.0f / l_new) : 0.0f;

                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    float p_v = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < BC; ++j) {
                        const int global_k_row = k_block_idx * BC + j;
                        if (global_k_row < N) {
                            p_v += P_tilde_ij[j] * v_smem[j][d];
                        }
                    }
                    
                    // 核心点：当前迭代直接进行归一化（乘以 inv_l_new）
                    float num = (l_i * alpha) * o_i[d] + beta * p_v;
                    o_i[d] = num * inv_l_new;
                }

                // Line 13: 将更新后的 O_i, \ell_i, m_i 写回 HBM
                M[global_q_row] = m_new;
                L[global_q_row] = l_new;
                #pragma unroll
                for (int d = 0; d < D; ++d) {
                    O[global_q_row * D + d] = o_i[d];
                }
            }
            __syncthreads(); // 确保 q_smem 可被下一个 Q_i 安全覆盖
        }
    }
    // 彻底摒弃了外部最后的 Post-normalization 循环，完全符合 Algorithm 1 定义
}

// C++ 包装函数
torch::Tensor flash_attn_forward_v1(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Inputs must be contiguous");

    const int N = Q.size(0);
    const int d = Q.size(1);
    TORCH_CHECK(d == D, "Head dimension must match template dimension D=2");
 
    auto O = torch::zeros_like(Q);
    // 在 HBM 中初始化 m_i = -inf, l_i = 0
    auto M = torch::full({N}, -FLT_MAX, Q.options());
    auto L = torch::zeros({N}, Q.options());

    const int grid_size = 1;   // FA-1 Alg1 架构下必须单 Block 顺序迭代，保证 HBM O_i 的写安全
    const int block_size = BR; // 线程数与 BR 对齐

    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    flash_attn_v1<<<grid_size, block_size, 0, stream>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        L.data_ptr<float>(),
        M.data_ptr<float>(),
        N,
        softmax_scale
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

    // 1. 参考基准 (Standard PyTorch Scaled Dot-Product Attention)
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    torch::Tensor S_ref = torch::matmul(Q, K.t()) * scale;
    torch::Tensor P_ref = torch::softmax(S_ref, /*dim=*/-1);
    torch::Tensor O_ref = torch::matmul(P_ref, V);

    // 2. FA-v1 Algorithm 1 逻辑 Kernel
    torch::Tensor O_kernel = flash_attn_forward_v1(Q, K, V);

    cudaDeviceSynchronize();

    std::cout << "=== Reference Result (PyTorch Softmax Attention) ===\n" << O_ref << "\n\n";
    std::cout << "=== CUDA Kernel Result (FA-v1 Algo1) ===\n" << O_kernel << "\n\n";

    if (torch::allclose(O_ref, O_kernel, 1e-4, 1e-4)) {
        std::cout << "[SUCCESS] 验证成功！FlashAttention-v1 Alg1 结果与 Torch 完全一致！" << std::endl;
    } else {
        std::cout << "[FAILED] 计算结果存在偏差！" << std::endl;
    }
}

int main() {
    if (!torch::cuda::is_available()) return -1;
    run_test();
    return 0;
}