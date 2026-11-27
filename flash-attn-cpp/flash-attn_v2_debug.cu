#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <iostream>
#include <cmath>
#include <cfloat>
#include <tuple>

// 测试设定的超参数
#define BR 3    // Q 的分块大小 (Row Block)
#define BC 2    // K, V 的分块大小 (Col Block)
#define D 2     // Head Dimension (hidden_dim)


__global__ void flash_attn_v2(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    float* __restrict__ L, // FA-2 论文中输出的 logsumexp 向量 L
    const int N,
    const float softmax_scale
) {
    // 算法 Line 3: 外层 Parallel / Grid 维度或 Block 维度分配 Q_i
    const int i = blockIdx.x; // i-th block of Q
    const int tid = threadIdx.x; // blockDim.x = BR

    // Shared Memory 用于暂存 Q_i, K_j, V_j
    // __shared__ float q_smem[BR][D];
    float q_i[D];
    __shared__ float k_smem[BC][D];
    __shared__ float v_smem[BC][D];

    const int global_q_row = i * BR + tid;

    // Line 4: Load Q_i from HBM to on-chip SRAM
    if (global_q_row < N) {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            //q_smem[tid][d] = Q[global_q_row * D + d];
            q_i[d] = Q[global_q_row * D + d];
        }
    } else {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            //q_smem[tid][d] = 0.0f;
            q_i[d] = 0.0f;
        }
    }
    //__syncthreads();

    // Line 5: On chip, initialize O_i^{(0)} = 0, l_i^{(0)} = 0, m_i^{(0)} = -inf
    float O_i[D] = {0.0f}; // 对应 O_i^{(j)}
    float l_i = 0.0f;      // 对应 \ell_i^{(j)}
    float m_i = -FLT_MAX;  // 对应 m_i^{(j)}

    const int Tc = (N + BC - 1) / BC; // T_c = ceil(N / B_c)

    // Line 6: for 1 <= j <= T_c do
    for (int j = 0; j < Tc; ++j) {

        // Line 7: Load K_j, V_j from HBM to on-chip SRAM
        for (int row = tid; row < BC; row += blockDim.x) {
            const int global_k_row = j * BC + row;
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

        if (global_q_row < N) {
            // Line 8: On chip, compute S_i^{(j)} = Q_i * K_j^T
            float S_i_j[BC];
            float rowmax_S = -FLT_MAX;

            #pragma unroll
            for (int col = 0; col < BC; ++col) {
                const int global_k_row = j * BC + col;
                if (global_k_row < N) {
                    float score = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < D; ++d) {
                        //score += q_smem[tid][d] * k_smem[col][d];
                        score += q_i[d] * k_smem[col][d];
 
                    }
                    score *= softmax_scale;
                    S_i_j[col] = score;
                    rowmax_S = fmaxf(rowmax_S, score);
                } else {
                    S_i_j[col] = -FLT_MAX;
                }
            }

            // Line 9: On chip, compute m_i^{(j)} = max(m_i^{(j-1)}, rowmax(S_i^{(j)}))
            float m_i_prev = m_i;
            float m_i_j = fmaxf(m_i_prev, rowmax_S);

            // Line 9: P_tilde_i^{(j)} = exp(S_i^{(j)} - m_i^{(j)})
            float P_tilde_j[BC];
            float rowsum_P_tilde = 0.0f;

            #pragma unroll
            for (int col = 0; col < BC; ++col) {
                const int global_k_row = j * BC + col;
                if (global_k_row < N) {
                    P_tilde_j[col] = expf(S_i_j[col] - m_i_j);
                    rowsum_P_tilde += P_tilde_j[col];
                } else {
                    P_tilde_j[col] = 0.0f;
                }
            }

            // Line 9: \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} * \ell_i^{(j-1)} + rowsum(\tilde{P}_i^{(j)})
            float alpha = expf(m_i_prev - m_i_j);
            float l_i_j = alpha * l_i + rowsum_P_tilde;

            // Line 10: On chip, compute O_i^{(j)} = diag(e^{m_i^{(j-1)} - m_i^{(j)}}) * O_i^{(j-1)} + P_tilde_i^{(j)} * V_j
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                float p_v = 0.0f;
                #pragma unroll
                for (int col = 0; col < BC; ++col) {
                    p_v += P_tilde_j[col] * v_smem[col][d];
                }
                // Rescale 旧的 O_i 并加上当前分块贡献
                O_i[d] = alpha * O_i[d] + p_v;
            }

            // 更新迭代变量为第 j 步的结果
            m_i = m_i_j;
            l_i = l_i_j;
        }
        __syncthreads(); // 确保 SRAM 准备好接收下一个分块
    } // Line 11: end for

    if (global_q_row < N) {
        // Line 12: On chip, compute O_i = diag(\ell_i^{(T_c)})^{-1} * O_i^{(T_c)}
        float inv_l_i = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            O_i[d] *= inv_l_i;
        }

        // Line 13: On chip, compute L_i = m_i^{(T_c)} + log(\ell_i^{(T_c)})
        float L_i = m_i + logf(l_i);

        // Line 14: Write O_i to HBM as the i-th block of O
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            O[global_q_row * D + d] = O_i[d];
        }

        // Line 15: Write L_i to HBM as the i-th block of L
        if (L != nullptr) {
            L[global_q_row] = L_i;
        }
    }
}

// C++ 包装 API（支持同时返回 O 和 L）
std::tuple<torch::Tensor, torch::Tensor> flash_attn_forward_v2(
    torch::Tensor Q, 
    torch::Tensor K, 
    torch::Tensor V
) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Inputs must be contiguous");

    const int N = Q.size(0);
    const int d = Q.size(1);
    TORCH_CHECK(d == D, "Head dimension must match defined D=2");

    auto O = torch::empty_like(Q);
    auto L = torch::empty({N}, Q.options());

    const int grid_size = (N + BR - 1) / BR;
    const int block_size = BR;

    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(D));

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    flash_attn_v2<<<grid_size, block_size, 0, stream>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        L.data_ptr<float>(),
        N,
        softmax_scale
    );

    return std::make_tuple(O, L);
}

// 测试函数：构建 N=6, D=2 测试样例并验证正确性
void run_test() {

    // 构造特例推演数据
    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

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

    // 1. PyTorch 标准 Softmax Attention 参考基准计算
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    torch::Tensor S_ref = torch::matmul(Q, K.t()) * scale;
    torch::Tensor P_ref = torch::softmax(S_ref, /*dim=*/-1);
    torch::Tensor O_ref = torch::matmul(P_ref, V);
    // 计算 L_ref = logsumexp(S_ref)
    torch::Tensor L_ref = torch::logsumexp(S_ref, /*dim=*/-1);

    // 2. 自定义 FlashAttention-2 CUDA Kernel 计算 (解包获取 O_kernel 和 L_kernel)
    auto [O_kernel, L_kernel] = flash_attn_forward_v2(Q, K, V);

    // 强制同步流以方便控制台打印
    cudaDeviceSynchronize();

    // 3. 输出打印对比
    std::cout << "=== Reference Result O (PyTorch Softmax Attention) ===\n" << O_ref << "\n\n";
    std::cout << "=== CUDA Kernel Result O (FA-v2) ===\n" << O_kernel << "\n\n";

    std::cout << "=== Reference Result L (LogSumExp) ===\n" << L_ref << "\n\n";
    std::cout << "=== CUDA Kernel Result L (FA-v2) ===\n" << L_kernel << "\n\n";

    // 4. 数值精度断言检查
    bool o_match = torch::allclose(O_ref, O_kernel, /*rtol=*/1e-4, /*atol=*/1e-4);
    bool l_match = torch::allclose(L_ref, L_kernel, /*rtol=*/1e-4, /*atol=*/1e-4);

    if (o_match && l_match) {
        std::cout << "[SUCCESS] CUDA Kernel 输出 O 与 L 的计算结果均与 PyTorch 参考基准完全一致！" << std::endl;
    } else {
        std::cout << "[FAILED] 计算结果存在偏差！" << std::endl;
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