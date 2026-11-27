#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

// 假设配置超参数
#define BR 32    // Q 的分块大小 (Row Block)
#define BC 16    // K, V 的分块大小 (Col Block)
#define D 64     // Head Dimension (hidden_dim)

/**
 * 简易版 FlashAttention Kernel (无 Softmax)
 * 计算 O = (Q * K^T) * V
 *
 * Q: [N, D]
 * K: [N, D]
 * V: [N, D]
 * O: [N, D]
 */
__global__ void flash_attn_no_softmax_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const int N
) {
    // 当前 Block 处理 Q 的第 i 个分块 [BR, D]
    const int q_block_idx = blockIdx.x;
    const int tid = threadIdx.x; // 假设 blockDim.x = BR

    // 1. 在 Shared Memory 中分配 q_smem, k_smem, v_smem
    __shared__ float q_smem[BR][D];
    __shared__ float k_smem[BC][D];
    __shared__ float v_smem[BC][D];

    // 2. 寄存器累加器 r: 用于保存当前 Q 分块的局部输出结果 (对应图中的 r)
    float r[D] = {0.0f};

    // 3. 将当前 Q 块加载到 Shared Memory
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

    // 4. 外层/内层 Tiling: 遍历 K 和 V 的所有 Col Blocks (每个大小为 BC)
    const int num_k_blocks = (N + BC - 1) / BC;

    for (int k_block_idx = 0; k_block_idx < num_k_blocks; ++k_block_idx) {
        // 4.1 协同将 K_j 和 V_j 加载到 Shared Memory
        const int global_k_row = k_block_idx * BC + tid;
        if (global_k_row < N) {
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                k_smem[tid][d] = K[global_k_row * D + d];
                v_smem[tid][d] = V[global_k_row * D + d];
            }
        } else {
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                k_smem[tid][d] = 0.0f;
                v_smem[tid][d] = 0.0f;
            }
        }
        __syncthreads();

        // 4.2 计算局部 Q_i * K_j^T 并直接将 (S_ij * V_j) 累加到寄存器 r 中
        // 每个线程负责 Q_i 中的第 tid 行
        for (int j = 0; j < BC; ++j) {
            // 计算 S_ij = Q_i[tid] . K_j[j]
            float S_ij = 0.0f;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                S_ij += q_smem[tid][d] * k_smem[j][d];
            }

            // 累加到寄存器 r: r += S_ij * V_j[j]
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                r[d] += S_ij * v_smem[j][d];
            }
        }
        __syncthreads(); // 为下一轮加载 K, V 做同步
    }

    // 5. 将寄存器 r 中累加完成的最终结果写回全局内存 O
    if (global_q_row < N) {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            O[global_q_row * D + d] = r[d];
        }
    }
}

// C++ 包装函数 (供 LibTorch 调用)
torch::Tensor flash_attn_no_softmax_forward(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Inputs must be contiguous");

    const int N = Q.size(0); // Sequence Length
    const int d = Q.size(1); // Head Dimension
    TORCH_CHECK(d == D, "Head dimension must match template dimension D=64");

    auto O = torch::empty_like(Q);

    const int grid_size = (N + BR - 1) / BR;
    const int block_size = BR; // 每个 Block 用 BR 个线程处理 BR 行 Q

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    flash_attn_no_softmax_kernel<<<grid_size, block_size, 0, stream>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        N
    );

    return O;
}