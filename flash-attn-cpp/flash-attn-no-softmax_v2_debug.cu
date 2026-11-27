#include <torch/torch.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <iostream>

// 测试设定的超参数
#define BR 3    // Q 的分块大小 (Row Block)
#define BC 2    // K, V 的分块大小 (Col Block)
#define D 2     // Head Dimension (hidden_dim)

/**
 * 适配 N=6, BR=3, BC=2, D=2 的 FlashAttention-2 风格简易 Kernel (无 Softmax)
 */
__global__ void flash_attn_no_softmax_kernel_v2(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    const int N
) {
    const int q_block_idx = blockIdx.x;
    const int tid = threadIdx.x; // blockDim.x = BR = 3

    // 1. Shared Memory 空间
    __shared__ float q_smem[BR][D];
    __shared__ float k_smem[BC][D];
    __shared__ float v_smem[BC][D];

    // 2. 线程私有寄存器数组（尺寸 D=2），零开销无锁累加
    float o[D] = {0.0f};

    // 3. 一次性将当前 Q_i 分块加载至 Shared Memory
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

    // 4. 遍历所有 KV 分块 (一共 num_k_blocks 个)
    const int num_k_blocks = (N + BC - 1) / BC;

    for (int k_block_idx = 0; k_block_idx < num_k_blocks; ++k_block_idx) {
        // 4.1 协同加载 K_j 与 V_j 分块 (跨步循环支持 BR != BC)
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

        // 4.2 计算局部点积与向量累加
        for (int j = 0; j < BC; ++j) {
            float S_ij = 0.0f;
            #pragma unroll
            for (int d = 0; d < D; ++d) {
                S_ij += q_smem[tid][d] * k_smem[j][d];
            }

            #pragma unroll
            for (int d = 0; d < D; ++d) {
                o[d] += S_ij * v_smem[j][d];
            }
        }
        __syncthreads();
    }

    // 5. 寄存器结果直写 Global Memory
    if (global_q_row < N) {
        #pragma unroll
        for (int d = 0; d < D; ++d) {
            O[global_q_row * D + d] = o[d];
        }
    }
}

// C++ 包装 API
torch::Tensor flash_attn_forward_v2(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    TORCH_CHECK(Q.is_cuda() && K.is_cuda() && V.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(Q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "Inputs must be contiguous");

    const int N = Q.size(0);
    const int d = Q.size(1);
    TORCH_CHECK(d == D, "Head dimension must match defined D=2");

    auto O = torch::empty_like(Q);

    const int grid_size = (N + BR - 1) / BR;
    const int block_size = BR;

    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();

    flash_attn_no_softmax_kernel_v2<<<grid_size, block_size, 0, stream>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        O.data_ptr<float>(),
        N
    );

    return O;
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

    // 1. PyTorch 标准矩阵乘法参考基准计算: O_ref = (Q @ K.T) @ V
    torch::Tensor O_ref = torch::matmul(torch::matmul(Q, K.t()), V);

    // 2. 自定义 CUDA Kernel 计算
    torch::Tensor O_kernel = flash_attn_forward_v2(Q, K, V);

    // 强制同步流以方便控制台打印
    cudaDeviceSynchronize();

    // 3. 输出打印对比
    std::cout << "--- Q Tensor ---\n" << Q << "\n\n";
    std::cout << "--- K Tensor ---\n" << K << "\n\n";
    std::cout << "--- V Tensor ---\n" << V << "\n\n";
    std::cout << "=== Reference Result (PyTorch MatMul) ===\n" << O_ref << "\n\n";
    std::cout << "=== CUDA Kernel Result (FA-v2) ===\n" << O_kernel << "\n\n";

    // 4. 数值精度断言检查
    if (torch::allclose(O_ref, O_kernel, /*rtol=*/1e-4, /*atol=*/1e-4)) {
        std::cout << "[SUCCESS] CUDA Kernel 计算结果与标准矩阵乘法完全一致！" << std::endl;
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