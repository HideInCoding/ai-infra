#include <torch/torch.h>
#include <iostream>
#include <cmath>

// 声明 CUDA 前向函数接口
torch::Tensor flash_attn_forward_v1(torch::Tensor Q, torch::Tensor K, torch::Tensor V);
torch::Tensor flash_attn_forward_v2(torch::Tensor Q, torch::Tensor K, torch::Tensor V);

// CPU 基准版本：直接通过 PyTorch 矩阵乘法计算 (Q * K^T) * V
torch::Tensor cpu_flash_attn_no_softmax(const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V) {
    // Q: [N, D], K: [N, D] -> S: [N, N]
    auto S = torch::matmul(Q, K.transpose(0, 1));
    // S: [N, N], V: [N, D] -> O: [N, D]
    auto O = torch::matmul(S, V);
    return O;
}

int main() {
    // 1. 检查 CUDA 环境
    if (!torch::cuda::is_available()) {
        std::cerr << "Error: CUDA is not available!" << std::endl;
        return -1;
    }
    torch::Device device(torch::kCUDA, 0);

    // 2. 构造测试数据维度 (维度 D 需匹配 Kernel 中硬编码的 64)
    const int64_t N = 256; // 序列长度
    const int64_t D = 64;  // Head Dimension

    std::cout << "Testing FlashAttention (No Softmax) with N=" << N << ", D=" << D << "...\n";

    // 随机生成测试张量
    auto options = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor Q_cpu = torch::randn({N, D}, options);
    torch::Tensor K_cpu = torch::randn({N, D}, options);
    torch::Tensor V_cpu = torch::randn({N, D}, options);

    // 将张量复制到 GPU
    torch::Tensor Q_gpu = Q_cpu.to(device).contiguous();
    torch::Tensor K_gpu = K_cpu.to(device).contiguous();
    torch::Tensor V_gpu = V_cpu.to(device).contiguous();

    // 3. 执行 CPU 基准计算
    torch::Tensor out_cpu = cpu_flash_attn_no_softmax(Q_cpu, K_cpu, V_cpu);


    
    // 4. 执行 GPU Tiling Kernel 计算
    torch::Tensor out_gpu_v1 = flash_attn_forward_v1(Q_gpu, K_gpu, V_gpu);
    torch::cuda::synchronize(); // 确保 GPU 计算完成

    torch::Tensor out_gpu_v2 = flash_attn_forward_v2(Q_gpu, K_gpu, V_gpu);
    torch::cuda::synchronize(); // 确保 GPU 计算完成

    // 5. 结果校验（将 GPU 结果转回 CPU 进行对比）
    torch::Tensor out_gpu_to_cpu_v1 = out_gpu_v1.to(torch::kCPU);
    torch::Tensor out_gpu_to_cpu_v2 = out_gpu_v2.to(torch::kCPU);

    // 计算最大绝对误差 (Max Absolute Difference) 与 相对误差
    float max_diff_v1 = (out_gpu_to_cpu_v1 - out_cpu).abs().max().item<float>();
    float mean_diff_v1 = (out_gpu_to_cpu_v1 - out_cpu).abs().mean().item<float>();

    float max_diff_v2 = (out_gpu_to_cpu_v2 - out_cpu).abs().max().item<float>();
    float mean_diff_v2 = (out_gpu_to_cpu_v2 - out_cpu).abs().mean().item<float>();

    std::cout << "--------------------------------------\n";
    std::cout << "V1 Max Absolute Difference : " << max_diff_v1 << "\n";
    std::cout << "V1 Mean Absolute Difference: " << mean_diff_v1 << "\n";
    std::cout << "--------------------------------------\n";

    std::cout << "--------------------------------------\n";
    std::cout << "V2 Max Absolute Difference : " << max_diff_v2 << "\n";
    std::cout << "V2 Mean Absolute Difference: " << mean_diff_v2 << "\n";
    std::cout << "--------------------------------------\n";

    // 浮点数累加顺序不同存在微小误差，阈值设为 1e-3
    if (max_diff_v1 < 1e-3) {
        std::cout << "✅ V1 Verification PASSED!\n";
    } else {
        std::cout << "❌ V1 Verification FAILED!\n";
    }

    if (max_diff_v2 < 1e-3) {
        std::cout << "✅ V2 Verification PASSED!\n";
    } else {
        std::cout << "❌ V2 Verification FAILED!\n";
    }

    return 0;
}