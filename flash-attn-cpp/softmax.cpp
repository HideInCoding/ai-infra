#include <iostream>
#include <vector>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <limits>

// ==========================================
// 1. 不安全的 Softmax（Naive Softmax）
// ==========================================
std::vector<float> unsafe_softmax(const std::vector<float>& x) {
    std::vector<float> result(x.size());
    float sum_exp = 0.0f;

    // 计算 e^(x_i) 并求和
    for (size_t i = 0; i < x.size(); ++i) {
        result[i] = std::exp(x[i]);  // 如果 x[i] >= 89，直接产生 Inf！
        sum_exp += result[i];
    }

    // 归一化
    for (size_t i = 0; i < x.size(); ++i) {
        result[i] /= sum_exp;  // Inf / Inf -> NaN
    }

    return result;
}

// ==========================================
// 2. 安全的 Softmax（Safe Numerically Stable Softmax）
// ==========================================
std::vector<float> safe_softmax(const std::vector<float>& x) {
    if (x.empty()) return {};

    std::vector<float> result(x.size());

    // 第一步：找到输入向量中的最大值 x_max
    float max_val = *std::max_element(x.begin(), x.end());

    // 第二步：计算 e^(x_i - x_max) 并求和
    float sum_exp = 0.0f;
    for (size_t i = 0; i < x.size(); ++i) {
        result[i] = std::exp(x[i] - max_val); // 指数上限被限制为 e^0 = 1.0，绝不溢出
        sum_exp += result[i];
    }

    // 第三步：归一化
    for (size_t i = 0; i < x.size(); ++i) {
        result[i] /= sum_exp;
    }

    return result;
}

// ==========================================
// 测试验证
// ==========================================
int main() {
    // 情况 A: 正常较小的数值输入
    std::vector<float> normal_input = {1.0f, 2.0f, 3.0f};
    std::cout << "--- 正常数值输入 {1, 2, 3} ---" << std::endl;
    std::cout << "Unsafe Softmax[0]: " << unsafe_softmax(normal_input)[0] << std::endl;
    std::cout << "Safe Softmax[0]:   " << safe_softmax(normal_input)[0] << std::endl;

    std::cout << "\n----------------------------------------\n" << std::endl;

    // 情况 B: 较大数值输入（如大模型未归一化的 Logits）
    std::vector<float> large_input = {100.0f, 101.0f, 102.0f};
    std::cout << "--- 大数值输入 {100, 101, 102} ---" << std::endl;
    
    std::vector<float> unsafe_res = unsafe_softmax(large_input);
    std::cout << "Unsafe Softmax: [ ";
    for (float v : unsafe_res) std::cout << v << " ";
    std::cout << "]" << std::endl;  // 输出 [ nan nan nan ]

    std::vector<float> safe_res = safe_softmax(large_input);
    std::cout << "Safe Softmax:   [ ";
    for (float v : safe_res) std::cout << v << " ";
    std::cout << "]" << std::endl;    // 输出正确的概率分布 [ 0.0900306 0.244728 0.665241 ]

    return 0;
}