#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iomanip>


std::vector<float> online_softmax_normed_output(
    const std::vector<float>& logits,
    const std::vector<std::vector<float>>& values) 
{
    size_t n = logits.size();
    if (n == 0 || values.empty()) return {};
    size_t vec_dim = values[0].size();

    float m = -std::numeric_limits<float>::infinity(); // 局部 Max
    float l = 0.0f;                                     // 局部 Sum Exp
    
    // O 始终保持为“已归一化”的向量，初始全 0
    std::vector<float> O(vec_dim, 0.0f);

    for (size_t i = 0; i < n; ++i) {
        float x_i = logits[i];
        const auto& v_i = values[i];

        float m_prev = m;
        m = std::max(m_prev, x_i);

        // 1. 计算缩放因子与新元素的未归一化权重
        float scale = std::exp(m_prev - m);
        float w_i = std::exp(x_i - m);

        // 2. 更新新的分母 d_new
        float l_prev = l;
        l = l_prev * scale + w_i;

        // 3. 动态递推更新已经归一化的 O 向量
        // alpha 为旧 O 向量的保留权重，beta 为新 v_i 向量的混合权重
        float alpha = (l_prev * scale) / l;  // 当 i=0 (d_prev=0) 时，alpha 恰好为 0
        float beta = w_i / l;

        for (size_t j = 0; j < vec_dim; ++j) {
            // 直接在线更新已归一化的结果，无需在循环外除以 l
            O[j] = alpha * O[j] + beta * v_i[j];
        }
    }

    // 循环结束时，O 已经是完全归一化后的最终结果！
    return O;
}


std::vector<float> online_softmax_unnormed_output(
    const std::vector<float>& logits,
    const std::vector<std::vector<float>>& values) 
{
    size_t n = logits.size();
    if (n == 0 || values.empty()) return {};
    size_t vec_dim = values[0].size();

    // 1. 初始化统计量与未归一化的累加向量 O_unnorm
    float m = -std::numeric_limits<float>::infinity(); // 局部 Max
    float l = 0.0f;                                     // 局部 Sum Exp
    std::vector<float> O_unnorm(vec_dim, 0.0f);        // 未归一化的输出向量分子

    // ---------------------------------------------------------------------
    // Single-Pass 遍历：一次循环同步完成 Max 更新、Exp 修正与向量累加
    // ---------------------------------------------------------------------
    for (size_t i = 0; i < n; ++i) {
        float x_i = logits[i];
        const auto& v_i = values[i];

        float m_prev = m;
        m = std::max(m_prev, x_i);

        // 计算修正缩放因子
        float scale = std::exp(m_prev - m);
        float w_i = std::exp(x_i - m);

        // A. 动态更新分母 d
        l = l * scale + w_i;

        // B. 动态更新分子向量 O_unnorm:
        //    旧的分子向量按 scale 缩放，并叠加当前新向量 w_i * v_i
        for (size_t j = 0; j < vec_dim; ++j) {
            O_unnorm[j] = O_unnorm[j] * scale + w_i * v_i[j];
        }
    }

    // ---------------------------------------------------------------------
    // 最终归一化：将累加向量分子除以全局分母 d
    // ---------------------------------------------------------------------
    std::vector<float> O(vec_dim, 0.0f);
    for (size_t j = 0; j < vec_dim; ++j) {
        O[j] = O_unnorm[j] / l;
    }

    return O;
}

// =========================================================================
// 基准对比实现（Two-Pass 方式：先算 Safe Softmax 概率，再乘 V 向量加和）
// =========================================================================
std::vector<float> naive_softmax_vector_multiply(
    const std::vector<float>& logits,
    const std::vector<std::vector<float>>& values) 
{
    size_t n = logits.size();
    size_t vec_dim = values[0].size();

    // Pass 1: 求 Safe Softmax
    float max_val = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(n);
    float sum_exp = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        probs[i] = std::exp(logits[i] - max_val);
        sum_exp += probs[i];
    }
    for (size_t i = 0; i < n; ++i) {
        probs[i] /= sum_exp;
    }

    // Pass 2: 概率乘以向量加和
    std::vector<float> O(vec_dim, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < vec_dim; ++j) {
            O[j] += probs[i] * values[i][j];
        }
    }

    return O;
}

// =========================================================================
// 测试
// =========================================================================
int main() {
    // 模拟输入：4 个 Logits 标量
    std::vector<float> logits = {100.0f, 102.0f, 101.0f, 105.0f};

    // 模拟输入：4 个 3 维的 Value 向量
    std::vector<std::vector<float>> values = {
        {1.0f, 0.0f, 2.0f},
        {0.0f, 2.0f, 1.0f},
        {3.0f, 1.0f, 0.0f},
        {1.0f, 1.0f, 1.0f}
    };

    std::vector<float> res_naive = naive_softmax_vector_multiply(logits, values);
    std::vector<float> res_online_normed = online_softmax_normed_output(logits, values);
    std::vector<float> res_online_unnormed = online_softmax_unnormed_output(logits, values);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "--- 传统 Two-Pass 结果 ---\nO = [ ";
    for (float v : res_naive) std::cout << v << " ";
    std::cout << "]\n\n";

    std::cout << "--- online_softmax_normed_output 结果 ---\nO = [ ";
    for (float v : res_online_normed) std::cout << v << " ";
    std::cout << "]\n";
    

    std::cout << "--- online_softmax_unnormed_output 结果 ---\nO = [ ";
    for (float v : res_online_unnormed) std::cout << v << " ";
    std::cout << "]\n";

    return 0;
}