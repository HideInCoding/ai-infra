#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iomanip>

// ========================================================
// 1. Online Softmax (Single-Pass 动态修正求 Max 和 Sum)
// ========================================================
std::vector<float> online_softmax(const std::vector<float>& x) {
    if (x.empty()) return {};

    size_t n = x.size();
    std::vector<float> result(n);

    // m 代表当前的局部最大值 (m_i)
    // l 代表当前的局部指数和 (d_i)
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;

    // ----------------------------------------------------
    // Pass 1: 单次遍历，动态求出全局 m 和全局 d，同时计算未完全归一化的分子
    // ----------------------------------------------------
    for (size_t i = 0; i < n; ++i) {
        float m_prev = m;
        
        // 1. 更新最大值
        m = std::max(m_prev, x[i]);

        // 2. 计算旧指数和的缩放因子 e^(m_prev - m)
        // 注意：当 m_prev 为 -Inf 时（第一次迭代），缩放因子设为 0
        float scale = std::exp(m_prev - m);

        // 3. 动态修正旧的 sum_exp，并加上新元素的 e^(x[i] - m)
        l = l * scale + std::exp(x[i] - m);
    }

    // 此时 m 为全局最大值，l 为基于全局最大值的精确指数和 sum(e^(x_i - m))

    // ----------------------------------------------------
    // Pass 2: 归一化计算最终概率 (仅用于输出结果)
    // ----------------------------------------------------
    for (size_t i = 0; i < n; ++i) {
        result[i] = std::exp(x[i] - m) / l;
    }

    return result;
}

// ========================================================
// 2. 传统 Safe Softmax (作为基准对比)
// ========================================================
std::vector<float> safe_softmax(const std::vector<float>& x) {
    if (x.empty()) return {};
    std::vector<float> result(x.size());

    // Pass 1: 全局 Max
    float max_val = *std::max_element(x.begin(), x.end());

    // Pass 2: 求 Sum Exp
    float sum_exp = 0.0f;
    for (size_t i = 0; i < x.size(); ++i) {
        result[i] = std::exp(x[i] - max_val);
        sum_exp += result[i];
    }

    // Pass 3: 归一化
    for (size_t i = 0; i < x.size(); ++i) {
        result[i] /= sum_exp;
    }
    return result;
}


std::vector<float> online_softmax_branching(const std::vector<float>& x) {
    if (x.empty()) return {};

    size_t n = x.size();
    std::vector<float> result(n);

    // m: 当前全局/局部最大值
    // l: 当前基于最大值 m 的指数累加和 sum(e^(x_j - m))
    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;

    // ----------------------------------------------------
    // Pass 1: 单次遍历，利用 if/else 避开不必要的 scale 计算
    // ----------------------------------------------------
    for (size_t i = 0; i < n; ++i) {
        float val = x[i];

        if (val > m) {
            // 路径 A：遇到了比当前 m 更大的值！
            // 1. 计算 m 的平移增量带来的缩放因子 e^(m_old - val)
            //    注意：首次迭代时 m 是 -Inf，std::exp(-Inf) 会正确返回 0.0f
            float scale = std::exp(m - val);

            // 2. 修正旧的指数和：旧和乘以 scale，再加上当前新元素 (e^(val - val) = 1.0f)
            l = l * scale + 1.0f;

            // 3. 更新全局最大值
            m = val;
        } else {
            // 路径 B：当前值 val <= m，最大值 m 保持不变！
            // 缩放因子 scale = exp(m - m) = exp(0) = 1.0，因此旧的 l 无需做任何乘法修正
            // 只需要直接加当前元素的 e^(val - m) 即可，省下了一次 std::exp(m_old - m) 的计算
            l += std::exp(val - m);
        }
    }

    // ----------------------------------------------------
    // Pass 2: 归一化计算最终概率
    // ----------------------------------------------------
    for (size_t i = 0; i < n; ++i) {
        result[i] = std::exp(x[i] - m) / l;
    }

    return result;
}


std::vector<float> block_online_softmax(const std::vector<float>& x, size_t block_size) {
    if (x.empty()) return {};

    size_t n = x.size();
    std::vector<float> result(n);

    float m = -std::numeric_limits<float>::infinity();
    float l = 0.0f;

    // ----------------------------------------------------
    // Pass 1: 分块（Tile-based）遍历，每次处理一个 block_size 大小的分块
    // ----------------------------------------------------
    for (size_t i = 0; i < n; i += block_size) {
        size_t current_block_size = std::min(block_size, n - i);

        // 1. 找出当前 Block 内的局部最大值 m_block
        float m_block = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < current_block_size; ++j) {
            m_block = std::max(m_block, x[i + j]);
        }

        // 2. 结合历史全局最大值 m，更新出当前步骤的新全局最大值
        float m_prev = m;
        m = std::max(m_prev, m_block);

        // 3. 计算旧指数和的缩放因子
        float scale_prev = std::exp(m_prev - m);

        // 4. 计算当前 Block 内所有元素相对于新全局最大值 m 的指数和
        float l_block = 0.0f;
        for (size_t j = 0; j < current_block_size; ++j) {
            l_block += std::exp(x[i + j] - m);
        }

        // 5. 动态更新全局指数和：旧和缩放 + 当前块指数和
        l = l * scale_prev + l_block;
    }

    // ----------------------------------------------------
    // Pass 2: 归一化计算最终概率
    // ----------------------------------------------------
    for (size_t i = 0; i < n; ++i) {
        result[i] = std::exp(x[i] - m) / l;
    }

    return result;
}


// ========================================================
// 测试
// ========================================================
int main() {
    std::vector<float> input = {100.0f, 102.0f, 101.0f, 105.0f, 98.0f};

    std::vector<float> res_safe = safe_softmax(input);
    std::vector<float> res_online = online_softmax(input);
    std::vector<float> res_online_branch = online_softmax_branching(input);
    std::vector<float> res_block = block_online_softmax(input, 3);

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Input: {100, 102, 101, 105, 98}\n\n";

    std::cout << "Safe Softmax  :   ";
    for (float v : res_safe) std::cout << v << " ";
    std::cout << "\n";

    std::cout << "Online Softmax:   ";
    for (float v : res_online) std::cout << v << " ";
    std::cout << "\n";

    std::cout << "Online Branching: ";
    for (float v : res_online_branch) std::cout << v << " ";
    std::cout << "\n";

    std::cout << "Online Block:     ";
    for (float v : res_block) std::cout << v << " ";
    std::cout << "\n";

    return 0;
}