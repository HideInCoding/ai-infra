import numpy as np

# ========================================================
# 1. 在线归一化输出（对应 C++ online_softmax_normed_output）
# ========================================================
def online_softmax_normed_output(logits, values):
    logits = np.array(logits, dtype=float)
    values = np.array(values, dtype=float)
    
    n = logits.size
    if n == 0 or values.size == 0:
        return np.array([])
    
    vec_dim = values.shape[1]

    m = -np.inf  # 局部 Max
    l = 0.0      # 局部 Sum Exp
    
    # O 始终保持为“已归一化”的向量，初始全 0
    O = np.zeros(vec_dim, dtype=float)

    for i in range(n):
        x_i = logits[i]
        v_i = values[i]

        m_prev = m
        m = max(m_prev, x_i)

        # 1. 计算缩放因子与新元素的未归一化权重
        scale = np.exp(m_prev - m)
        w_i = np.exp(x_i - m)

        # 2. 更新新的分母 l
        l_prev = l
        l = l_prev * scale + w_i

        # 3. 动态递推更新已经归一化的 O 向量
        alpha = (l_prev * scale) / l if l != 0 else 0.0
        beta = w_i / l if l != 0 else 0.0

        O = alpha * O + beta * v_i

    return O


# ========================================================
# 2. 在线未归一化输出（FlashAttention 经典做法：先攒分子，最后除分母）
# ========================================================
def online_softmax_unnormed_output(logits, values):
    logits = np.array(logits, dtype=float)
    values = np.array(values, dtype=float)
    
    n = logits.size
    if n == 0 or values.size == 0:
        return np.array([])
    
    vec_dim = values.shape[1]

    m = -np.inf  # 局部 Max
    l = 0.0      # 局部 Sum Exp
    O_unnorm = np.zeros(vec_dim, dtype=float)  # 未归一化的输出向量分子

    for i in range(n):
        x_i = logits[i]
        v_i = values[i]

        m_prev = m
        m = max(m_prev, x_i)

        # 计算修正缩放因子
        scale = np.exp(m_prev - m)
        w_i = np.exp(x_i - m)

        # A. 动态更新分母 l
        l = l * scale + w_i

        # B. 动态更新分子向量 O_unnorm
        O_unnorm = O_unnorm * scale + w_i * v_i

    # 最终归一化：将累加向量分子除以全局分母 l
    O = O_unnorm / l if l != 0 else O_unnorm
    return O


# ========================================================
# 3. 基准对比实现（Two-Pass 方式：先算 Safe Softmax 概率，再乘 V 向量加和）
# ========================================================
def naive_softmax_vector_multiply(logits, values):
    logits = np.array(logits, dtype=float)
    values = np.array(values, dtype=float)
    
    n = logits.size
    if n == 0 or values.size == 0:
        return np.array([])

    # Pass 1: 求 Safe Softmax 概率
    max_val = np.max(logits)
    probs = np.exp(logits - max_val)
    sum_exp = np.sum(probs)
    probs /= sum_exp

    # Pass 2: 概率乘以向量加和（利用 NumPy 矩阵乘法：probs 形状 (n,)，values 形状 (n, vec_dim)）
    O = np.dot(probs, values)
    return O


# ========================================================
# 测试验证
# ========================================================
if __name__ == "__main__":
    # 模拟输入：4 个 Logits 标量
    logits_input = [100.0, 102.0, 101.0, 105.0]

    # 模拟输入：4 个 3 维的 Value 向量
    values_input = [
        [1.0, 0.0, 2.0],
        [0.0, 2.0, 1.0],
        [3.0, 1.0, 0.0],
        [1.0, 1.0, 1.0]
    ]

    res_naive = naive_softmax_vector_multiply(logits_input, values_input)
    res_online_normed = online_softmax_normed_output(logits_input, values_input)
    res_online_unnormed = online_softmax_unnormed_output(logits_input, values_input)

    np.set_printoptions(precision=6, suppress=True)
    
    print("--- 传统 Two-Pass 结果 ---")
    print("O =", res_naive, "\n")

    print("--- online_softmax_normed_output 结果 ---")
    print("O =", res_online_normed, "\n")

    print("--- online_softmax_unnormed_output 结果 ---")
    print("O =", res_online_unnormed)